"""Submodelo de texto: TF-IDF (palabras y bigramas) de description + use, con una logística L2.

Representación: HashingVectorizer (unigramas y bigramas, 2^21 columnas, sin signo alternado) sobre el texto
en minúsculas y sin etiquetas HTML. En cada modelo se conservan solo las columnas que aparecen en al menos
MIN_DF documentos de su entrenamiento y se aplica TF-IDF (TfidfTransformer ajustado con esos documentos).
Es lo mismo que un TfidfVectorizer(ngram_range=(1, 2), min_df=20), salvo colisiones de hash: se usa el
hashing porque el diccionario completo de bigramas de ~450.000 descripciones no entra en memoria.

Esquema sin leakage (encadenado por trimestre): para cada trimestre Q se entrena una logística con los
préstamos publicados antes del inicio de Q menos el margen (35 días, para que su resultado se conozca), y
esa logística puntúa los préstamos publicados en Q. Así:
- ningún préstamo recibe un puntaje de un modelo que vio su propia target;
- en el fold de CV con validación V, los préstamos de validación se puntúan con el modelo de V, entrenado
  exactamente con el train del fold; los de train, con modelos entrenados con datos aún anteriores.
Una sola columna sirve para todos los folds. Los préstamos de los trimestres sin modelo (marzo a junio de
2023: antes no hay préstamos fuera del calentamiento) quedan NaN.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.utils import murmurhash3_32

import modelado as M

MIN_DF = 20
N_COLUMNAS = 2 ** 21
C = 1.0
PRIMER_TRIMESTRE = "2023Q3"


def limpiar(description, use):
    """description + use, sin etiquetas HTML (el vectorizador pasa a minúsculas)."""
    txt = description.fillna("").astype(str) + " " + use.fillna("").astype(str)
    return txt.str.replace(r"<[^>]+>", " ", regex=True)


def vectorizador():
    return HashingVectorizer(ngram_range=(1, 2), n_features=N_COLUMNAS, alternate_sign=False, norm=None,
                             dtype=np.float32)


def matriz_conteos(textos, bloque=50_000):
    """Conteos (CSR float32) de unigramas y bigramas, por bloques para no duplicar la memoria."""
    hv = vectorizador()
    return sparse.vstack([hv.transform(textos.iloc[i:i + bloque]) for i in range(0, len(textos), bloque)]).tocsr()


def ajustar(X, y, min_df=MIN_DF):
    """Ajusta columnas (df ≥ min_df), TF-IDF y la logística L2 con las filas dadas."""
    df = np.bincount(X.indices, minlength=X.shape[1])
    columnas = np.flatnonzero(df >= min_df)
    Xc = X[:, columnas]
    tfidf = TfidfTransformer().fit(Xc)
    lr = LogisticRegression(C=C, solver="lbfgs", max_iter=2000).fit(tfidf.transform(Xc), y)
    return {"columnas": columnas, "tfidf": tfidf, "logistica": lr}


def puntuar(modelo, X):
    return modelo["logistica"].predict_proba(modelo["tfidf"].transform(X[:, modelo["columnas"]]))[:, 1]


def puntaje_encadenado(fechas, y, X, margen_dias=M.MARGEN_DIAS, primer_trimestre=PRIMER_TRIMESTRE, registro=None):
    """Puntaje de texto encadenado por trimestre (ver el docstring del módulo).
    fechas, y: de los préstamos fuera del calentamiento, en el mismo orden que las filas de X.
    Devuelve (puntaje, modelos, resumen): puntaje es un array con NaN donde no hay modelo."""
    f = pd.to_datetime(fechas).reset_index(drop=True)
    y = np.asarray(y, int)
    trimestre = f.dt.tz_convert(None).dt.to_period("Q")
    puntaje = np.full(len(f), np.nan)
    modelos, filas = {}, []
    for q in pd.period_range(primer_trimestre, trimestre.max(), freq="Q"):
        inicio = pd.Timestamp(q.start_time).tz_localize(f.dt.tz)
        corte = inicio - pd.Timedelta(days=margen_dias)
        entrena = np.flatnonzero((f < corte).to_numpy())
        puntua = np.flatnonzero((trimestre == q).to_numpy())
        if len(entrena) == 0 or len(puntua) == 0:
            continue
        assert f.iloc[entrena].max() < f.iloc[puntua].min() - pd.Timedelta(days=margen_dias)
        m = ajustar(X[entrena], y[entrena])
        puntaje[puntua] = puntuar(m, X[puntua])
        modelos[str(q)] = m
        filas.append({"trimestre": str(q), "entrena hasta": corte.date(), "n entrenamiento": len(entrena),
                      "columnas (df ≥ 20)": len(m["columnas"]), "n puntuados": len(puntua)})
        if registro:
            registro(filas[-1])
    return puntaje, modelos, pd.DataFrame(filas).set_index("trimestre")


def columna_de(terminos):
    """Columna de hashing de cada término (unigrama o bigrama), igual que HashingVectorizer."""
    return np.array([abs(murmurhash3_32(t, seed=0)) % N_COLUMNAS for t in terminos])


def terminos_por_columna(textos, columnas, min_df=3):
    """Para interpretar: términos de una muestra de textos agrupados por la columna de hashing a la que caen.
    Devuelve {columna: "término1 / término2"} (los más frecuentes primero) para las columnas pedidas."""
    cv = CountVectorizer(ngram_range=(1, 2), min_df=min_df, dtype=np.float32)
    D = cv.fit_transform(textos)
    terminos = cv.get_feature_names_out()
    df = np.asarray((D > 0).sum(axis=0)).ravel()
    col = columna_de(terminos)
    buscadas = set(int(c) for c in columnas)
    salida = {}
    orden = np.argsort(-df)
    for i in orden:
        c = int(col[i])
        if c in buscadas:
            salida.setdefault(c, []).append(terminos[i])
    return {c: " / ".join(v[:3]) for c, v in salida.items()}, cv, D
