"""Validación temporal, métricas, preprocesamiento y registro de experimentos.

Uso:
    datos = pd.read_parquet("data/processed/features.parquet")  # solo la partición train para la CV
    res = evaluar_modelo(LogisticRegression(max_iter=1000), "reducido", datos[datos.particion == "train"])
    registrar_modelo("logistica", "reducido", res, notas="...")
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

import features as F

RAIZ = Path(__file__).resolve().parents[1]
REGISTRO = RAIZ / "registro_modelos.csv"
REFERENCIA = RAIZ / "data" / "processed" / "referencia_features.json"
PREDICCIONES = RAIZ / "predicciones"

KS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
MARGEN_DIAS = 35
PRIMER_TRIMESTRE_VALIDACION = "2024Q1"
ULTIMO_TRIMESTRE_VALIDACION = "2025Q2"
MIN_CATEGORIA = 30
OTRAS = "otras"
COLUMNAS_REGISTRO = ["nombre", "conjunto", *[f"auc_fold{i}" for i in range(1, 7)], "auc_media", "auc_desvio",
                     "recall_top10", "recall_top20", "fecha", "notas"]


# ----------------------------------------------------------------------------- folds

def folds_temporales(fechas, en_calentamiento=None, margen_dias=MARGEN_DIAS):
    """Un fold por trimestre de validación (2024-T1 a 2025-T2), con ventana expansiva.

    Validación: préstamos publicados en el trimestre. Entrenamiento: todos los publicados antes del
    inicio del trimestre menos el margen (35 días). En el margen no se entrena ni se valida, porque al
    empezar la validación todavía no se conoce su resultado.
    Los préstamos en_calentamiento (antes del 1/3/2023) no entran en ningún train ni validación.
    Devuelve una lista de dicts con nombre, fechas límite y las posiciones (np.array) de train y validación.
    """
    f = pd.to_datetime(fechas)
    tz = f.dt.tz
    usar = np.ones(len(f), bool) if en_calentamiento is None else ~np.asarray(en_calentamiento, bool)
    folds = []
    for trimestre in pd.period_range(PRIMER_TRIMESTRE_VALIDACION, ULTIMO_TRIMESTRE_VALIDACION, freq="Q"):
        inicio = pd.Timestamp(trimestre.start_time).tz_localize(tz)
        fin = pd.Timestamp((trimestre + 1).start_time).tz_localize(tz)
        corte = inicio - pd.Timedelta(days=margen_dias)
        folds.append({
            "fold": str(trimestre).replace("Q", "-T"),
            "fin_train": corte, "inicio_val": inicio, "fin_val": fin,
            "train": np.flatnonzero((f < corte).to_numpy() & usar),
            "val": np.flatnonzero(((f >= inicio) & (f < fin)).to_numpy() & usar),
        })
    return folds


def sin_calentamiento(datos):
    """Saca los préstamos del período de calentamiento (solo historia): usar antes de entrenar cualquier modelo."""
    if "en_calentamiento" in datos:
        datos = datos[~datos["en_calentamiento"].astype(bool)]
    return datos.reset_index(drop=True)


def tabla_folds(datos, folds):
    """Fechas, tamaños y % en riesgo de cada fold."""
    filas = []
    for fo in folds:
        tr, va = datos.iloc[fo["train"]], datos.iloc[fo["val"]]
        filas.append({"fold": fo["fold"], "train desde": tr["fundraisingDate"].min().date(),
                      "train hasta": tr["fundraisingDate"].max().date(),
                      "validación desde": va["fundraisingDate"].min().date(),
                      "validación hasta": va["fundraisingDate"].max().date(),
                      "días de margen": (va["fundraisingDate"].min() - tr["fundraisingDate"].max()).days,
                      "n train": len(tr), "n validación": len(va),
                      "% en riesgo train": 100 * tr["en_riesgo"].mean(),
                      "% en riesgo validación": 100 * va["en_riesgo"].mean()})
    return pd.DataFrame(filas).set_index("fold")


# ----------------------------------------------------------------------------- métricas

def recall_top_k(y, p, k):
    """De todos los en riesgo, qué fracción queda en el k% de préstamos con mayor puntaje.
    Empates en el corte: se ordena por puntaje y, a igual puntaje, en orden aleatorio fijo (semilla 0)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    orden = np.lexsort((np.random.default_rng(0).random(len(p)), -p))
    n_top = int(np.ceil(k * len(p)))
    return y[orden[:n_top]].sum() / y.sum()


def metricas(y, p, ks=KS):
    """AUC-ROC y recall en el top k% para cada k."""
    return {"auc": roc_auc_score(y, p), **{f"recall_top{round(100 * k)}": recall_top_k(y, p, k) for k in ks}}


def chequeo_calibracion(y, p, bins=10):
    """Log loss y curva de calibración por deciles de puntaje (solo para el modelo final)."""
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)})
    df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
    curva = df.groupby("bin", observed=True).agg(p_media=("p", "mean"), tasa_observada=("y", "mean"), n=("y", "size"))
    return log_loss(df["y"], df["p"]), curva


# ----------------------------------------------------------------------------- preprocesamiento

class AgruparRaras(BaseEstimator, TransformerMixin):
    """Reemplaza por "otras" las categorías con menos de `minimo` filas en el fit y las no vistas."""

    def __init__(self, minimo=MIN_CATEGORIA):
        self.minimo = minimo

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(str)
        self.frecuentes_ = {c: set(vc[vc >= self.minimo].index) for c, vc in ((c, X[c].value_counts()) for c in X)}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).astype(str).copy()
        for c in X:
            X[c] = X[c].where(X[c].isin(self.frecuentes_[c]), OTRAS)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class CategoriasNativas(BaseEstimator, TransformerMixin):
    """Categóricas como pandas Categorical con las categorías vistas en el fit (las no vistas quedan NaN).
    Para LightGBM, que toma el dtype category como categórica nativa."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.categorias_ = {c: sorted(X[c].astype(str).unique()) for c in X}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return pd.DataFrame({c: pd.Categorical(X[c].astype(str), categories=self.categorias_[c]) for c in X},
                            index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def _a_float(X):
    return pd.DataFrame(X).astype(float)


def _a_texto(X):
    return pd.DataFrame(X).astype(str)


def cargar_referencia(ruta=REFERENCIA):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def tipos_por_columna(conjunto, ref=None):
    """Listas de columnas numéricas, categóricas y booleanas del conjunto."""
    cols = F.columnas(conjunto, ref or cargar_referencia())
    return {t: [c for c, tc in cols.items() if tc == t] for t in ("numerica", "categorica", "booleana")}


def tipo_de_modelo(modelo):
    nombre = type(modelo).__name__.lower()
    if "lgbm" in nombre:
        return "lightgbm"
    if "catboost" in nombre:
        return "catboost"
    return "otro"


def preprocesador(conjunto, tipo_modelo, ref=None):
    """ColumnTransformer para el conjunto ("reducido" o "completo"). Se ajusta siempre dentro del fold.

    - "otro" (logística, LDA, QDA, NB, kNN, SVM): categorías raras (< 30 en el train del fold) y no vistas
      → "otras", one-hot; numéricas con RobustScaler; booleanas como 0/1. Solo con el conjunto reducido
      (el completo tiene lat/lon con NaN).
    - "lightgbm": categóricas como dtype category (nativas), numéricas y booleanas sin tocar.
    - "catboost": categóricas como texto (CatBoost las codifica; pasar cat_features), resto sin tocar.
    """
    t = tipos_por_columna(conjunto, ref)
    if tipo_modelo == "otro":
        if conjunto == "completo":
            raise ValueError("El conjunto completo tiene lat/lon con NaN: es solo para árboles")
        ct = ColumnTransformer([
            ("num", RobustScaler(), t["numerica"]),
            ("cat", Pipeline([("raras", AgruparRaras()),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), t["categorica"]),
            ("bool", FunctionTransformer(_a_float, feature_names_out="one-to-one"), t["booleana"]),
        ], verbose_feature_names_out=False)
    elif tipo_modelo == "lightgbm":
        ct = ColumnTransformer([
            ("num", "passthrough", t["numerica"]),
            ("cat", CategoriasNativas(), t["categorica"]),
            ("bool", FunctionTransformer(_a_float, feature_names_out="one-to-one"), t["booleana"]),
        ], verbose_feature_names_out=False)
    elif tipo_modelo == "catboost":
        ct = ColumnTransformer([
            ("num", "passthrough", t["numerica"]),
            ("cat", FunctionTransformer(_a_texto, feature_names_out="one-to-one"), t["categorica"]),
            ("bool", FunctionTransformer(_a_float, feature_names_out="one-to-one"), t["booleana"]),
        ], verbose_feature_names_out=False)
    else:
        raise ValueError(f"tipo_modelo desconocido: {tipo_modelo}")
    return ct.set_output(transform="pandas")


# ----------------------------------------------------------------------------- evaluación

class PuntajeColumna(BaseEstimator, ClassifierMixin):
    """Usa una columna (con valores entre 0 y 1) directamente como puntaje, sin entrenar nada."""

    def __init__(self, columna):
        self.columna = columna

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = pd.DataFrame(X)[self.columna].to_numpy(float)
        return np.column_stack([1 - p, p])


def evaluar_modelo(modelo, conjunto, datos, tipo_modelo=None, folds=None, ref=None, prep=None):
    """CV temporal (6 folds trimestrales). datos: features de la partición train, con id, fundraisingDate
    y en_riesgo. Los préstamos en_calentamiento se descartan antes de armar los folds.

    conjunto: "reducido" / "completo" (preprocesador del tipo de modelo) o una lista de columnas numéricas
    (StandardScaler ajustado en el fold, salvo que se pase prep; prep="passthrough" no transforma).
    Devuelve dict con métricas por fold (DataFrame), media, desvío, predicciones out-of-fold (oof, NaN
    fuera de los trimestres de validación), y el id y el fold de cada fila."""
    tipo_modelo = tipo_modelo or tipo_de_modelo(modelo)
    if folds is not None and "en_calentamiento" in datos and datos["en_calentamiento"].any():
        raise ValueError("Con folds explícitos, pasar datos ya filtrados con sin_calentamiento()")
    datos = sin_calentamiento(datos)
    folds = folds or folds_temporales(datos["fundraisingDate"])
    if isinstance(conjunto, str):
        t = tipos_por_columna(conjunto, ref)
        X = datos[t["numerica"] + t["categorica"] + t["booleana"]]
    else:
        X = datos[list(conjunto)]
    y = datos["en_riesgo"].astype(int).to_numpy()
    oof = pd.Series(np.nan, index=datos.index)
    fold_de = pd.Series(pd.NA, index=datos.index, dtype="string")
    filas, modelos = [], []
    for fo in folds:
        est = clone(modelo)
        if tipo_modelo == "catboost":
            est.set_params(cat_features=t["categorica"])
        if prep is not None:
            paso = prep if prep == "passthrough" else clone(prep)
        elif isinstance(conjunto, str):
            paso = preprocesador(conjunto, tipo_modelo, ref)
        else:
            paso = StandardScaler().set_output(transform="pandas")
        pipe = Pipeline([("prep", paso), ("modelo", est)])
        pipe.fit(X.iloc[fo["train"]], y[fo["train"]])
        p = pipe.predict_proba(X.iloc[fo["val"]])[:, 1]
        oof.iloc[fo["val"]] = p
        fold_de.iloc[fo["val"]] = fo["fold"]
        filas.append({"fold": fo["fold"], **metricas(y[fo["val"]], p)})
        modelos.append(pipe)
    por_fold = pd.DataFrame(filas).set_index("fold")
    return {"por_fold": por_fold, "media": por_fold.mean(), "desvio": por_fold.std(), "oof": oof,
            "id": datos["id"], "fold": fold_de, "en_riesgo": datos["en_riesgo"], "modelos": modelos}


def guardar_predicciones(nombre, resultado, carpeta=PREDICCIONES):
    """Guarda las predicciones out-of-fold (id, fold, en_riesgo, puntaje) en predicciones/{nombre}.parquet."""
    carpeta = Path(carpeta)
    carpeta.mkdir(exist_ok=True)
    ok = resultado["oof"].notna()
    df = pd.DataFrame({"id": resultado["id"][ok].to_numpy(), "fold": resultado["fold"][ok].astype(str).to_numpy(),
                       "en_riesgo": resultado["en_riesgo"][ok].to_numpy(), "puntaje": resultado["oof"][ok].to_numpy()})
    ruta = carpeta / f"{nombre}.parquet"
    df.to_parquet(ruta, engine="fastparquet", index=False)
    return ruta


def registrar_modelo(nombre, conjunto, resultado, notas="", ruta=REGISTRO, reemplazar=True):
    """Agrega una fila a registro_modelos.csv (crea el archivo con encabezado si no existe o está vacío).
    Con reemplazar=True, antes borra las filas con el mismo nombre (re-ejecutar un notebook no duplica)."""
    ruta = Path(ruta)
    if reemplazar and ruta.exists() and ruta.stat().st_size > 0:
        previo = pd.read_csv(ruta, dtype=str, keep_default_na=False)
        previo[previo["nombre"] != nombre].to_csv(ruta, index=False)
    aucs = resultado["por_fold"]["auc"].tolist()
    fila = {"nombre": nombre, "conjunto": conjunto if isinstance(conjunto, str) else "+".join(conjunto),
            **{f"auc_fold{i}": round(a, 4) for i, a in enumerate(aucs, 1)},
            "auc_media": round(resultado["media"]["auc"], 4), "auc_desvio": round(resultado["desvio"]["auc"], 4),
            "recall_top10": round(resultado["media"]["recall_top10"], 4),
            "recall_top20": round(resultado["media"]["recall_top20"], 4),
            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "notas": notas}
    nuevo = not ruta.exists() or ruta.stat().st_size == 0
    with ruta.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_REGISTRO, lineterminator="\n")
        if nuevo:
            w.writeheader()
        w.writerow(fila)
    return fila
