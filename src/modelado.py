"""Validación temporal, métricas, preprocesamiento y registro de experimentos.

Uso:
    datos = pd.read_parquet("data/processed/features.parquet")  # solo la partición train para la CV
    res = evaluar_modelo(LogisticRegression(max_iter=1000), "reducido", datos[datos.particion == "train"])
    registrar_modelo("logistica", "reducido", res, notas="...")
"""
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import ARDRegression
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


def test_delong(y, p1, p2):
    """Test de DeLong para dos AUC correlacionadas (mismos préstamos), con el algoritmo rápido de Sun y Xu (2014).
    Devuelve dict con auc1, auc2, diferencia (auc1 - auc2), desvío de la diferencia, z y p-valor bilateral."""
    y = np.asarray(y).astype(bool)
    pos, neg = int(y.sum()), int((~y).sum())
    v01, v10, aucs = [], [], []
    for s in (np.asarray(p1, float), np.asarray(p2, float)):
        sp, sn = s[y], s[~y]
        tx, ty, tz = rankdata(sp), rankdata(sn), rankdata(np.concatenate([sp, sn]))
        aucs.append((tz[:pos].sum() - pos * (pos + 1) / 2) / (pos * neg))
        v01.append((tz[:pos] - tx) / neg)
        v10.append(1 - (tz[pos:] - ty) / pos)
    s = np.cov(np.array(v01)) / pos + np.cov(np.array(v10)) / neg
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    dif = aucs[0] - aucs[1]
    desvio = float(np.sqrt(max(var, 0.0)))
    z = dif / desvio if desvio > 0 else (0.0 if dif == 0 else np.inf * np.sign(dif))
    return {"auc1": aucs[0], "auc2": aucs[1], "diferencia": dif, "desvio": desvio, "z": z, "p": float(2 * norm.sf(abs(z)))}


def _a_predicciones(x):
    """Predicciones out-of-fold como DataFrame (id, fold, en_riesgo, puntaje), desde un resultado de
    evaluar_modelo, un DataFrame de predicciones/ o la ruta a uno."""
    if isinstance(x, dict):
        ok = x["oof"].notna()
        return pd.DataFrame({"id": x["id"][ok].to_numpy(), "fold": x["fold"][ok].astype(str).to_numpy(),
                             "en_riesgo": x["en_riesgo"][ok].to_numpy(), "puntaje": x["oof"][ok].to_numpy()})
    if isinstance(x, (str, Path)):
        return pd.read_parquet(x, engine="fastparquet")
    return x


def comparar_contra_referencia(oof_modelo, oof_referencia, folds_minimos=5, alfa=0.05):
    """Compara un modelo contra la referencia sobre las mismas predicciones out-of-fold.

    Devuelve dict con por_fold (AUC de cada uno, diferencia y DeLong por fold), folds_ganados,
    dif_auc_media, total (DeLong sobre todas las predicciones out-of-fold juntas) y mejora_de_verdad:
    AUC media mayor, al menos `folds_minimos` de 6 folds ganados y DeLong total con p < alfa."""
    m = _a_predicciones(oof_modelo).merge(_a_predicciones(oof_referencia)[["id", "puntaje"]], on="id",
                                          suffixes=("", "_ref"), validate="one_to_one")
    filas = []
    for fold, g in m.groupby("fold", sort=True):
        d = test_delong(g["en_riesgo"], g["puntaje"], g["puntaje_ref"])
        filas.append({"fold": fold, "auc modelo": d["auc1"], "auc referencia": d["auc2"], "diferencia": d["diferencia"],
                      "desvío": d["desvio"], "p DeLong": d["p"]})
    por_fold = pd.DataFrame(filas).set_index("fold")
    total = test_delong(m["en_riesgo"], m["puntaje"], m["puntaje_ref"])
    ganados = int((por_fold["diferencia"] > 0).sum())
    media = por_fold["auc modelo"].mean() - por_fold["auc referencia"].mean()
    return {"por_fold": por_fold, "folds_ganados": ganados, "dif_auc_media": media, "total": total,
            "mejora_de_verdad": bool(media > 0 and ganados >= folds_minimos and total["diferencia"] > 0 and total["p"] < alfa)}


def calibracion_por_fold(prediccion):
    """Por fold: n, % real en riesgo, probabilidad media predicha y log loss (desde un resultado de
    evaluar_modelo, un DataFrame de predicciones/ o la ruta a uno)."""
    d = _a_predicciones(prediccion)
    filas = []
    for fold, g in d.groupby("fold", sort=True):
        p = np.clip(g["puntaje"].to_numpy(float), 1e-15, 1 - 1e-15)
        filas.append({"fold": fold, "n": len(g), "% real": 100 * g["en_riesgo"].mean(), "% predicho medio": 100 * p.mean(),
                      "log loss": log_loss(g["en_riesgo"], p, labels=[0, 1])})
    return pd.DataFrame(filas).set_index("fold")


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


def tipos_por_columna(conjunto, ref=None, columnas=None):
    """Listas de columnas numéricas, categóricas y booleanas del conjunto (solo las de `columnas`, si se da)."""
    cols = F.columnas(conjunto, ref or cargar_referencia())
    if columnas is not None:
        faltan = set(columnas) - set(cols)
        if faltan:
            raise ValueError(f"Columnas que no están en el conjunto {conjunto}: {sorted(faltan)}")
        cols = {c: tc for c, tc in cols.items() if c in set(columnas)}
    return {t: [c for c, tc in cols.items() if tc == t] for t in ("numerica", "categorica", "booleana")}


def tipo_de_modelo(modelo):
    nombre = type(modelo).__name__.lower()
    if "lgbm" in nombre:
        return "lightgbm"
    if "catboost" in nombre:
        return "catboost"
    if any(s in nombre for s in ("xgb", "randomforest", "extratrees")):
        return "arbol_ordinal"
    return "otro"


class OrdinalPorTasa(BaseEstimator, TransformerMixin):
    """Codifica cada categórica como un entero: las categorías (con las de < `minimo` filas y las no vistas
    agrupadas en "otras") se ordenan por su % de positivos en el fit. Un corte de árbol sobre ese entero
    separa categorías de riesgo bajo y alto (como hace LightGBM con sus categóricas)."""

    def __init__(self, minimo=MIN_CATEGORIA):
        self.minimo = minimo

    def fit(self, X, y):
        self.raras_ = AgruparRaras(self.minimo).fit(X)
        Xr = self.raras_.transform(X)
        y = pd.Series(np.asarray(y, float), index=Xr.index)
        self.codigos_ = {}
        for c in Xr:
            tasa = y.groupby(Xr[c]).mean().sort_values(kind="stable")
            if OTRAS not in tasa.index:
                tasa[OTRAS] = y.mean()  # las no vistas: tasa global del train
                tasa = tasa.sort_values(kind="stable")
            self.codigos_[c] = {cat: float(i) for i, cat in enumerate(tasa.index)}
        self.feature_names_in_ = np.asarray(Xr.columns, dtype=object)
        return self

    def transform(self, X):
        Xr = self.raras_.transform(X)
        return pd.DataFrame({c: Xr[c].map(self.codigos_[c]).astype(float) for c in Xr}, index=Xr.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def preprocesador(conjunto, tipo_modelo, ref=None, columnas=None):
    """ColumnTransformer para el conjunto ("reducido", "completo", "reducido_candidatas", "reducido_grupo" o "reducido_texto"), opcionalmente solo con `columnas`.
    Se ajusta siempre dentro del fold.

    - "otro" (logística, LDA, QDA, NB, kNN, SVM): categorías raras (< 30 en el train del fold) y no vistas
      → "otras", one-hot; numéricas con RobustScaler; booleanas como 0/1. Sin lat/lon (tienen NaN).
    - "lightgbm": categóricas como dtype category (nativas), numéricas y booleanas sin tocar.
    - "catboost": categóricas como texto (CatBoost las codifica; pasar cat_features), resto sin tocar.
    - "arbol_ordinal" (Random Forest, Extra Trees, XGBoost): categóricas como entero ordenado por el % en
      riesgo del train del fold (OrdinalPorTasa); numéricas sin tocar (lat/lon con NaN: estos árboles los
      manejan); booleanas como 0/1.
    """
    t = tipos_por_columna(conjunto, ref, columnas)
    if tipo_modelo == "otro":
        if "lat" in t["numerica"] or "lon" in t["numerica"]:
            raise ValueError("lat/lon tienen NaN: el conjunto completo es solo para árboles")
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
    elif tipo_modelo == "arbol_ordinal":
        ct = ColumnTransformer([
            ("num", "passthrough", t["numerica"]),
            ("cat", OrdinalPorTasa(), t["categorica"]),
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


class ProbabilidadLineal(BaseEstimator, ClassifierMixin):
    """Modelo de probabilidad lineal con ARDRegression sobre la target 0/1. predict_proba devuelve la
    predicción lineal sin recortar como "probabilidad" de la clase 1: sirve como puntaje para ordenar
    (AUC, recall top k), no como probabilidad calibrada. Con muestra, se ajusta con una muestra
    estratificada del train."""

    def __init__(self, muestra=None, random_state=0):
        self.muestra = muestra
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        idx = _muestra_estratificada(y, self.muestra, self.random_state)
        self.ard_ = ARDRegression().fit(X[idx], y[idx])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.ard_.predict(np.asarray(X, float))
        return np.column_stack([1 - p, p])


class SeleccionARD(BaseEstimator, TransformerMixin):
    """Deja las columnas a las que ARDRegression (ajustada en el train del fold, con muestra) no lleva a 0."""

    def __init__(self, muestra=50_000, random_state=0):
        self.muestra = muestra
        self.random_state = random_state

    def fit(self, X, y):
        X = pd.DataFrame(X)
        idx = _muestra_estratificada(np.asarray(y), self.muestra, self.random_state)
        ard = ARDRegression().fit(X.to_numpy(float)[idx], np.asarray(y)[idx])
        self.coef_ = pd.Series(ard.coef_, index=X.columns)
        self.conservadas_ = list(X.columns[ard.coef_ != 0])
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.conservadas_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.conservadas_, dtype=object)


def _muestra_estratificada(y, n, semilla):
    """Posiciones de una muestra estratificada por y de tamaño n (todas si n es None o mayor)."""
    y = np.asarray(y)
    if n is None or n >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(semilla)
    partes = [rng.choice(np.flatnonzero(y == c), size=int(round(n * (y == c).mean())), replace=False)
              for c in np.unique(y)]
    return np.sort(np.concatenate(partes))


def _ajustar_con_parada(est, prep, Xf, yf, Xe, ye, rondas):
    """Ajusta prep con Xf y un boosting (LightGBM, XGBoost o CatBoost) con parada temprana sobre (Xe, ye).
    Devuelve (pipeline ajustado, cantidad de árboles elegida)."""
    Xft = prep.fit_transform(Xf, yf)
    Xet = prep.transform(Xe)
    nombre = type(est).__name__.lower()
    if "lgbm" in nombre:
        import lightgbm as lgb
        est.fit(Xft, yf, eval_set=[(Xet, ye)], eval_metric="auc", callbacks=[lgb.early_stopping(rondas, verbose=False)])
        iteraciones = est.best_iteration_
    elif "xgb" in nombre:
        est.set_params(early_stopping_rounds=rondas, eval_metric="auc")
        est.fit(Xft, yf, eval_set=[(Xet, ye)], verbose=False)
        iteraciones = est.best_iteration + 1
    elif "catboost" in nombre:
        est.set_params(od_type="Iter", od_wait=rondas, eval_metric="AUC", use_best_model=True)
        est.fit(Xft, yf, eval_set=(Xet, ye))
        iteraciones = est.get_best_iteration() + 1
    else:
        raise ValueError(f"Parada temprana no implementada para {type(est).__name__}")
    return Pipeline([("prep", prep), ("modelo", est)]), iteraciones


def evaluar_modelo(modelo, conjunto, datos, tipo_modelo=None, folds=None, ref=None, prep=None, muestra_train=None,
                   columnas=None, parada_temprana=None):
    """CV temporal (6 folds trimestrales). datos: features de la partición train, con id, fundraisingDate
    y en_riesgo. Los préstamos en_calentamiento se descartan antes de armar los folds.

    conjunto: "reducido" / "completo" (preprocesador del tipo de modelo) o una lista de columnas numéricas
    (StandardScaler ajustado en el fold, salvo que se pase prep; prep="passthrough" no transforma).
    columnas: con un conjunto con nombre, usar solo esas columnas originales (subconjunto).
    muestra_train: si se da, cada fold entrena con una muestra estratificada de ese tamaño y valida con
    el fold completo.
    parada_temprana: dict {"semanas": 6, "rondas": 100} para LightGBM/XGBoost/CatBoost. En cada fold, el
    train se parte en dos: lo publicado hasta `semanas` antes del fin del train del fold (antes del margen)
    entrena, y esas últimas semanas deciden cuándo parar. No se reentrena con ellas. El fold de
    validación nunca se usa para parar.
    El resultado incluye n de entrenamiento, segundos y árboles elegidos por fold (tiempos).
    Devuelve dict con métricas por fold (DataFrame), media, desvío, predicciones out-of-fold (oof, NaN
    fuera de los trimestres de validación), y el id y el fold de cada fila."""
    tipo_modelo = tipo_modelo or tipo_de_modelo(modelo)
    if folds is not None and "en_calentamiento" in datos and datos["en_calentamiento"].any():
        raise ValueError("Con folds explícitos, pasar datos ya filtrados con sin_calentamiento()")
    datos = sin_calentamiento(datos)
    folds = folds or folds_temporales(datos["fundraisingDate"])
    if isinstance(conjunto, str):
        t = tipos_por_columna(conjunto, ref, columnas)
        X = datos[t["numerica"] + t["categorica"] + t["booleana"]]
    else:
        X = datos[list(conjunto)]
    y = datos["en_riesgo"].astype(int).to_numpy()
    oof = pd.Series(np.nan, index=datos.index)
    fold_de = pd.Series(pd.NA, index=datos.index, dtype="string")
    filas, modelos, tiempos = [], [], []
    for fo in folds:
        est = clone(modelo)
        if tipo_modelo == "catboost":
            est.set_params(cat_features=t["categorica"])
        if prep is not None:
            paso = prep if prep == "passthrough" else clone(prep)
        elif isinstance(conjunto, str):
            paso = preprocesador(conjunto, tipo_modelo, ref, columnas)
        else:
            paso = StandardScaler().set_output(transform="pandas")
        tr = fo["train"][_muestra_estratificada(y[fo["train"]], muestra_train, 0)]
        inicio = time.perf_counter()
        iteraciones, n_parada = np.nan, 0
        if parada_temprana:
            corte = fo["fin_train"] - pd.Timedelta(weeks=parada_temprana.get("semanas", 6))
            en_parada = (datos["fundraisingDate"].iloc[tr] >= corte).to_numpy()
            tr_fit, tr_es = tr[~en_parada], tr[en_parada]
            pipe, iteraciones = _ajustar_con_parada(est, paso, X.iloc[tr_fit], y[tr_fit], X.iloc[tr_es], y[tr_es],
                                                    parada_temprana.get("rondas", 100))
            n_parada = len(tr_es)
            tr = tr_fit
        else:
            pipe = Pipeline([("prep", paso), ("modelo", est)])
            pipe.fit(X.iloc[tr], y[tr])
        seg_fit = time.perf_counter() - inicio
        p = pipe.predict_proba(X.iloc[fo["val"]])[:, 1]
        tiempos.append({"fold": fo["fold"], "n_train": len(tr), "n_parada": n_parada, "arboles": iteraciones,
                        "seg_entrenamiento": seg_fit, "seg_total": time.perf_counter() - inicio})
        oof.iloc[fo["val"]] = p
        fold_de.iloc[fo["val"]] = fo["fold"]
        filas.append({"fold": fo["fold"], **metricas(y[fo["val"]], p)})
        modelos.append(pipe)
    por_fold = pd.DataFrame(filas).set_index("fold")
    return {"por_fold": por_fold, "media": por_fold.mean(), "desvio": por_fold.std(), "oof": oof,
            "tiempos": pd.DataFrame(tiempos).set_index("fold"),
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


def registrar_test(nombre, conjunto, y, p, notas, ruta=REGISTRO):
    """Registra una evaluación en test: AUC en auc_media, sin AUC por fold; el nombre lleva el prefijo TEST_."""
    if not nombre.startswith("TEST_"):
        raise ValueError("Las filas de test llevan el prefijo TEST_")
    m = metricas(y, p)
    previo = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    fila = {c: "" for c in COLUMNAS_REGISTRO}
    fila.update(nombre=nombre, conjunto=conjunto, auc_media=str(round(m["auc"], 4)), recall_top10=str(round(m["recall_top10"], 4)),
                recall_top20=str(round(m["recall_top20"], 4)), fecha=datetime.now().strftime("%Y-%m-%d %H:%M"), notas="TEST: " + notas)
    pd.concat([previo[previo["nombre"] != nombre], pd.DataFrame([fila])]).to_csv(ruta, index=False, lineterminator="\n")
