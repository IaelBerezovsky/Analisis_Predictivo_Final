"""Figuras de la presentación (PNG a 300 dpi, fondo blanco, tamaño exacto en pulgadas).

No entrena modelos de clasificación: usa los datos procesados, las predicciones out-of-fold guardadas,
registro_modelos.csv, las cachés de los notebooks y las tablas ya impresas en los notebooks. Lo que los
notebooks no guardaron (pronósticos ARIMAX de la CV, recalibraciones por fold, PCA y K-means de los socios,
fANOVA) se recalcula una sola vez con el código del notebook, se verifica contra sus números y queda en
data/processed/cache_figuras/.
Los gráficos de EDA usan solo train; los de test, las predicciones del notebook 13
(data/processed/cache_final/test/).

Uso (desde la raíz del proyecto):
    python presentacion/figuras.py            # todas
    python presentacion/figuras.py 04 A2      # solo las que empiezan con esos prefijos
"""
import html
import json
import pickle
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, ticker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import calibracion as C  # noqa: E402
import features as F  # noqa: E402
import modelado as M  # noqa: E402

PROCESADO = RAIZ / "data" / "processed"
PREDICCIONES = RAIZ / "predicciones"
SALIDA = Path(__file__).resolve().parent / "figuras"
FUENTES = Path(__file__).resolve().parent / "fonts"
DPI = 300

# Paleta (verde Kiva)
VERDE, VERDE_CLARO, VERDE_MUY_CLARO = "#2AA967", "#A9DFBF", "#D7F0E1"
TINTA, GRIS, GRIS_CLARO = "#1F3A2D", "#6B7B72", "#D3E2DA"
BLANCO = "#FFFFFF"

ANEXO = (11.85, 3.7)
INICIO_TEST, FIN_TEST = pd.Timestamp("2025-07-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")
ATIPICO = (pd.Timestamp("2025-02-01"), pd.Timestamp("2025-07-01"))  # feb-jun 2025, sin zona horaria


# ---------------------------------------------------------------------------- estilo

def configurar_estilo():
    fuentes = sorted(FUENTES.glob("Montserrat-*.ttf"))
    if not fuentes:
        raise FileNotFoundError(f"Falta Montserrat en {FUENTES}")
    for f in fuentes:
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Montserrat", "font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 10, "text.color": TINTA, "axes.labelcolor": TINTA,
        "axes.edgecolor": TINTA, "axes.linewidth": 0.8, "xtick.color": TINTA, "ytick.color": TINTA,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRIS_CLARO, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": BLANCO,
        "axes.facecolor": BLANCO, "savefig.facecolor": BLANCO, "legend.frameon": False, "lines.linewidth": 2,
        "axes.unicode_minus": True, "axes.formatter.useoffset": False,
    })


def num(x, dec=0, signo=False):
    """Número con coma decimal y punto de miles."""
    s = f"{x:{'+' if signo else ''},.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".").replace("-", "−")


def pct(x, dec=0):
    return num(x, dec) + "%"


class Coma(ticker.ScalarFormatter):
    """Marcas del eje con coma decimal."""

    def __call__(self, x, pos=None):
        s = super().__call__(x, pos).replace("−", "-")
        try:
            v = float(s)
        except ValueError:
            return s
        return num(v, len(s.split(".")[1]) if "." in s else 0)


def eje_pct(ax, eje="y", dec=0):
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(ticker.FuncFormatter(lambda v, _: pct(v, dec)))


def figura(tam, **kw):
    return plt.subplots(figsize=tam, layout="constrained", **kw)


def guardar(fig, nombre):
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            if type(eje.get_major_formatter()) is ticker.ScalarFormatter:
                eje.set_major_formatter(Coma())
    ruta = SALIDA / f"{nombre}.png"
    ancho, alto = fig.get_size_inches()
    fig.savefig(ruta, dpi=DPI)  # sin bbox_inches="tight": el tamaño queda exacto
    plt.close(fig)
    with Image.open(ruta) as im:
        if im.size != (round(ancho * DPI), round(alto * DPI)):
            raise RuntimeError(f"{ruta.name}: {im.size} píxeles, se esperaba {ancho} x {alto} pulgadas")
    print(f"  {ruta.name} ({num(ancho, 2)} x {num(alto, 2)} in)")


def sombrear(ax, ini, fin, texto=None, y=0.97):
    ax.axvspan(ini, fin, color=VERDE_MUY_CLARO, lw=0, zorder=0)
    if texto:
        ax.text(ini + (fin - ini) / 2, y, texto, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=10, color=VERDE, fontweight="bold")


# ---------------------------------------------------------------------------- datos (con caché en memoria)

_CACHE = {}


def una_vez(f):
    def g():
        if f.__name__ not in _CACHE:
            _CACHE[f.__name__] = f()
        return _CACHE[f.__name__]
    return g


@una_vez
def prestamos_train():
    p = pd.read_parquet(PROCESADO / "prestamos.parquet", engine="fastparquet",
                        columns=["id", "fundraisingDate", "particion", "en_riesgo", "dias_hasta_financiarse",
                                 "loanAmount", "partnerId", "socio_nombre"])
    return p[p["particion"] == "train"].reset_index(drop=True)


@una_vez
def features_train():
    v = pd.read_parquet(PROCESADO / "features.parquet", engine="fastparquet")
    return M.sin_calentamiento(v[v["particion"] == "train"].sort_values("fundraisingDate"))


@una_vez
def registro():
    r = pd.read_csv(RAIZ / "registro_modelos.csv").set_index("nombre")
    r.columns = [FOLDS[int(c[-1]) - 1] if c.startswith("auc_fold") else c for c in r.columns]
    return r


FOLDS = ["2024-T1", "2024-T2", "2024-T3", "2024-T4", "2025-T1", "2025-T2"]


@una_vez
def test():
    """Reconstruye la tabla te del notebook 13 (sección 4) con sus predicciones guardadas."""
    t_red = M.tipos_por_columna("reducido")
    cols = t_red["numerica"] + t_red["categorica"] + t_red["booleana"]
    v = pd.read_parquet(PROCESADO / "features.parquet", engine="fastparquet", columns=list(dict.fromkeys(
        ["id", "fundraisingDate", "particion", "en_calentamiento", "en_riesgo", "region"] + cols)))
    datos = M.sin_calentamiento(v.sort_values("fundraisingDate"))
    fecha = datos["fundraisingDate"]
    margen = pd.Timedelta(days=M.MARGEN_DIAS)
    corte = INICIO_TEST - margen
    es_test = ((fecha >= INICIO_TEST) & (fecha < FIN_TEST)).to_numpy()
    desde = (fecha >= corte).to_numpy()
    cache = PROCESADO / "cache_final" / "test"
    pred = pickle.loads((cache / "predicciones.pkl").read_bytes())
    cal = pickle.loads((cache / "modelo_final.pkl").read_bytes())["calibrador"]  # Platt ajustado en el notebook 13
    te = datos.loc[es_test, ["id", "fundraisingDate", "gender", "region", "en_riesgo"]].copy()
    te["y"] = te.pop("en_riesgo").astype(int)
    te["trimestre"] = te["fundraisingDate"].dt.tz_convert(None).dt.to_period("Q").astype(str).str.replace("Q", "-T")
    te["p"] = pred["modelo final"][es_test[desde]]
    te["p_rec"] = cal.predict(te["p"].to_numpy())
    # Reentrenado al inicio de cada trimestre (el primero es el modelo fijo)
    reent = pickle.loads((cache / "reentrenados.pkl").read_bytes())
    te["p_reent"] = np.nan
    for q, r in reent.items():
        ini = pd.Period(q.replace("-T", "Q"), "Q").start_time.tz_localize("UTC")
        filas = datos.index[fecha >= ini - margen]
        cruda = pd.Series(r["p"], index=filas)
        sel = te.index[te["trimestre"] == q]
        te.loc[sel, "p_reent"] = cruda.loc[sel]
    auc = roc_auc_score(te["y"], te["p"])
    if abs(auc - 0.9282) > 5e-5 or te["p_reent"].isna().any():
        raise RuntimeError(f"La reconstrucción del test no coincide con el notebook 13 (AUC {auc:.4f})")
    return te


# ---------------------------------------------------------------------------- resultados recalculados (caché en disco)
# Cuatro figuras (20, A4, A6, A9) usan resultados que los notebooks no guardaron. Se recalculan una vez con el
# mismo código y semillas del notebook, se verifican contra los números impresos en él y se guardan en
# data/processed/cache_figuras/ (fuera de git). Borrar un archivo de ahí obliga a recalcularlo.

CACHE_FIGURAS = PROCESADO / "cache_figuras"


def en_disco(nombre):
    """Guarda en CACHE_FIGURAS/nombre.pkl lo que devuelve la función y lo reutiliza en las corridas siguientes."""
    def deco(f):
        def g():
            if nombre in _CACHE:
                return _CACHE[nombre]
            ruta = CACHE_FIGURAS / f"{nombre}.pkl"
            if ruta.exists():
                r = pickle.loads(ruta.read_bytes())
            else:
                print(f"  recalculando {nombre} (se guarda en {ruta.relative_to(RAIZ)})")
                r = f()
                CACHE_FIGURAS.mkdir(parents=True, exist_ok=True)
                ruta.write_bytes(pickle.dumps(r))
            _CACHE[nombre] = r
            return r
        return g
    return deco


def verificar(nombre, obtenido, esperado, tol):
    obtenido, esperado = np.asarray(obtenido, float), np.asarray(esperado, float)
    dif = np.abs(obtenido - esperado).max()
    if dif > tol:
        raise RuntimeError(f"{nombre}: no coincide con el notebook (obtenido {obtenido.round(4)}, esperado {esperado})")
    print(f"  verificado {nombre}: diferencia máxima {dif:.4f} (tolerancia {tol})")


@en_disco("arimax_cv")
def arimax_cv():
    """Pronósticos semanales del ARIMAX con calendario con origen móvil (notebook 09, celdas 1, 3, 13 y 14)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller
    v = pd.read_parquet(PROCESADO / "features.parquet", engine="fastparquet",
                        columns=["id", "fundraisingDate", "particion", "en_calentamiento", "en_riesgo"])
    d = M.sin_calentamiento(v[v["particion"] == "train"]).copy()
    f = d["fundraisingDate"].dt.tz_convert(None)
    d["semana"] = f.dt.normalize() - pd.to_timedelta(f.dt.dayofweek, unit="D")
    sem = d.groupby("semana").agg(publicados=("id", "size"), en_riesgo=("en_riesgo", "sum"))
    sem = sem.loc["2023-03-06":"2025-06-23"].asfreq("W-MON")
    sem["pct"] = 100 * sem["en_riesgo"] / sem["publicados"]
    dias = pd.date_range(sem.index.min(), sem.index.max() + pd.Timedelta(days=6))
    ang = 2 * np.pi * (dias.day - 1) / dias.days_in_month
    c = pd.DataFrame({"cal_cos": np.cos(ang), "cal_sin": np.sin(ang)}, index=dias)
    X = c.groupby(c.index - pd.to_timedelta(c.index.dayofweek, unit="D")).mean().loc[sem.index]

    def ajustar(yy, xx, orden):
        return SARIMAX(yy, exog=xx, order=orden, trend="c" if orden[1] == 0 else "n").fit(disp=False)

    def elegir_orden(yy, xx):
        dd = 0 if adfuller(yy, autolag="AIC")[1] < 0.05 else 1
        mejor = (np.inf, None)
        for p_ in range(3):
            for q in range(3):
                try:
                    aic = ajustar(yy, xx, (p_, dd, q)).aic
                except Exception:
                    continue
                if aic < mejor[0]:
                    mejor = (aic, (p_, dd, q))
        return mejor[1]

    H, filas, orden = 6, [], None
    origenes = pd.date_range("2024-01-22", "2025-06-09", freq="W-MON")
    for T in origenes:
        pos = sem.index.get_loc(T - pd.Timedelta(weeks=4))  # última semana conocida en T
        yy, xx = sem["pct"].iloc[: pos + 1], X.iloc[: pos + 1]
        if T == origenes[0] or T.quarter != (T - pd.Timedelta(weeks=1)).quarter:
            orden = elegir_orden(yy, xx)
        pred = np.clip(np.asarray(ajustar(yy, xx, orden).forecast(H, exog=X.iloc[pos + 1: pos + 1 + H])), 0, 100)
        for h in range(H):
            filas.append({"origen": T, "h": h + 1, "semana": sem.index[pos + 1 + h], "pct_pred": pred[h],
                          "pct_real": sem["pct"].iloc[pos + 1 + h]})
    pron = pd.DataFrame(filas)
    mae = (pron["pct_pred"] - pron["pct_real"]).abs().groupby(pron["h"]).mean()
    verificar("MAE del ARIMAX calendario por horizonte (notebook 09)", mae.round(2),
              [3.98, 4.70, 5.28, 5.71, 5.95, 6.56], 0.006)
    return {"pron": pron, "sem": sem}


@en_disco("fanova")
def fanova():
    """Importancia fANOVA de los hiperparámetros del estudio final de Optuna (notebook 08, celda 6). Solo lee el estudio."""
    import optuna
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.load_study(study_name="lgbm_reducido",
                                storage=f"sqlite:///{(RAIZ / 'models' / 'optuna_lgbm.db').as_posix()}")
    imp = pd.Series(get_param_importances(estudio, evaluator=FanovaImportanceEvaluator(seed=0)))
    verificar("fANOVA colsample_bytree / min_data_per_group / learning_rate (notebook 08, %)",
              (100 * imp[["colsample_bytree", "min_data_per_group", "learning_rate"]]).round(), [47, 35, 9], 0)
    return imp


METODOS_CAL = ["sin recalibrar", "Platt", "isotónica", "dinámica por nivel", "dinámica por error"]


@en_disco("recalibracion_cv")
def recalibracion_cv():
    """Probabilidades OOF recalibradas con cada método, ajuste temporal por fold (notebook 13, celda 3)."""
    import series as SE
    from sklearn.metrics import log_loss
    fechas = pd.read_parquet(PROCESADO / "features.parquet", engine="fastparquet",
                             columns=["id", "fundraisingDate", "particion", "en_calentamiento", "en_riesgo"])
    fechas = M.sin_calentamiento(fechas[fechas["particion"] == "train"])
    oof = pd.read_parquet(PREDICCIONES / "E3_LGBM_optimizado.parquet", engine="fastparquet").merge(
        fechas[["id", "fundraisingDate"]], on="id", validate="one_to_one")
    oof = oof[oof["fundraisingDate"] < INICIO_TEST].sort_values("fundraisingDate").reset_index(drop=True)
    oof["semana"] = C.semana_de(oof["fundraisingDate"]).to_numpy()
    pct_cv = SE.serie_semanal(fechas["fundraisingDate"], fechas["en_riesgo"])["pct"] / 100
    rec = pd.DataFrame(np.nan, index=oof.index, columns=METODOS_CAL)
    rec["sin recalibrar"] = oof["puntaje"]
    rec["dinámica por nivel"] = C.desplazar_nivel(oof["puntaje"], oof["semana"], pct_cv)[0]
    rec["dinámica por error"] = C.desplazar_error(oof["puntaje"], oof["semana"], pct_cv, oof["puntaje"], oof["semana"])[0]
    folds = sorted(oof["fold"].unique())
    margen = pd.Timedelta(days=M.MARGEN_DIAS)
    for fold in folds[1:]:
        e = oof["fold"] == fold
        inicio = pd.Period(fold.replace("-T", "Q"), "Q").start_time.tz_localize("UTC")
        a = oof["fundraisingDate"] < inicio - margen
        for nombre, clase in [("Platt", C.Platt), ("isotónica", C.Isotonica)]:
            rec.loc[e, nombre] = clase().fit(oof.loc[a, "puntaje"], oof.loc[a, "en_riesgo"]).predict(oof.loc[e, "puntaje"])
    ev = oof["fold"] != folds[0]
    d = pd.concat([oof.loc[ev, ["fold", "en_riesgo"]], rec.loc[ev]], axis=1).reset_index(drop=True)
    perdida = pd.DataFrame({m: {f: log_loss(g["en_riesgo"], g[m]) for f, g in d.groupby("fold")} for m in METODOS_CAL})
    esperado = [[0.2747, 0.2761, 0.2821, 0.2926, 0.2818], [0.3008, 0.3004, 0.3043, 0.3090, 0.3075],
                [0.2742, 0.2752, 0.2752, 0.2909, 0.2772], [0.3119, 0.3000, 0.2980, 0.2672, 0.2431],
                [0.2544, 0.2430, 0.2425, 0.2911, 0.3090]]
    verificar("log loss por fold y método de recalibración (notebook 13)", perdida.round(4), esperado, 1e-9)
    return {"datos": d, "perdida": perdida}


@en_disco("socios_pca_kmeans")
def socios_pca_kmeans():
    """Perfil de los socios, PCA y K-means con k de 3 a 10 (notebook 11, celdas 1, 3, 5, 8 y 9)."""
    import socios as S
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    base = F.cargar_base()
    base = base[base["particion"] == "train"].reset_index(drop=True)
    base["socio"] = S.clave_socio(base)
    modelado_ = ~F.en_calentamiento(base["fundraisingDate"])
    perfil = S.perfil_por_socio(base)
    perfil = perfil.join(base[modelado_].groupby("socio")["en_riesgo"].agg(["mean", "size"]).rename(
        columns={"mean": "pct_riesgo", "size": "n_modelado"}))
    ajuste = perfil[perfil["n_prestamos"] >= S.MIN_PRESTAMOS].copy()
    X = S.matriz(ajuste, StandardScaler().fit(ajuste[S.columnas_perfil()]))
    pca = PCA(random_state=S.SEMILLA).fit(X)
    Z = pca.transform(X)
    silueta = {}
    for k in range(3, 11):
        km = KMeans(n_clusters=k, n_init=20, random_state=S.SEMILLA).fit(X)
        silueta[k] = silhouette_score(X, km.labels_)
    silueta = pd.Series(silueta)
    k = int(silueta.idxmax())
    km = KMeans(n_clusters=k, n_init=20, random_state=S.SEMILLA).fit(X)
    ajuste["grupo"] = km.labels_
    b = base[modelado_ & base["socio"].isin(ajuste.index)]
    riesgo = 100 * b.groupby(b["socio"].map(ajuste["grupo"]))["en_riesgo"].mean()
    verificar("% de varianza de CP1 a CP4 (notebook 11)", (100 * pca.explained_variance_ratio_[:4]).round(1),
              [24.7, 21.1, 13.9, 11.9], 1e-9)
    verificar("silueta para k de 3 a 10 (notebook 11)", silueta.round(3),
              [0.230, 0.251, 0.214, 0.206, 0.208, 0.200, 0.197, 0.207], 1e-9)
    verificar("socios y % en riesgo de los grupos 0 a 3 (notebook 11)",
              np.r_[np.bincount(km.labels_), riesgo.sort_index().round(1)], [33, 25, 12, 68, 38.7, 45.9, 59.1, 24.1], 1e-9)
    return {"Z": Z[:, :2], "var": 100 * pca.explained_variance_ratio_[:2], "grupo": ajuste["grupo"].to_numpy(),
            "n_prestamos": ajuste["n_prestamos"].to_numpy(), "silueta": silueta, "riesgo_grupo": riesgo}


def tabla_de_notebook(nb, celda, salida=0):
    """Tabla HTML impresa por una celda de un notebook -> DataFrame de texto (primera columna = índice)."""
    c = json.loads((RAIZ / "notebooks" / nb).read_text(encoding="utf-8"))["cells"][celda]
    tablas = ["".join(o["data"]["text/html"]) for o in c["outputs"] if "text/html" in o.get("data", {})]
    filas = []
    for tr in re.findall(r"<tr.*?>(.*?)</tr>", tablas[salida], re.S):
        filas.append([html.unescape(re.sub(r"<.*?>", "", x)).strip() for x in re.findall(r"<t[hd].*?>(.*?)</t[hd]>", tr, re.S)])
    cab = filas[0]
    cuerpo = [f for f in filas[1:] if len(f) == len(cab) and f[0] and any(f[1:])]  # sin la fila del nombre del índice
    return pd.DataFrame([f[1:] for f in cuerpo], index=[f[0] for f in cuerpo], columns=cab[1:])


def curva_recall(y, p, ks):
    """Recall en el top k% (igual que modelado.recall_top_k) para varios k a la vez."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    orden = np.lexsort((np.random.default_rng(0).random(len(p)), -p))
    acum = np.cumsum(y[orden])
    n_top = np.ceil(np.asarray(ks) * len(p)).astype(int)
    return np.where(n_top > 0, acum[np.maximum(n_top, 1) - 1], 0) / y.sum(), n_top


def semanal(fechas, valores, func="mean"):
    s = pd.DataFrame({"semana": C.semana_de(fechas).to_numpy(), "v": np.asarray(valores, float)})
    return s.groupby("semana")["v"].agg(func)


def socio_corto(nombre):
    m = re.search(r"\(([A-Z][A-Za-z0-9]+)\)", nombre)
    if m:
        return m.group(1)
    nombre = nombre.replace(" Microfinance Company Limited", "").replace(" Microfinance", "")
    return nombre if len(nombre) <= 18 else nombre[:17] + "…"


# ---------------------------------------------------------------------------- figuras 03-25

def f03():
    fig, ax = figura((5.65, 3.75))
    ax.set_xlim(-1.5, 37)
    ax.set_ylim(0, 10)
    ax.axis("off")
    y0 = 4.6
    ax.add_patch(FancyBboxPatch((0, y0 - 0.35), 21, 0.7, boxstyle="round,pad=0,rounding_size=0.3", fc=VERDE_MUY_CLARO, ec="none"))
    ax.add_patch(FancyBboxPatch((21, y0 - 0.35), 14, 0.7, boxstyle="round,pad=0,rounding_size=0.3", fc=GRIS_CLARO, ec="none"))
    ax.add_patch(FancyBboxPatch((0, y0 - 0.35), 33, 0.7, boxstyle="round,pad=0,rounding_size=0.3", fc="none", ec=VERDE, lw=1.6))
    for d in range(0, 36, 7):
        ax.plot([d, d], [y0 - 0.6, y0 - 0.45], color=GRIS, lw=1)
        ax.text(d, y0 - 1.0, f"día {d}", ha="center", va="top", fontsize=10, color=GRIS)
    ax.text(10.5, y0 + 0.9, "financiado a tiempo", ha="center", va="bottom", fontsize=10, color=GRIS)
    ax.text(28, y0 + 0.9, "zona de riesgo", ha="center", va="bottom", fontsize=10.5, color=TINTA, fontweight="bold")
    # Hitos
    hitos = [(0, "Publicación", "día 0", TINTA), (21, "Límite", "día 21", TINTA), (33, "Se financia", "día 33", VERDE)]
    for d, titulo, sub, color in hitos:
        ax.plot([d, d], [y0 + 0.35, 8.0], color=color, lw=1.4, ls="-" if d != 21 else "--")
        ax.scatter([d], [y0], s=120 if d == 33 else 70, color=color, zorder=5, edgecolor=BLANCO, linewidth=1.5)
        ha = "left" if d == 0 else ("right" if d == 33 else "center")
        ax.text(d, 8.9, titulo, ha=ha, va="bottom", fontsize=11, fontweight="bold", color=color)
        ax.text(d, 8.1, sub, ha=ha, va="bottom", fontsize=10, color=color)
    ax.text(35, y0 - 1.0, "día 35\n(vence)", ha="center", va="top", fontsize=10, color=GRIS)
    ax.text(16.5, 1.9, "María: se financió, pero tardó 33 días → en_riesgo = 1", ha="center", va="center",
            fontsize=10.5, color=TINTA, fontweight="bold")
    guardar(fig, "slide03_linea_de_tiempo_maria")


def f04():
    p = prestamos_train()
    d = p["dias_hasta_financiarse"].dropna()
    fig, ax = figura((6.0, 4.0))
    bordes = np.arange(0, 41)  # los financiados después de 40 días (Kiva extendió el plazo, 0,3%) quedan fuera
    n, _ = np.histogram(d, bins=bordes)
    share = 100 * n / len(d)
    colores = [GRIS_CLARO if b < 21 else (VERDE if 30 <= b < 35 else VERDE_CLARO) for b in bordes[:-1]]
    ax.bar(bordes[:-1] + 0.5, share, width=0.85, color=colores)
    ax.axvline(21, color=TINTA, lw=1.4, ls="--")
    ax.text(21.4, share.max() * 0.97, "día 21", fontsize=10, color=TINTA, fontweight="bold", va="top")
    # Como en el EDA (notebook 02): de todos los en riesgo (también los expirados), cuántos se financian entre 30 y 35 días
    pico = 100 * p.loc[p["en_riesgo"] == 1, "dias_hasta_financiarse"].between(30, 35).mean()
    ax.annotate(f"{pct(pico)} de los en riesgo\nse financia entre\nlos días 30 y 35", xy=(33, share[30:36].max()),
                xytext=(33, share.max() * 0.55), ha="center", fontsize=10.5, fontweight="bold", color=VERDE,
                arrowprops=dict(arrowstyle="-", color=VERDE, lw=1))
    ax.text(1.2, share[0], f"{pct(share[0])} en menos de un día", fontsize=10, fontweight="bold", color=TINTA, va="center")
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 7, 14, 21, 28, 35])
    ax.set_xlabel("días hasta financiarse")
    ax.set_ylabel("% de los préstamos")
    eje_pct(ax)
    guardar(fig, "slide04_dias_hasta_financiarse")


def f09():
    p = prestamos_train()
    sem = semanal(p["fundraisingDate"], p["en_riesgo"], ["size", "mean"])
    sem = sem[(sem.index >= "2023-01-02") & (sem.index <= "2025-06-23")]
    fig, ax = figura((6.0, 4.0))
    sombrear(ax, *ATIPICO, "feb-jun 2025")
    ax.plot(sem.index, 100 * sem["mean"], color=VERDE, lw=1.8)
    media = 100 * p["en_riesgo"].mean()
    ax.axhline(media, color=GRIS, lw=1, ls="--")
    ax.text(pd.Timestamp("2023-01-02"), 51, f"promedio de train: {pct(media, 1)}", fontsize=10, color=GRIS, va="top")
    ax.set_ylim(0, 53)
    ax.set_ylabel("% en riesgo por semana")
    eje_pct(ax)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: {1: "ene", 7: "jul"}[matplotlib.dates.num2date(v).month] + f"\n{matplotlib.dates.num2date(v).year}"))
    guardar(fig, "slide09_riesgo_semanal")


def f10a():
    p = prestamos_train()
    dec = pd.qcut(p["loanAmount"], 10, labels=False)
    tasa = 100 * p.groupby(dec)["en_riesgo"].mean()
    lim = p.groupby(dec)["loanAmount"].agg(["min", "max"])
    fig, ax = figura((5.75, 2.5))
    x = np.arange(1, 11)
    barras = ax.bar(x, tasa, width=0.7, color=[GRIS_CLARO] * 9 + [VERDE])
    ax.bar_label(barras, [pct(v) for v in tasa], fontsize=10, fontweight="bold", padding=2,
                 color=TINTA)
    ax.set_xticks(x)
    ax.set_ylim(0, tasa.max() * 1.2)
    ax.set_ylabel("% en riesgo")
    eje_pct(ax)
    ax.set_xlabel(f"decil de monto (1: hasta {num(lim['max'].iloc[0])} USD; 10: desde {num(lim['min'].iloc[-1])} USD)")
    guardar(fig, "slide10a_riesgo_por_monto")


def f10b():
    p = prestamos_train()
    g = p.groupby("partnerId").agg(n=("en_riesgo", "size"), tasa=("en_riesgo", "mean"))
    g = g[g["n"] >= 200].sort_values("tasa")
    t = 100 * g["tasa"].to_numpy()
    fig, ax = figura((5.75, 2.5))
    x = np.arange(len(t))
    colores = [VERDE if i in (0, len(t) - 1) else VERDE_CLARO for i in x]
    ax.bar(x, t, width=0.8, color=colores)
    media = 100 * p["en_riesgo"].mean()
    ax.axhline(media, color=GRIS, lw=1, ls="--")
    ax.text(1, media + 3, f"promedio {pct(media, 1)}", fontsize=10, color=GRIS)
    ax.text(0, t[0] + 2, pct(t[0]), fontsize=10, fontweight="bold", color=VERDE, ha="left", va="bottom")
    ax.text(len(t) - 1, t[-1] + 2, pct(t[-1]), fontsize=10, fontweight="bold", color=VERDE, ha="right", va="bottom")
    ax.set_xticks([])
    ax.set_xlim(-1, len(t))
    ax.set_ylim(0, 108)
    ax.set_xlabel(f"{len(t)} socios con al menos 200 préstamos, ordenados")
    ax.set_ylabel("% en riesgo")
    eje_pct(ax)
    guardar(fig, "slide10b_riesgo_por_socio")


def f11():
    d = features_train()
    sem = pd.DataFrame({
        "riesgo": semanal(d["fundraisingDate"], d["en_riesgo"]) * 100,
        "riesgo_rezagado_21a28d": semanal(d["fundraisingDate"], d["riesgo_rezagado_21a28d"]) * 100,
        "financiado_cohorte_2a3d": semanal(d["fundraisingDate"], d["financiado_cohorte_2a3d"]) * 100,
        "n": semanal(d["fundraisingDate"], d["en_riesgo"], "size"),
    }).sort_index()
    sem = sem[sem["n"] >= 1000]  # semanas completas
    verificar("correlación semanal sin suavizar con el % en riesgo (rezagado 21-28 d, cohorte 2-3 d)",
              [round(sem[c].corr(sem["riesgo"]), 2) for c in ["riesgo_rezagado_21a28d", "financiado_cohorte_2a3d"]],
              [0.71, -0.59], 1e-9)
    suave = sem.rolling(4, center=True, min_periods=3).mean()
    fig, ax = figura((6.0, 4.1))
    sombrear(ax, *ATIPICO, "feb-jun 2025")
    series = [("riesgo", "% en riesgo de la semana (lo que queremos anticipar)", TINTA, "-", 2.6),
              ("riesgo_rezagado_21a28d", "% en riesgo de los publicados hace 21-28 días", VERDE, "-", 2),
              ("financiado_cohorte_2a3d", "% financiado de los publicados hace 2-3 días", "#8FCFA9", ":", 2)]
    for col, etiqueta, color, ls, lw in series:
        ax.plot(suave.index, suave[col], color=color, ls=ls, lw=lw, label=etiqueta)
    ax.set_ylim(0, 66)
    ax.set_yticks(range(0, 61, 10))
    eje_pct(ax)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: {1: "ene", 7: "jul"}[matplotlib.dates.num2date(v).month] + f" {matplotlib.dates.num2date(v).year}"))
    fig.legend(loc="outside upper left", ncols=1, fontsize=10, title="promedio móvil de 4 semanas", title_fontsize=10,
               alignment="left")
    guardar(fig, "slide11_estado_plataforma")


def f12():
    from sklearn.metrics import roc_curve
    oof = pd.read_parquet(PREDICCIONES / "E3_LGBM_optimizado.parquet", engine="fastparquet")
    ks = np.linspace(0, 1, 101)
    curvas = np.array([curva_recall(g["en_riesgo"], g["puntaje"], ks)[0] for _, g in oof.groupby("fold")])
    rec = 100 * curvas.mean(axis=0)
    # ROC promediada por fold (aciertos en una grilla común de falsas alarmas), como la curva de recall:
    # su área es la AUC media de la CV
    fpr_grilla = np.linspace(0, 1, 2001)
    tprs, aucs = [], []
    for _, g in oof.groupby("fold"):
        fpr, tpr, _ = roc_curve(g["en_riesgo"], g["puntaje"])
        t = np.interp(fpr_grilla, fpr, tpr)
        t[0] = 0
        tprs.append(t)
        aucs.append(roc_auc_score(g["en_riesgo"], g["puntaje"]))
    tpr_media = np.mean(tprs, axis=0)
    area = np.trapezoid(tpr_media, fpr_grilla)
    verificar("AUC media de la CV del LightGBM optimizado (registro, E3_LGBM_optimizado)",
              [round(np.mean(aucs), 4), round(area, 3)], [round(registro().loc["E3_LGBM_optimizado", "auc_media"], 4),
                                                         round(np.mean(aucs), 3)], 1e-9)
    fig, (ax0, ax) = figura((11.0, 4.1), ncols=2)
    x, y = 100 * fpr_grilla, 100 * tpr_media
    ax0.fill_between(x, 0, y, color=VERDE_MUY_CLARO, lw=0, zorder=0)
    ax0.plot([0, 100], [0, 100], color=GRIS, lw=1.2, ls=":")
    ax0.text(78, 68, "azar", color=GRIS, fontsize=10)
    ax0.plot(x, y, color=VERDE, lw=2.4)
    ax0.text(55, 30, f"AUC = área = {num(area, 3)}", fontsize=11, fontweight="bold", color=VERDE, ha="center")
    ax0.set_title("Curva ROC", loc="left", fontsize=10.5, fontweight="bold", color=TINTA)
    ax0.set_xlabel("falsas alarmas (% de los no en riesgo marcados)")
    ax0.set_ylabel("aciertos (% de los en riesgo detectados)")
    ax.plot([0, 100], [0, 100], color=GRIS, lw=1.2, ls=":")
    ax.text(82, 74, "azar", color=GRIS, fontsize=10)
    ax.plot(100 * ks, rec, color=VERDE, lw=2.4)
    r20 = rec[20]
    ax.plot([20, 20], [0, r20], color=TINTA, lw=1, ls=":")
    ax.scatter([20], [r20], s=60, color=VERDE, zorder=5, edgecolor=BLANCO, lw=1.5)
    ax.annotate(f"ayudando al 20%\nse llega al {pct(r20)}\nde los en riesgo", xy=(20, r20), xytext=(52, 36), va="top",
                fontsize=10.5, fontweight="bold", color=VERDE, arrowprops=dict(arrowstyle="-", color=VERDE, lw=1))
    ax.set_title("Traducido a Kiva: recall en el top k%", loc="left", fontsize=10.5, fontweight="bold", color=TINTA)
    ax.set_xlabel("% de préstamos ayudados (mayor puntaje primero)")
    ax.set_ylabel("% de los en riesgo alcanzados")
    for a in (ax0, ax):
        a.set_xlim(0, 100)
        a.set_ylim(0, 102)
        eje_pct(a)
        eje_pct(a, "x")
    fig.suptitle("validación cruzada (6 folds, 2024-T1 a 2025-T2)", x=0.01, ha="left", fontsize=10, color=GRIS)
    guardar(fig, "slide12_curva_recall_cv")


def lineas_por_fold(ax, series, estilos):
    x = np.arange(len(FOLDS))
    ax.axvspan(3.5, 5.5, color=VERDE_MUY_CLARO, lw=0, zorder=0)
    ax.text(4.5, 0.98, "2025", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10,
            color=VERDE, fontweight="bold")
    for nombre, valores in series.items():
        e = estilos[nombre]
        ax.plot(x, valores, color=e["color"], lw=e.get("lw", 1.8), ls=e.get("ls", "-"), marker=e.get("marker", "o"),
                ms=5, label=nombre, zorder=e.get("z", 3))
    ax.set_xticks(x, FOLDS)
    ax.set_xlim(-0.3, 5.5)
    ax.set_xlabel("fold de validación (trimestre)")
    ax.set_ylabel("AUC")


def f14():
    r = registro()
    series = {"B2: solo monto": r.loc["B2_solo_monto", FOLDS], "B3: monto + socio": r.loc["B3_monto_socio", FOLDS],
              "B1: historial del socio": r.loc["B1_historial_socio", FOLDS]}
    estilos = {"B2: solo monto": dict(color=VERDE, lw=2.4, z=4), "B3: monto + socio": dict(color=TINTA, marker="s"),
               "B1: historial del socio": dict(color=GRIS, marker="^", ls="--")}
    fig, ax = figura((6.0, 4.0))
    lineas_por_fold(ax, series, estilos)
    for (nombre, v), dy in zip(series.items(), [0.006, -0.006, 0]):
        ax.text(5.12, v.iloc[-1] + dy, num(v.iloc[-1], 3), fontsize=10, fontweight="bold", color=estilos[nombre]["color"],
                va="center")
    ax.legend(loc="lower left")
    ax.set_ylim(0.65, 0.9)
    guardar(fig, "slide14_baselines_por_fold")


FAMILIAS_E1 = {"E1_logistica_L2": "Logística L2", "E1_logistica_L1": "Logística L1", "E1_ARD_seleccion_L2": "ARD + logística L2",
               "E1_kNN": "kNN", "E1_arbol": "Árbol de decisión", "E1_ARD_lineal": "ARD lineal", "E1_LDA": "LDA",
               "E1_QDA": "QDA", "E1_NB": "Naive Bayes"}


def config_e1(nombre):
    m = re.search(r"_(L[12])_C([\d.]+)$|_d(\d+)$|_k(\d+)$|_reg([\d.]+)$", nombre)
    if not m:
        return ""
    if m.group(2):
        return f"C = {num(float(m.group(2)), 2).rstrip('0').rstrip(',')}"
    if m.group(3):
        return f"profundidad {m.group(3)}"
    if m.group(4):
        return f"k = {m.group(4)}"
    return f"reg. {num(float(m.group(5)), 1)}"


def f16():
    r = registro()
    e1 = r[r.index.str.startswith("E1_")]
    filas = []
    for pref, fam in FAMILIAS_E1.items():
        g = e1[e1.index.str.startswith(pref)]
        mejor = g["auc_media"].idxmax()
        etiqueta = fam + (f" ({config_e1(mejor)})" if config_e1(mejor) else "")
        filas.append((etiqueta, round(g.loc[mejor, "auc_media"], 4), pref == "E1_logistica_L2"))
    # Orden por AUC (a 4 decimales); en el empate de las logísticas, arriba la L2 (la referencia de la etapa 2)
    t = pd.DataFrame(filas, columns=["modelo", "auc", "elegida"]).sort_values(["auc", "elegida"])
    fig, ax = figura((6.0, 4.1))
    y = np.arange(len(t))
    colores = [VERDE if e else GRIS_CLARO for e in t["elegida"]]
    ax.barh(y, t["auc"] - 0.5, left=0.5, height=0.62, color=colores)
    for yi, v, e in zip(y, t["auc"], t["elegida"]):
        ax.text(v + 0.004, yi, num(v, 3), va="center", fontsize=10, fontweight="bold", color=VERDE if e else TINTA)
    b2 = r.loc["B2_solo_monto", "auc_media"]
    ax.axvline(b2, color=TINTA, lw=1.2, ls="--")
    ax.text(b2 + 0.005, 0, f"B2, solo monto:\n{num(b2, 3)}", ha="left", va="center", fontsize=10, color=TINTA)
    ax.set_yticks(y, t["modelo"])
    ax.set_xlim(0.5, 0.95)
    ax.set_ylim(-0.6, len(t) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("AUC media en la CV (0,5 = azar)")
    guardar(fig, "slide16_etapa1_auc")


def f17():
    r = registro()
    nombres = {"LightGBM": "E2_LGBM_reducido", "XGBoost": "E2_XGB_reducido", "CatBoost": "E2_CAT_reducido",
               "Random Forest": "E2_RF_reducido", "Logística L2": "E1_logistica_L2_C1"}
    series = {k: r.loc[v, FOLDS] for k, v in nombres.items()}
    estilos = {"LightGBM": dict(color=VERDE, lw=2.6, z=5), "XGBoost": dict(color=TINTA, marker="s", lw=1.5),
               "CatBoost": dict(color=GRIS, marker="D", ls="--", lw=1.5), "Random Forest": dict(color=VERDE_CLARO, marker="^"),
               "Logística L2": dict(color=GRIS, marker="v", ls=":", lw=1.5)}
    fig, ax = figura((6.0, 4.1))
    lineas_por_fold(ax, series, estilos)
    for nombre in ["LightGBM", "Logística L2"]:
        m = r.loc[nombres[nombre], "auc_media"]
        ax.text(-0.25, series[nombre].iloc[0] + (0.004 if nombre == "LightGBM" else -0.006), f"media {num(m, 3)}",
                fontsize=10, fontweight="bold", color=estilos[nombre]["color"] if nombre == "LightGBM" else TINTA,
                va="bottom" if nombre == "LightGBM" else "top")
    ax.legend(loc="lower left", ncols=2, columnspacing=1)
    ax.set_ylim(0.84, 0.955)
    guardar(fig, "slide17_etapa2_auc_por_fold")


def f20():
    r = arimax_cv()
    pron, sem = r["pron"], r["sem"]
    real = sem.loc["2024-01-01":, "pct"]
    fig, ax = figura((6.0, 4.1))
    sombrear(ax, *ATIPICO, "feb-jun 2025")
    ax.plot(real.index, real, color=TINTA, lw=2.2, label="% en riesgo real")
    estilos = {1: (VERDE, "-", "ARIMAX con calendario: pronóstico para la última semana publicada"),
               4: (GRIS, "--", "ARIMAX con calendario: pronóstico para la semana que empieza")}
    for h, (color, ls, etiqueta) in estilos.items():
        g = pron[pron["h"] == h].set_index("semana")
        mae = (g["pct_pred"] - g["pct_real"]).abs().mean()
        ax.plot(g.index, g["pct_pred"], color=color, ls=ls, lw=1.9, label=f"{etiqueta}\nerror medio {num(mae, 1)} pp")
    ax.set_ylim(0, 62)
    ax.set_ylabel("% en riesgo por semana")
    eje_pct(ax)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: {1: "ene", 4: "abr", 7: "jul", 10: "oct"}[matplotlib.dates.num2date(v).month]
        + (f"\n{matplotlib.dates.num2date(v).year}" if matplotlib.dates.num2date(v).month == 1 else "")))
    fig.legend(loc="outside upper center", ncols=1, fontsize=10, handlelength=2.2)
    guardar(fig, "slide20_arimax_semanal")


NOMBRES_GRUPOS = {"monto": "monto", "condiciones_del_préstamo": "condiciones del préstamo", "sector": "sector",
                  "falta_geo": "falta de ubicación", "tags": "tags", "themes": "themes", "prestatario": "prestatario",
                  "socio": "historial del socio", "estado_de_la_plataforma": "estado de la plataforma", "idioma": "idioma",
                  "desembolso": "desembolso previo"}


@una_vez
def caidas():
    cache = PROCESADO / "cache_final"
    completo = pickle.loads((cache / "grupo_completo.pkl").read_bytes())["por_fold"]["auc"]
    lgbm = {NOMBRES_GRUPOS[g]: (completo - pickle.loads((cache / f"grupo_sin_{g}.pkl").read_bytes())["por_fold"]["auc"]).mean()
            for g in NOMBRES_GRUPOS}
    c1 = PROCESADO / "cache_etapa1"
    l2 = pickle.loads((c1 / "E1_logistica_L2_C1.pkl").read_bytes())["por_fold"]["auc"]
    log = {NOMBRES_GRUPOS[g]: (l2 - pickle.loads((c1 / f"G_sin_{g if g == 'falta_geo' else g.replace('_', ' ')}.pkl").read_bytes())["por_fold"]["auc"]).mean()
           for g in NOMBRES_GRUPOS}
    return pd.DataFrame({"LightGBM": lgbm, "logística": log}).sort_values("LightGBM")


def fmt_caida(v):
    return num(v, 3 if round(abs(v), 3) >= 0.001 else 4, signo=v < 0)


def f21():
    t = caidas()["LightGBM"]
    fig, ax = figura((6.0, 4.1))
    y = np.arange(len(t))
    ax.barh(y, t, height=0.62, color=[VERDE if i == len(t) - 1 else GRIS_CLARO for i in y])
    for yi, v in zip(y, t):
        ax.text(max(v, 0) + 0.0008, yi, fmt_caida(v), va="center", fontsize=10, fontweight="bold",
                color=VERDE if yi == len(t) - 1 else TINTA)
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, t.max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("caída de la AUC al sacar el grupo")
    guardar(fig, "slide21_importancia_grupos")


@una_vez
def auc_trimestres():
    te = test()
    return pd.Series({q: roc_auc_score(g["y"], g["p"]) for q, g in te.groupby("trimestre")})


def etiqueta_trimestre(q):
    return q + ("\n(solo oct)" if q == "2026-T4" else "")


def f22():
    aq = auc_trimestres()
    cv = registro().loc["E3_LGBM_optimizado", "auc_media"]
    fig, ax = figura((6.0, 4.1))
    x = np.arange(len(aq))
    ax.axhline(cv, color=GRIS, lw=1.4, ls="--")
    ax.plot(x, aq, color=VERDE, lw=2, marker="o", ms=8, markeredgecolor=BLANCO, markeredgewidth=1.5)
    for xi, v in zip(x, aq):
        arriba = v > cv
        ax.text(xi, v + (0.0012 if arriba else -0.0012), num(v, 3), ha="center", va="bottom" if arriba else "top",
                fontsize=10.5, fontweight="bold", color=VERDE)
    ax.text(-0.3, 0.9535, f"promedio de los trimestres de test: {num(aq.mean(), 3)}", fontsize=10.5, fontweight="bold",
            color=TINTA, va="top")
    ax.text(-0.3, 0.9505, f"línea punteada: AUC media de la CV ({num(cv, 3)})", fontsize=10, color=GRIS, va="top")
    ax.set_xticks(x, [etiqueta_trimestre(q) for q in aq.index])
    ax.set_xlim(-0.4, len(aq) - 0.6)
    ax.set_ylim(0.915, 0.955)
    ax.set_ylabel("AUC del trimestre")
    guardar(fig, "slide22_auc_test_por_trimestre")


def f23():
    te = test()
    ks = np.linspace(0.01, 1, 100)
    rec, n_top = curva_recall(te["y"], te["p"], ks)
    prec = 100 * rec * te["y"].sum() / n_top
    rec = 100 * rec
    fig, ax = figura((6.0, 4.1))
    ax.plot(100 * ks, rec, color=VERDE, lw=2.4, label="recall: % de los en riesgo alcanzados")
    ax.plot(100 * ks, prec, color=TINTA, lw=2, ls="--", label="precisión: % de los ayudados que están en riesgo")
    i = 19
    ax.axvline(20, color=GRIS, lw=1, ls=":")
    for v, color, dy in [(rec[i], VERDE, -9), (prec[i], TINTA, 6)]:
        ax.scatter([20], [v], s=55, color=color, zorder=5, edgecolor=BLANCO, lw=1.5)
        ax.text(21.5, v + dy, pct(v, 1), fontsize=11, fontweight="bold", color=color, va="center")
    ax.axhline(100 * te["y"].mean(), color=GRIS_CLARO, lw=1.2)
    ax.text(99, 100 * te["y"].mean() - 1.5, f"{pct(100 * te['y'].mean(), 1)} en riesgo (precisión al azar)", ha="right",
            va="top", fontsize=10, color=GRIS)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("% de préstamos ayudados (k)")
    ax.set_ylabel("%")
    eje_pct(ax)
    eje_pct(ax, "x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=1)
    guardar(fig, "slide23_recall_precision_test")


def f24():
    t = tabla_de_notebook("13_modelo_final.ipynb", 21, 0).astype(float)  # "test, total" (68 semanas)
    estr = {"fijo 20%": "20% fijo", "ARIMAX": "ARIMAX", "ARIMAX +10%": "ARIMAX\n+10%",
            "suma de probabilidades": "suma de\nprob.", "oráculo (% real)": "cantidad\nexacta"}
    fig, ax = figura((5.05, 4.1))
    x = np.arange(len(estr))
    w = 0.38
    for dx, col, color, etiqueta in [(-w / 2, "recall %", VERDE, "recall: % de los en riesgo alcanzados"),
                                     (w / 2, "precisión %", GRIS_CLARO, "precisión: % de los ayudados en riesgo")]:
        v = t.loc[list(estr), col].to_numpy()
        ax.bar(x + dx, v, width=w, color=color, label=etiqueta)
        for xi, vi in zip(x, v):
            ax.text(xi + dx, vi - 2, pct(vi), ha="center", va="top", fontsize=10, fontweight="bold",
                    color=BLANCO if color == VERDE else TINTA, rotation=90)
    # La "cantidad exacta" ayuda tantos como los que realmente están en riesgo esa semana (no es un techo del recall)
    ax.axvline(x[-1] - 0.5, color=GRIS, lw=1, ls=":")
    ax.set_xticks(x, [f"{n}\n{num(t.loc[e, 'ayudados por semana'])}/sem." for e, n in estr.items()], fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% en test")
    eje_pct(ax)
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper center", ncols=1, fontsize=10)
    guardar(fig, "slide24_estrategias_semanales")


def f25():
    te = test()
    g = te.groupby("trimestre")
    t = pd.DataFrame({"real": g["y"].mean(), "fijo": g["p"].mean(), "Platt": g["p_rec"].mean(), "reent": g["p_reent"].mean()}) * 100
    fig, ax = figura((6.0, 4.1))
    x = np.arange(len(t))
    ax.plot(x, t["real"], color=TINTA, lw=2.6, marker="o", ms=7, label="% real", zorder=5)
    ax.plot(x, t["reent"], color=VERDE, lw=2.2, marker="s", ms=6, label="reentrenado cada trimestre", zorder=4)
    ax.plot(x, t["fijo"], color=VERDE_CLARO, lw=2, marker="^", ms=6, label="modelo fijo")
    ax.plot(x, t["Platt"], color=GRIS, lw=1.6, ls="--", marker="v", ms=6, label="modelo fijo con Platt")
    tot = {"real": te["y"].mean(), "reentrenado": te["p_reent"].mean(), "fijo": te["p"].mean(), "Platt": te["p_rec"].mean()}
    ax.text(-0.25, 38.5, "Todo el test: " + " · ".join(f"{k} {pct(100 * v, 1)}" for k, v in tot.items()), fontsize=10,
            fontweight="bold", color=TINTA, va="top")
    ax.set_xticks(x, [etiqueta_trimestre(q) for q in t.index])
    ax.set_ylim(0, 39)
    ax.set_ylabel("% en riesgo")
    eje_pct(ax)
    ax.legend(loc="lower left", ncols=2, columnspacing=1)
    guardar(fig, "slide25_predicho_vs_real_test")


# ---------------------------------------------------------------------------- anexo

def fA1():
    p = prestamos_train()
    f = p["fundraisingDate"].dt.tz_convert(None)
    m = f.dt.month.between(2, 6)
    p = p.assign(anio=f.dt.year)[m & f.dt.year.isin([2024, 2025])]
    grandes = p.groupby("socio_nombre")["id"].size().sort_values(ascending=False).head(8).index
    t = p.groupby(["socio_nombre", "anio"])["en_riesgo"].mean().unstack() * 100
    t = t.loc[grandes]
    t.index = [socio_corto(s) for s in t.index]
    tot = p.groupby("anio")["en_riesgo"].mean() * 100
    t = pd.concat([pd.DataFrame([tot.to_numpy()], index=["Total"], columns=tot.index), t])
    fig, ax = figura(ANEXO)
    x = np.arange(len(t))
    for dx, anio, color in [(-0.2, 2024, GRIS_CLARO), (0.2, 2025, VERDE)]:
        b = ax.bar(x + dx, t[anio], width=0.38, color=color, label=f"feb-jun {anio}")
        ax.bar_label(b, [pct(v) for v in t[anio]], fontsize=10, fontweight="bold", padding=2,
                     color=VERDE if anio == 2025 else GRIS)
    ax.set_xticks(x, t.index)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.axvline(0.6, color=GRIS_CLARO, lw=1)
    ax.set_ylim(0, t.max().max() * 1.2)
    ax.set_ylabel("% en riesgo")
    eje_pct(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.text(len(t) - 0.5, -0.17, "Los 8 socios con más préstamos en feb-jun 2024 y 2025.", transform=ax.get_xaxis_transform(),
            ha="right", fontsize=10, color=GRIS)
    guardar(fig, "slideA1_feb_jun_2025_vs_2024")


DESC_CORTA = {
    "log_monto": "monto del préstamo (log10, USD)",
    "monto_relativo_socio": "monto / monto típico del socio (365 días)",
    "socio_pct_riesgo_90d_suav": "% en riesgo del socio, 111 a 21 días antes",
    "socio_n_90d": "préstamos del socio en esa ventana",
    "socio_riesgo_relativo": "% en riesgo del socio / % global",
    "socio_cobra_intereses": "el socio cobra intereses",
    "lenderRepaymentTerm": "plazo de devolución (meses)",
    "repaymentInterval": "frecuencia de pago",
    "perdida_cambio": "quién asume la pérdida cambiaria",
    "flexibleFundraisingEnabled": "recaudación flexible",
    "gender": "género",
    "borrowerCount": "cantidad de prestatarios",
    "es_grupal": "más de un prestatario",
    "sector": "sector",
    "tipo": "vía socio o directo",
    "idioma": "idioma de la descripción",
    "n_themes": "cantidad de themes",
    "dias_desembolso_previo": "días desde el desembolso previo",
    "desembolsado_antes": "desembolsado antes de publicar",
    "riesgo_rezagado_21a28d": "% en riesgo, publicados hace 21-28 días",
    "financiado_cohorte_2a3d": "% financiado, publicados hace 2-3 días",
    "recaudando": "préstamos recaudando en ese momento",
    "falta_geo": "sin latitud/longitud",
}
TIPO_CORTO = {"numerica": "num.", "categorica": "cat.", "booleana": "bool."}


def tabla(ax, filas, anchos, cab, negrita_col0=True, destacar=None, alto_fila=None, fs=10):
    """Tabla dibujada con texto (fuente del estilo). anchos: fracción del eje para cada columna."""
    ax.axis("off")
    n = len(filas) + 1
    h = alto_fila or 1 / n
    xs = np.r_[0, np.cumsum(anchos)[:-1]]
    for j, c in enumerate(cab):
        ax.text(xs[j] + (anchos[j] if j and isinstance(filas[0][j], (int, float)) else 0), 1 - h / 2, c,
                ha="right" if j and isinstance(filas[0][j], (int, float)) else "left", va="center", fontsize=fs,
                fontweight="bold", color=TINTA, transform=ax.transAxes)
    ax.plot([0, sum(anchos)], [1 - h, 1 - h], color=TINTA, lw=0.8, transform=ax.transAxes, clip_on=False)
    for i, fila in enumerate(filas):
        y = 1 - h * (i + 1.5)
        resaltada = destacar is not None and i == destacar
        for j, v in enumerate(fila):
            es_num = isinstance(v, (int, float))
            ax.text(xs[j] + (anchos[j] if es_num else 0), y, num(v, 3) if isinstance(v, float) else str(v),
                    ha="right" if es_num else "left", va="center", fontsize=fs, transform=ax.transAxes,
                    color=VERDE if resaltada else TINTA,
                    fontweight="bold" if resaltada or (j == 0 and negrita_col0) else "normal")
        ax.plot([0, sum(anchos)], [y - h / 2, y - h / 2], color=GRIS_CLARO, lw=0.6, transform=ax.transAxes, clip_on=False)


def fA2():
    tipos = F.COLUMNAS_REDUCIDO
    orden = list(DESC_CORTA)
    filas = [(c, TIPO_CORTO[tipos[c]], DESC_CORTA[c]) for c in orden]
    fig, axs = figura(ANEXO, ncols=2)
    mitad = (len(filas) + 1) // 2
    for ax, parte in zip(axs, [filas[:mitad], filas[mitad:]]):
        tabla(ax, parte, [0.39, 0.08, 0.53], ["variable", "tipo", "descripción"], alto_fila=1 / (mitad + 1))
    guardar(fig, "slideA2a_variables")

    etiquetas = M.cargar_referencia()["etiquetas"]
    tags = [e.removeprefix("tag_") for e in etiquetas if e.startswith("tag_")]
    themes = [e.removeprefix("theme_") for e in etiquetas if e.startswith("theme_")]
    fig, ax = figura(ANEXO)
    ax.axis("off")
    ax.text(0, 1, f"{len(tags)} tags (#...)", fontsize=10.5, fontweight="bold", color=VERDE, transform=ax.transAxes, va="top")
    ax.text(0.6, 1, f"{len(themes)} themes", fontsize=10.5, fontweight="bold", color=VERDE, transform=ax.transAxes, va="top")
    def lista(items, x0, cols, ancho):
        por_col = int(np.ceil(len(items) / cols))
        for i, it in enumerate(items):
            ax.text(x0 + (i // por_col) * ancho, 0.9 - (i % por_col) * (0.88 / por_col), it.replace("_", " "),
                    fontsize=10, color=TINTA, transform=ax.transAxes, va="top")
    lista(tags, 0, 3, 0.2)
    lista(themes, 0.6, 2, 0.2)
    ax.text(1, -0.02, f"{len(tags) + len(themes)} booleanas: tags y themes con al menos 500 préstamos en train; "
            f"más las {len(filas)} de la tabla A2a = {len(filas) + len(tags) + len(themes)} variables.",
            fontsize=10, color=GRIS, transform=ax.transAxes, ha="right", va="top")
    guardar(fig, "slideA2b_tags_y_themes")


def fA3():
    r = registro()
    e1 = r[r.index.str.startswith("E1_")]
    filas = []
    for pref, fam in FAMILIAS_E1.items():
        for n in e1.index[e1.index.str.startswith(pref)]:
            nombre = (fam + (f" ({config_e1(n)})" if config_e1(n) else "")).replace("Árbol de decisión", "Árbol").replace(
                "profundidad", "prof.")
            filas.append([nombre] + [float(e1.loc[n, f]) for f in FOLDS] + [float(e1.loc[n, "auc_media"])])
    mejor = int(np.argmax([f[-1] for f in filas]))
    fig, axs = figura(ANEXO, ncols=2)
    mitad = (len(filas) + 1) // 2
    cab = ["configuración"] + [f[2:] for f in FOLDS] + ["media"]  # 24-T1 ... 25-T2
    anchos = [0.34] + [0.094] * 7
    for k, (ax, parte) in enumerate(zip(axs, [filas[:mitad], filas[mitad:]])):
        d = mejor - k * mitad
        tabla(ax, parte, anchos, cab, negrita_col0=False, destacar=d if 0 <= d < len(parte) else None,
              alto_fila=1 / (mitad + 1))
    guardar(fig, "slideA3_auc_etapa1")


def fA4():
    r = recalibracion_cv()
    d, perdida = r["datos"], r["perdida"]
    estilos = {"sin recalibrar": (TINTA, "-", "o"), "Platt": (VERDE, "-", "o"), "isotónica": (VERDE_CLARO, "-", "s"),
               "dinámica por nivel": (GRIS, "--", "^"), "dinámica por error": (GRIS, ":", "v")}
    fig, axs = figura(ANEXO, ncols=2, sharey=True)
    for ax, (titulo, es_2025) in zip(axs, [("folds de 2024 (T2 a T4)", False), ("folds de 2025 (período atípico)", True)]):
        g = d[d["fold"].str.startswith("2025") == es_2025]
        for m in METODOS_CAL:
            dd = pd.DataFrame({"y": g["en_riesgo"].to_numpy(float), "p": g[m].to_numpy()})
            q = dd.groupby(pd.qcut(dd["p"].rank(method="first"), 10, labels=False)).mean() * 100
            color, ls, mk = estilos[m]
            ax.plot(q["p"], q["y"], color=color, ls=ls, marker=mk, ms=4.5, lw=1.8 if m == "Platt" else 1.4,
                    zorder=4 if m == "Platt" else 3, label=f"{m}: {num(perdida[m].mean(), 3)}")
        ax.plot([0, 100], [0, 100], color=GRIS_CLARO, lw=1.2, zorder=1, label="calibración perfecta")
        ax.text(2, 97, titulo, ha="left", va="top", fontsize=10.5, fontweight="bold", color=TINTA)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("probabilidad predicha (media del decil)")
        eje_pct(ax)
        eje_pct(ax, "x")
    axs[0].set_ylabel("% real en riesgo")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside right center", fontsize=10,
               title="log loss medio, 2024-T2 a 2025-T2", title_fontsize=10)
    guardar(fig, "slideA4_calibracion_cv")


def fA5():
    d = features_train()[["id", "fundraisingDate", "en_riesgo", "dia_del_mes", "semana_del_mes"]]
    soc = pd.read_parquet(PROCESADO / "prestamos.parquet", engine="fastparquet", columns=["id", "partnerId"])
    d = d.merge(soc, on="id", how="left", validate="one_to_one")
    d["mes"] = d["fundraisingDate"].dt.tz_convert(None).dt.to_period("M")
    d["residuo"] = d["en_riesgo"] - d.groupby(["partnerId", "mes"])["en_riesgo"].transform("mean")
    sin = (d.groupby("semana_del_mes")["en_riesgo"].mean() - d["en_riesgo"].mean()) * 100
    dentro = d.groupby("semana_del_mes")["residuo"].mean() * 100
    dia = d.groupby("dia_del_mes")["en_riesgo"].mean() * 100
    fig, axs = figura(ANEXO, ncols=2, gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    colores = [VERDE if 15 <= int(k) <= 21 else GRIS_CLARO for k in dia.index]
    ax.bar(dia.index, dia, width=0.75, color=colores)
    ax.axhline(100 * d["en_riesgo"].mean(), color=GRIS, lw=1, ls="--")
    ax.text(18, dia.loc[15:21].max() + 2, "días 15-21", ha="center", fontsize=10, fontweight="bold", color=VERDE)
    ax.set_xticks([1, 7, 14, 21, 28, 31])
    ax.set_xlabel("día del mes de publicación")
    ax.set_ylabel("% en riesgo")
    eje_pct(ax)
    ax = axs[1]
    x = np.arange(1, 6)
    for dx, serie, color, lab in [(-0.19, sin, GRIS_CLARO, "total"), (0.19, dentro, VERDE, "dentro de socio y mes")]:
        b = ax.bar(x + dx, serie.to_numpy(), width=0.36, color=color, label=lab)
        ax.bar_label(b, [num(v, 1, signo=True) for v in serie], fontsize=10, fontweight="bold", padding=2,
                     color=VERDE if color == VERDE else GRIS)
    ax.axhline(0, color=TINTA, lw=0.8)
    ax.set_xticks(x, ["1-7", "8-14", "15-21", "22-28", "29-31"])
    ax.set_xlabel("semana del mes (días)")
    ax.set_ylabel("diferencia con el promedio (pp)")
    ax.set_ylim(min(sin.min(), dentro.min()) * 1.35, max(sin.max(), dentro.max()) * 1.3)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1))
    guardar(fig, "slideA5_semana_del_mes")


# Nombres de los grupos del K-means (notebook 11 y CLAUDE.md), por número de grupo verificado en socios_pca_kmeans
GRUPOS_SOCIOS = {3: ("individuales chicos", VERDE), 0: ("montos grandes, plazos largos", TINTA),
                 1: ("grupales", VERDE_CLARO), 2: ("pago al final, agro", GRIS)}


def fA6():
    r = socios_pca_kmeans()
    Z, grupo = r["Z"], r["grupo"]
    tam = 12 + 160 * np.sqrt(r["n_prestamos"] / r["n_prestamos"].max())  # como en el notebook 11
    fig, (ax, ax2) = figura(ANEXO, ncols=2, gridspec_kw={"width_ratios": [1.9, 1]})
    for g, (nombre, color) in GRUPOS_SOCIOS.items():
        m = grupo == g
        ax.scatter(Z[m, 0], Z[m, 1], s=tam[m], color=color, edgecolor=BLANCO, lw=0.8, zorder=3, alpha=0.9,
                   label=f"{nombre}: {m.sum()} socios, {pct(r['riesgo_grupo'][g])} en riesgo")
    ax.axhline(0, color=GRIS_CLARO, lw=1, zorder=1)
    ax.axvline(0, color=GRIS_CLARO, lw=1, zorder=1)
    ax.grid(False)
    ax.set_xlabel(f"CP1 ({pct(r['var'][0])}): grupal, mujer, plazo corto")
    ax.set_ylabel(f"CP2 ({pct(r['var'][1])}): monto,\npago al final, plazo")
    manijas = [plt.Line2D([], [], ls="", marker="o", ms=8, color=h.get_facecolor()[0], label=h.get_label())
               for h in ax.collections]
    ax.legend(handles=manijas, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10, handletextpad=0.3,
              title="grupo (tamaño = préstamos del socio)", title_fontsize=10, alignment="left")
    s = r["silueta"]
    k = int(s.idxmax())
    ax2.plot(s.index, s.to_numpy(), color=GRIS, marker="o", ms=5, lw=1.6)
    ax2.scatter([k], [s[k]], s=60, color=VERDE, zorder=5, edgecolor=BLANCO, lw=1.2)
    ax2.text(k + 0.25, s[k] + 0.004, f"k = {k}: {num(s[k], 2)}", fontsize=10, fontweight="bold", color=VERDE, va="bottom")
    ax2.set_xticks(s.index)
    ax2.set_ylim(0.15, 0.28)
    ax2.set_xlabel("cantidad de grupos (k)")
    ax2.set_ylabel("silueta media")
    guardar(fig, "slideA6_socios_pca_kmeans")


def fA7():
    t = tabla_de_notebook("12_texto.ipynb", 9)
    t["coeficiente"] = t["coeficiente"].astype(float)
    t["% del socio principal"] = t["% del socio principal"].astype(float)
    # Nombres de pila de prestatarias en los términos: se enmascaran (decisión del proyecto: no publicar nombres)
    t["términos"] = t["términos"].str.replace(r"\bleonila\b", "[nombre]", regex=True)
    fig, axs = figura(ANEXO, ncols=2)
    for ax, hacia, color in [(axs[0], "en riesgo", VERDE), (axs[1], "no en riesgo", GRIS)]:
        g = t[t["hacia"] == hacia].reindex(t[t["hacia"] == hacia]["coeficiente"].abs().sort_values(ascending=False).index).head(10)
        g = g.iloc[::-1]
        y = np.arange(len(g))
        ax.barh(y, g["coeficiente"].abs(), height=0.62, color=[color if s >= 50 else GRIS_CLARO for s in g["% del socio principal"]])
        for yi, (c_, s_) in enumerate(zip(g["coeficiente"].abs(), g["% del socio principal"])):
            ax.text(c_ + 0.15, yi, f"{pct(s_)} en un socio", va="center", fontsize=10, color=TINTA,
                    fontweight="bold" if s_ >= 50 else "normal")
        ax.set_yticks(y, [s.split(" / ")[0][:22] for s in g["términos"]])
        ax.set_xlim(0, g["coeficiente"].abs().max() * 1.75)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel(f"peso hacia «{hacia}» (|coeficiente|)")
    guardar(fig, "slideA7_terminos_texto")


def fA8():
    te = test()
    def seg(g):
        return pd.Series({"n": len(g), "real": 100 * g["y"].mean(), "pred": 100 * g["p_rec"].mean(),
                          "auc": roc_auc_score(g["y"], g["p"]) if g["y"].nunique() == 2 else np.nan})
    gen = te.groupby("gender")[["y", "p", "p_rec"]].apply(seg)
    reg = te.groupby("region")[["y", "p", "p_rec"]].apply(seg)
    trad = {"female": "mujer", "male": "hombre", "nonbinary": "no binario", "unspecified": "sin especificar",
            "Africa": "África", "Asia": "Asia", "South America": "Sudamérica", "Central America": "Centroamérica",
            "North America": "Norteamérica", "Eastern Europe": "Europa del Este", "Middle East": "Medio Oriente", "Oceania": "Oceanía"}
    gen, reg = gen[gen["n"] >= 500].sort_values("n"), reg[reg["n"] >= 500].sort_values("n")
    t = pd.concat([reg, gen])
    etiquetas = [trad.get(i, i) for i in t.index]
    total_auc = roc_auc_score(te["y"], te["p"])
    fig, axs = figura(ANEXO, ncols=2, sharey=True)
    y = np.r_[np.arange(len(reg)), np.arange(len(gen)) + len(reg) + 0.8]
    ax = axs[0]
    ax.axvline(total_auc, color=GRIS, lw=1, ls="--")
    ax.set_ylim(-0.6, y.max() + 1.1)
    ax.text(total_auc + 0.002, y.max() + 0.6, f"total: {num(total_auc, 3)}", ha="left", va="bottom", fontsize=10, color=GRIS)
    ax.scatter(t["auc"], y, s=45, color=[VERDE if a >= total_auc - 0.05 else TINTA for a in t["auc"]], zorder=3)
    for yi, a in zip(y, t["auc"]):
        ax.text(a + 0.006, yi, num(a, 3), va="center", fontsize=10, fontweight="bold", color=TINTA)
    ax.set_yticks(y, etiquetas)
    ax.set_xlim(t["auc"].min() - 0.03, 1.0)
    ax.set_xlabel("AUC en test")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax = axs[1]
    for yi, (r_, p_) in zip(y, zip(t["real"], t["pred"])):
        ax.plot([p_, r_], [yi, yi], color=GRIS_CLARO, lw=3, zorder=1)
    ax.scatter(t["real"], y, s=50, color=TINTA, zorder=3, label="% real")
    ax.scatter(t["pred"], y, s=50, color=VERDE, zorder=3, label="% predicho (con Platt)")
    for yi, (r_, p_) in zip(y, zip(t["real"], t["pred"])):
        dif = round(p_ - r_)
        ax.text(max(r_, p_) + 1.2, yi, f"{num(dif, 0, signo=dif != 0)} pp", va="center", fontsize=10, fontweight="bold",
                color=VERDE if abs(dif) >= 10 else GRIS)
    ax.set_xlim(0, max(t[["real", "pred"]].max()) * 1.25)
    ax.set_xlabel("% en riesgo en test")
    eje_pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.02), ncols=2, columnspacing=1)
    ax.set_xlim(0, 75)
    guardar(fig, "slideA8_equidad_test")


HIPERPARAMETROS = {
    "colsample_bytree": "colsample_bytree (% de columnas por árbol)",
    "min_data_per_group": "min_data_per_group (préstamos por categoría)",
    "learning_rate": "learning_rate (tamaño del paso)",
    "cat_smooth": "cat_smooth (suavizado de categorías)",
    "min_child_samples": "min_child_samples (préstamos por hoja)",
    "subsample": "subsample (% de filas por árbol)",
    "num_leaves": "num_leaves (hojas por árbol)",
    "reg_lambda": "reg_lambda (regularización L2)",
    "reg_alpha": "reg_alpha (regularización L1)",
}


def fA9():
    imp = 100 * fanova().sort_values()
    fig, ax = figura(ANEXO)
    y = np.arange(len(imp))
    destacados = set(imp.nlargest(2).index)
    ax.barh(y, imp.to_numpy(), height=0.66, color=[VERDE if k in destacados else GRIS_CLARO for k in imp.index])
    for yi, (k, v) in zip(y, imp.items()):
        ax.text(v + 0.5, yi, pct(v, 0 if v >= 1 else 1), va="center", fontsize=10, fontweight="bold",
                color=VERDE if k in destacados else TINTA)
    ax.set_yticks(y, [HIPERPARAMETROS.get(k, k) for k in imp.index])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, 52)
    eje_pct(ax, "x")
    ax.set_xlabel("importancia (fANOVA): % de la variación de la AUC entre las 40 pruebas de Optuna")
    guardar(fig, "slideA9_fanova_optuna")


def fA10():
    t = caidas()
    fig, ax = figura(ANEXO)
    x = np.arange(len(t))[::-1]
    t = t.iloc[::-1]
    for dx, col, color in [(-0.19, "LightGBM", VERDE), (0.19, "logística", GRIS_CLARO)]:
        ax.bar(np.arange(len(t)) + dx, t[col], width=0.36, color=color, label=col if col == "LightGBM" else "logística L2")
    # Valores: el más alto de cada par (para que no se pisen), en el color de su modelo
    for xi, (lg, lo) in enumerate(zip(t["LightGBM"], t["logística"])):
        mayor_lgbm = lg >= lo
        ax.text(xi + (-0.19 if mayor_lgbm else 0.19), max(lg, lo) + 0.0012, fmt_caida(max(lg, lo)), ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=VERDE if mayor_lgbm else GRIS)
    ax.set_xticks(np.arange(len(t)), [g.replace(" de la ", " de la\n").replace(" del ", " del\n").replace("falta de ", "falta de\n")
                                      .replace("desembolso ", "desembolso\n") for g in t.index])
    ax.axhline(0, color=TINTA, lw=0.8)
    ax.set_ylabel("caída de la AUC")
    ax.set_ylim(min(0, t.min().min()) - 0.004, t.max().max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    guardar(fig, "slideA10_importancia_logistica_vs_lgbm")


def fA11():
    fig, ax = figura(ANEXO)
    ax.set_xlim(0, 100.5)
    ax.set_ylim(0, 30)
    ax.axis("off")

    def caja(x, y, w, h, titulo, sub="", estilo="dato"):
        fc, ec, ls, color = {"dato": (BLANCO, GRIS, "-", TINTA), "codigo": (VERDE_MUY_CLARO, VERDE, "-", TINTA),
                             "entregable": (VERDE, VERDE, "-", BLANCO)}[estilo]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, ls=ls, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + (1.4 if sub else 0), titulo, ha="center", va="center", fontsize=10, fontweight="bold",
                color=color)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 1.6, sub, ha="center", va="center", fontsize=10, color=color)

    def flecha(puntos):
        xs, ys = zip(*puntos)
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=GRIS, lw=1.2)
        ax.annotate("", xy=puntos[-1], xytext=puntos[-2], arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.2))

    w, g, y1, h1 = 13.2, 1.3, 17.5, 9
    fila1 = [("API Kiva", "GraphQL", "dato"), ("descarga_kiva.py", "~6,5 h", "codigo"), ("data/raw", "bloques .jsonl.gz", "dato"),
             ("procesamiento.py", "target y partición", "codigo"), ("prestamos.parquet", "textos.parquet", "dato"),
             ("features.py", "notebook 03", "codigo"), ("features.parquet", "78 variables", "dato")]
    xs = [i * (w + g) for i in range(len(fila1))]
    for x, (t, s, e) in zip(xs, fila1):
        caja(x, y1, w, h1, t, s, e)
    for a, b in zip(xs[:-1], xs[1:]):
        flecha([(a + w, y1 + h1 / 2), (b, y1 + h1 / 2)])
    # Qué zip trae cada dato
    for i, texto, color in [(2, "Drive", GRIS), (4, "Release + Drive", VERDE)]:
        ax.text(xs[i] + w / 2, y1 - 1.0, texto, ha="center", va="top", fontsize=10, fontweight="bold", color=color)
    ax.text(xs[6] + w / 2 + 1.5, y1 - 1.0, "Release", ha="right", va="top", fontsize=10, fontweight="bold", color=VERDE)

    y2, h2 = 1.5, 8
    fila2 = [("train.py", "entrena", "entregable"), ("modelo_final.pkl", "models/", "dato"), ("predict.py", "predice el test", "entregable"),
             ("predicciones/", "predicciones_test.csv", "dato")]
    x2 = [100 - w - i * (w + g) for i in range(len(fila2))][::-1]
    for x, (t, s, e) in zip(x2, fila2):
        caja(x, y2, w, h2, t, s, e)
    for a, b in zip(x2[:-1], x2[1:]):
        flecha([(a + w, y2 + h2 / 2), (b, y2 + h2 / 2)])
    xf = xs[-1] + w / 2
    flecha([(xf + 3, y1), (xf + 3, 13), (x2[0] + w / 2, 13), (x2[0] + w / 2, y2 + h2)])
    flecha([(xf + 5, y1), (xf + 5, 12), (x2[2] + w / 2 + 2, 12), (x2[2] + w / 2 + 2, y2 + h2)])

    leyenda = ("Release público (GitHub):\n"
               "  kiva_datos_modelo.zip: features.parquet y referencia_features.json\n"
               "  kiva_datos_sin_textos.zip: prestamos.parquet y resumen.json\n"
               "Google Drive, solo para la corrección:\n"
               "  kiva_datos_completos.zip: además textos.parquet y data/raw\n"
               "Notebooks 01-13: leen prestamos.parquet y features.parquet")
    ax.text(0, y2 + h2 + 1.2, leyenda, ha="left", va="top", fontsize=10, color=TINTA, linespacing=1.35)
    guardar(fig, "slideA11_esquema_repositorio")


# ---------------------------------------------------------------------------- índice

def indice():
    pngs = sorted((p for p in SALIDA.glob("*.png") if p.name != "indice.png"),
                  key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)])
    cols = 5
    filas = int(np.ceil(len(pngs) / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(cols * 3.2, filas * 2.4), layout="constrained")
    for ax in axs.ravel():
        ax.axis("off")
    for ax, p in zip(axs.ravel(), pngs):
        with Image.open(p) as im:
            im.thumbnail((900, 600))
            ax.imshow(np.asarray(im.convert("RGB")))
        ax.set_title(p.stem, fontsize=9, color=TINTA, loc="left")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=GRIS_CLARO, lw=0.8))
    fig.savefig(SALIDA / "indice.png", dpi=150)
    plt.close(fig)
    print(f"  indice.png ({len(pngs)} miniaturas)")


FIGURAS = {"03": f03, "04": f04, "09": f09, "10a": f10a, "10b": f10b, "11": f11, "12": f12, "14": f14, "16": f16,
           "17": f17, "20": f20, "21": f21, "22": f22, "23": f23, "24": f24, "25": f25,
           "A1": fA1, "A2": fA2, "A3": fA3, "A4": fA4, "A5": fA5, "A6": fA6, "A7": fA7, "A8": fA8, "A9": fA9, "A10": fA10, "A11": fA11}


def main(prefijos):
    configurar_estilo()
    SALIDA.mkdir(exist_ok=True)
    elegidas = {k: f for k, f in FIGURAS.items() if not prefijos or any(k.startswith(p) for p in prefijos)}
    for k, f in elegidas.items():
        print(k)
        f()
    if not prefijos:
        indice()
    if "22" in elegidas:
        aq = auc_trimestres()
        print("AUC por trimestre de test:", {q: round(v, 4) for q, v in aq.items()},
              f"| promedio de los trimestres {aq.mean():.4f} | total {roc_auc_score(test()['y'], test()['p']):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
