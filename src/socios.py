"""Grupos de socios parecidos (K-means sobre un perfil sin la target) y el historial de riesgo del grupo.

Perfil de un socio (nada usa en_riesgo; todo se conoce al publicar cada préstamo):
- log_monto_mediana: mediana de log10 del monto;
- pct_grupal: % de préstamos con más de un prestatario;
- pct_mujer: % con gender == "female";
- plazo_mediana: mediana de lenderRepaymentTerm (meses);
- pct_pago_al_final: % con repaymentInterval == "at_end";
- sector_*: % por sector (los SECTORES principales y "otros");
- region_*: % por región del mundo.

Dos versiones:
- perfil_por_socio(base, hasta): un perfil por socio con sus préstamos publicados antes de `hasta`
  (para ajustar los grupos y para describirlos).
- perfil_por_prestamo(base): para cada préstamo, el perfil de su socio con los préstamos del socio
  publicados hasta ese préstamo inclusive (todo conocido al publicar). Así un socio nuevo, sin préstamos
  antes del corte, también tiene grupo desde su primer préstamo.

Grupos: ajustar_grupos(base, corte, k) estandariza, pondera por bloque (sector y región valen como una
variable cada uno) y ajusta K-means con los perfiles de los socios con al
menos MIN_PRESTAMOS préstamos antes de `corte` (en la CV, el fin del train de cada fold). grupo_por_prestamo
asigna cada préstamo al centroide más cercano según el perfil de su socio en ese momento.

Historial del grupo (historial_con_grupo): igual que el del socio en features.py (préstamos publicados
entre 111 y 21 días antes, con el grupo que tenían al publicarse), con la cascada de suavizado
socio → grupo → país → global, cada paso con peso 20.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import features as F

SECTORES = ["Agriculture", "Food", "Retail", "Services", "Clothing", "Housing"]  # los 6 más frecuentes antes de 2024
REGIONES = ["Africa", "Asia", "Central America", "Eastern Europe", "Middle East", "North America", "Oceania",
            "South America"]
MIN_PRESTAMOS = 30  # préstamos antes del corte para que un socio entre al ajuste de K-means
SEMILLA = 42


def clave_socio(base):
    return base["partnerId"].astype("Int64").fillna(F.SOCIO_DIRECTO).astype("int64")


def _indicadores(base):
    """Columnas por préstamo que se promedian (o se toma la mediana) para armar el perfil."""
    sector = base["sector"].astype(str)
    region = base["region"].astype(str)
    return pd.DataFrame({
        "log_monto": np.log10(base["loanAmount"].astype(float)),
        "pct_grupal": (base["borrowerCount"].astype(float) > 1).astype(float),
        "pct_mujer": (base["gender"].astype(str) == "female").astype(float),
        "plazo": base["lenderRepaymentTerm"].astype(float),
        "pct_pago_al_final": (base["repaymentInterval"].astype(str) == "at_end").astype(float),
        **{f"sector_{s}": (sector == s).astype(float) for s in SECTORES},
        "sector_otros": (~sector.isin(SECTORES)).astype(float),
        **{f"region_{r}": (region == r).astype(float) for r in REGIONES},
    }, index=base.index)


MEDIANAS = {"log_monto": "log_monto_mediana", "plazo": "plazo_mediana"}


def columnas_perfil():
    return (["log_monto_mediana", "pct_grupal", "pct_mujer", "plazo_mediana", "pct_pago_al_final"]
            + [f"sector_{s}" for s in SECTORES] + ["sector_otros"] + [f"region_{r}" for r in REGIONES])


def pesos():
    """Peso de cada columna estandarizada: los % por sector y por región cuentan como una variable cada uno
    (cada columna del bloque pesa 1/sqrt(columnas del bloque)), así no dominan la distancia."""
    cols = columnas_perfil()
    n_sec = sum(c.startswith("sector_") for c in cols)
    n_reg = sum(c.startswith("region_") for c in cols)
    return np.array([1 / np.sqrt(n_sec) if c.startswith("sector_") else 1 / np.sqrt(n_reg) if c.startswith("region_")
                     else 1.0 for c in cols])


def matriz(perfil, escala):
    """Perfil estandarizado (con la escala ajustada) y ponderado por bloque: la entrada de K-means y del PCA."""
    return escala.transform(perfil[columnas_perfil()]) * pesos()


def perfil_por_socio(base, hasta=None):
    """Perfil de cada socio con sus préstamos publicados antes de `hasta` (todos si es None).
    Devuelve un DataFrame indexado por socio con las columnas del perfil y n_prestamos."""
    sel = base if hasta is None else base[base["fundraisingDate"] < hasta]
    ind = _indicadores(sel)
    g = ind.groupby(clave_socio(sel).to_numpy())
    perfil = g.mean()
    for c, nuevo in MEDIANAS.items():
        perfil[c] = g[c].median()
    perfil = perfil.rename(columns=MEDIANAS)[columnas_perfil()]
    perfil["n_prestamos"] = g.size()
    perfil.index.name = "socio"
    return perfil


def perfil_por_prestamo(base):
    """Perfil del socio de cada préstamo con los préstamos del socio publicados hasta ese préstamo inclusive.
    base tiene que estar ordenada por fundraisingDate (como la deja features.cargar_base)."""
    if not base["fundraisingDate"].is_monotonic_increasing:
        raise ValueError("base tiene que estar ordenada por fundraisingDate")
    ind = _indicadores(base)
    socio = clave_socio(base)
    g = ind.groupby(socio.to_numpy())
    n = g.cumcount().to_numpy() + 1.0
    perfil = g.cumsum().div(n, axis=0)
    for c, nuevo in MEDIANAS.items():
        med = ind[c].groupby(socio.to_numpy()).expanding().median()
        perfil[c] = med.reset_index(level=0, drop=True).reindex(base.index)
    return perfil.rename(columns=MEDIANAS)[columnas_perfil()]


def ajustar_grupos(base, corte, k, min_prestamos=MIN_PRESTAMOS):
    """Estandariza y ajusta K-means con los perfiles de los socios con ≥ min_prestamos préstamos antes de corte."""
    perfil = perfil_por_socio(base, corte)
    perfil = perfil[perfil["n_prestamos"] >= min_prestamos]
    escala = StandardScaler().fit(perfil[columnas_perfil()])
    km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA).fit(matriz(perfil, escala))
    return {"escala": escala, "kmeans": km, "socios": perfil.index.to_numpy(), "corte": corte, "k": k}


def grupo_por_prestamo(perfil_prestamo, grupos):
    """Grupo (0..k-1) de cada préstamo: el centroide más cercano al perfil de su socio en ese momento."""
    return pd.Series(grupos["kmeans"].predict(matriz(perfil_prestamo, grupos["escala"])), index=perfil_prestamo.index)


def historial_con_grupo(base, grupo, ventana=F.VENTANA_HISTORIAL):
    """Historial de 90 días con resultado conocido con la cascada socio → grupo → país → global.
    Devuelve grupo_pct_riesgo_90d_suav, grupo_n_90d y socio_pct_riesgo_90d_suav recalculado (suavizado
    hacia el grupo en vez de hacia el país). ventana: (desde, hasta) en días; solo se cambia para el
    control del test de no-leakage."""
    t, y = base["fundraisingDate"], base["en_riesgo"]
    g_n, g_k = F._historial(t, y, None, *ventana)
    tasa_global = np.where(g_n > 0, g_k / np.maximum(g_n, 1), np.nan)
    p_n, p_k = F._historial(t, y, base["pais"].astype(str), *ventana)
    pais_suav = (p_k + F.PESO_SUAVIZADO * tasa_global) / (p_n + F.PESO_SUAVIZADO)
    gr_n, gr_k = F._historial(t, y, grupo.astype("int64"), *ventana)
    grupo_suav = (gr_k + F.PESO_SUAVIZADO * pais_suav) / (gr_n + F.PESO_SUAVIZADO)
    s_n, s_k = F._historial(t, y, clave_socio(base), *ventana)
    socio_suav = (s_k + F.PESO_SUAVIZADO * grupo_suav) / (s_n + F.PESO_SUAVIZADO)
    return pd.DataFrame({"grupo_pct_riesgo_90d_suav": grupo_suav, "grupo_n_90d": gr_n,
                         "socio_pct_riesgo_90d_suav_grupo": socio_suav}, index=base.index)


def variables_de_grupo(base, perfil_prestamo, corte, k):
    """Ajusta los grupos con lo publicado antes de corte y calcula el historial del grupo para todos los préstamos."""
    grupos = ajustar_grupos(base, corte, k)
    grupo = grupo_por_prestamo(perfil_prestamo, grupos)
    out = historial_con_grupo(base, grupo)
    out["grupo"] = grupo
    return out, grupos
