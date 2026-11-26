"""Construcción del dataset a partir de los bloques descargados.

Lee data/raw (todos_*.jsonl.gz y socios.jsonl.gz), arma una
fila plana por préstamo, calcula la target y la partición temporal y guarda en
data/processed:
    prestamos.parquet   variables + en_riesgo + particion (sin texto)
    textos.parquet      id, description, use, whySpecial
    resumen.json        conteos de cada paso (para notebooks/01_datos.ipynb)

Uso (desde la raíz del proyecto):
    .venv/Scripts/python src/procesamiento.py
"""

import gzip
import json
import logging
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CRUDO = RAIZ / "data" / "raw"
PROCESADO = RAIZ / "data" / "processed"

DIAS_RIESGO = 21
INICIO_TRAIN = pd.Timestamp("2023-01-01", tz="UTC")
INICIO_TEST = pd.Timestamp("2025-07-01", tz="UTC")
FIN_TEST = pd.Timestamp("2026-11-01", tz="UTC")  # exclusivo: test llega al 31/10/2026
# Fin de la descarga completa (descarga.log, "Listo" 2026-11-24 02:21 hora local, UTC-3).
# Solo se usa si no se puede leer la fecha de modificación de un bloque.
FIN_DESCARGA = pd.Timestamp("2026-11-24 05:21:21", tz="UTC")

# Rangos de ID por año, iguales a los de descarga_kiva.py (para los nulos por año).
RANGOS_ID = {2023: (2_502_542, 2_705_173), 2024: (2_705_173, 2_907_633),
             2025: (2_907_633, 3_105_536), 2026: (3_105_536, 3_277_998)}

# El nombre del prestatario no se descarga ni se usa (decisión en CLAUDE.md).
COLUMNAS_TEXTO = ["description", "use", "whySpecial"]
COLUMNAS_FECHA = ["fundraisingDate", "raisedDate", "expiredDate", "plannedExpirationDate", "disbursalDate"]

# Datos del socio que no cambian con el tiempo. Los indicadores del socio
# (riskRating, defaultRate, arrearsRate, loansPosted, averageTimeToFundDays,
# totalAmountRaised, avgBorrowerCost, ...) y su status son valores de hoy, no de
# la fecha de publicación: no entran (ver CLAUDE.md).
SOCIO_ESTATICO = {"id": "partnerId", "name": "socio_nombre", "startDate": "socio_inicio",
                  "sector": "socio_sector", "chargesFeesInterest": "socio_cobra_intereses"}

log = logging.getLogger("procesamiento")


def _leer_jsonl_gz(ruta):
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        return [json.loads(linea) for linea in f]


def cargar_crudo(carpeta=CRUDO):
    """Préstamos (un DataFrame con los campos anidados aplanados por json_normalize,
    más la fecha de descarga del bloque) y socios."""
    partes = []
    for ruta in sorted(carpeta.glob("todos_*.jsonl.gz")):
        df = pd.json_normalize(_leer_jsonl_gz(ruta), sep="_")
        try:
            df["fecha_descarga"] = pd.Timestamp(ruta.stat().st_mtime, unit="s", tz="UTC")
        except OSError:
            df["fecha_descarga"] = FIN_DESCARGA
        partes.append(df)
    if not partes:
        raise FileNotFoundError(f"No hay bloques todos_*.jsonl.gz en {carpeta}")
    prestamos = pd.concat(partes, ignore_index=True)

    socios = pd.DataFrame(_leer_jsonl_gz(carpeta / "socios.jsonl.gz"))
    log.info("Crudo: %d préstamos en %d bloques, %d socios", len(prestamos), len(partes), len(socios))
    return prestamos, socios


def _slug(texto):
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9a-z]+", "_", texto.lower()).strip("_")


def _indicadoras(listas, prefijo):
    """Una columna booleana por valor de las listas (prefijo_slug)."""
    explotado = listas.explode().dropna()
    nombres = {v: f"{prefijo}_{_slug(v)}" for v in explotado.unique()}
    if len(set(nombres.values())) != len(nombres):
        raise ValueError(f"Dos valores de {prefijo} dan el mismo nombre de columna")
    tabla = pd.crosstab(explotado.index, explotado).astype(bool)
    tabla = tabla.reindex(listas.index, fill_value=False).rename(columns=nombres)
    return tabla[sorted(tabla.columns)]


def aplanar(crudo, socios):
    """Una fila por préstamo con columnas planas, y la tabla de textos aparte.

    Devuelve (prestamos, textos, info). info tiene los duplicados descartados y
    los tags que no son "#..." (se descartan: user_favorite, volunteer_pick y
    volunteer_like los agregan prestamistas o voluntarios; los demás son de
    equipos de prestamistas y no se verificaron).
    """
    duplicados = int(crudo["id"].duplicated().sum())
    c = crudo.drop_duplicates("id").reset_index(drop=True)

    def col(nombre):
        return c[nombre] if nombre in c else pd.Series(pd.NA, index=c.index)

    p = pd.DataFrame({
        "id": c["id"].astype("int64"),
        "tipo": c["__typename"],
        "status": c["status"],
        **{f: pd.to_datetime(col(f), utc=True) for f in COLUMNAS_FECHA},
        "fecha_descarga": c["fecha_descarga"],
        "loanAmount": pd.to_numeric(c["loanAmount"]),
        "borrowerCount": c["borrowerCount"].astype("Int64"),
        "gender": c["gender"],
        "anonymizationLevel": c["anonymizationLevel"],
        "repaymentInterval": c["repaymentInterval"],
        "lenderRepaymentTerm": c["lenderRepaymentTerm"].astype("Int64"),
        "idioma": col("originalLanguage_isoCode"),
        "sector": col("sector_name"),
        "activity": col("activity_name"),
        "pais": col("geocode_country_isoCode"),
        "region": col("geocode_country_region"),
        "ciudad": col("geocode_city"),
        "state": col("geocode_state"),
        "lat": pd.to_numeric(col("geocode_latitude")),
        "lon": pd.to_numeric(col("geocode_longitude")),
        "moneda": col("terms_currency"),
        "flexibleFundraisingEnabled": col("terms_flexibleFundraisingEnabled").astype("boolean"),
        "perdida_cambio": col("terms_lossLiabilityCurrencyExchange"),
        "perdida_impago": col("terms_lossLiabilityNonpayment"),
        "tiene_video": col("video_id").notna(),
        "tiene_prestamo_previo": col("previousLoanId").notna(),
        "partnerId": col("partnerId").astype("Int64"),
        "trusteeId": col("trusteeId").astype("Int64"),
        "yearsInBusiness": col("yearsInBusiness"),  # categoría (p. ej. "five_year")
        "ageAtTimeOfLoan": pd.to_numeric(col("ageAtTimeOfLoan")),
    })

    # disbursalDate posterior a la publicación se actualiza al desembolsar (84% después de
    # raisedDate, ver notebooks/00): solo se usa el desembolso previo y la cruda no queda.
    antes = p["disbursalDate"] <= p["fundraisingDate"]
    p["dias_desembolso_previo"] = ((p["fundraisingDate"] - p["disbursalDate"]) / pd.Timedelta(days=1)).where(antes)
    p["desembolsado_antes"] = antes.fillna(False).astype(bool)
    p = p.drop(columns="disbursalDate")

    s = socios[list(SOCIO_ESTATICO)].rename(columns=SOCIO_ESTATICO)
    s["partnerId"] = s["partnerId"].astype("Int64")
    s["socio_inicio"] = pd.to_datetime(s["socio_inicio"], utc=True)
    s["socio_cobra_intereses"] = s["socio_cobra_intereses"].astype("boolean")
    p = p.merge(s, on="partnerId", how="left")

    vacia = pd.Series([[]] * len(c), index=c.index)
    tags = col("tags").where(col("tags").notna(), vacia)
    themes = col("themes").where(col("themes").notna(), vacia)
    otros_tags = tags.explode().dropna()
    otros_tags = otros_tags[~otros_tags.str.startswith("#")].value_counts()
    tags = tags.map(lambda lista: sorted({t for t in lista if t.startswith("#")}))
    themes = themes.map(lambda lista: sorted(set(lista)))
    p["n_tags"] = tags.map(len).astype("int16")
    p["n_themes"] = themes.map(len).astype("int16")
    p = pd.concat([p, _indicadoras(tags, "tag"), _indicadoras(themes, "theme")], axis=1)

    textos = c[["id", *COLUMNAS_TEXTO]].copy()
    textos["id"] = textos["id"].astype("int64")

    info = {"duplicados": duplicados, "tags_descartados": otros_tags.to_dict()}
    log.info("Aplanado: %d préstamos, %d columnas, %d duplicados descartados, %d tags no '#' descartados",
             len(p), p.shape[1], duplicados, len(otros_tags))
    return p, textos, info


def construir_target(p):
    """dias_hasta_financiarse, en_riesgo y caso_target. Devuelve (p, conteo por caso).

    en_riesgo = 1 si se financió en más de 21 días, si expiró, o si sigue en
    fundraising y al descargarlo ya llevaba más de 21 días publicado; 0 si se
    financió en 21 días o menos. Se excluyen los fundraising con 21 días o menos
    (resultado desconocido) y los refunded sin raisedDate.
    """
    p = p.copy()
    dia = pd.Timedelta(days=1)
    p["dias_hasta_financiarse"] = (p["raisedDate"] - p["fundraisingDate"]) / dia
    antiguedad = (p["fecha_descarga"] - p["fundraisingDate"]) / dia

    fundraising = p["status"].eq("fundraising")
    financiado = p["raisedDate"].notna()
    rapido = p["dias_hasta_financiarse"] <= DIAS_RIESGO
    refunded = p["status"].eq("refunded")
    condiciones = [
        p["status"].eq("expired"),
        fundraising & (antiguedad > DIAS_RIESGO),
        fundraising,
        financiado & refunded & rapido,
        financiado & refunded,
        financiado & rapido,
        financiado,
        refunded,
    ]
    casos = [
        "expirado",
        "fundraising > 21 días",
        "fundraising <= 21 días (excluido)",
        "refunded financiado <= 21 días",
        "refunded financiado > 21 días",
        "financiado <= 21 días",
        "financiado > 21 días",
        "refunded sin raisedDate (excluido)",
    ]
    p["caso_target"] = np.select(condiciones, casos, default="otro (excluido)")
    valor = {"expirado": 1, "fundraising > 21 días": 1, "refunded financiado <= 21 días": 0,
             "refunded financiado > 21 días": 1, "financiado <= 21 días": 0, "financiado > 21 días": 1}
    p["en_riesgo"] = p["caso_target"].map(valor).astype("Int8")

    conteo = p["caso_target"].value_counts().to_dict()
    for caso, n in conteo.items():
        log.info("Target: %-36s %7d", caso, n)
    return p, conteo


def asignar_particion(p):
    """train: fundraisingDate en [2023-01-01, 2025-06-30]; test: [2025-07-01, 2026-10-31].
    Los anteriores (2022) y posteriores al 31/10/2026 quedan fuera. Devuelve (p, conteo)."""
    f = p["fundraisingDate"]
    p = p.copy()
    p["particion"] = np.select(
        [f < INICIO_TRAIN, f < INICIO_TEST, f < FIN_TEST],
        ["fuera (antes de 2023)", "train", "test"], default="fuera (después de oct-2026)")
    conteo = p["particion"].value_counts().to_dict()
    for parte, n in conteo.items():
        log.info("Partición: %-28s %7d", parte, n)
    return p, conteo


def nulos_por_anio(ids):
    """IDs pedidos, préstamos devueltos y % de nulos por rango de ID de cada año."""
    filas = []
    for anio, (inicio, fin) in RANGOS_ID.items():
        bajados = int(((ids >= inicio) & (ids < fin)).sum())
        filas.append({"anio": anio, "ids": fin - inicio, "prestamos": bajados,
                      "nulos_pct": round(100 * (1 - bajados / (fin - inicio)), 2)})
    return filas


def construir_dataset(carpeta=CRUDO, destino=PROCESADO):
    crudo, socios = cargar_crudo(carpeta)
    status_crudo = crudo["status"].value_counts().to_dict()
    p, textos, info = aplanar(crudo, socios)
    del crudo
    nulos = nulos_por_anio(p["id"])

    p, conteo_target = construir_target(p)
    pasos = [("descargados (ids únicos)", len(p))]
    p = p[~p["caso_target"].eq("fundraising <= 21 días (excluido)")]
    pasos.append(("sin fundraising de 21 días o menos", len(p)))
    p = p[~p["caso_target"].eq("refunded sin raisedDate (excluido)")]
    pasos.append(("sin refunded sin raisedDate", len(p)))
    p = p[p["en_riesgo"].notna()]
    pasos.append(("sin otros casos sin target", len(p)))
    p, conteo_particion = asignar_particion(p)
    p = p[p["particion"].isin(["train", "test"])].reset_index(drop=True)
    pasos.append(("sin fuera de rango (2022 y después de oct-2026)", len(p)))
    textos = textos[textos["id"].isin(p["id"])].reset_index(drop=True)

    destino.mkdir(parents=True, exist_ok=True)
    p.to_parquet(destino / "prestamos.parquet", engine="fastparquet", index=False)
    textos.to_parquet(destino / "textos.parquet", engine="fastparquet", index=False)
    resumen = {
        "status_crudo": status_crudo,
        "nulos_por_anio": nulos,
        "duplicados": info["duplicados"],
        "tags_descartados": info["tags_descartados"],
        "conteo_target": conteo_target,
        "conteo_particion": conteo_particion,
        "pasos": pasos,
    }
    (destino / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("Guardado: prestamos.parquet %s, textos.parquet %s", p.shape, textos.shape)
    return p, textos, resumen


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    construir_dataset()
