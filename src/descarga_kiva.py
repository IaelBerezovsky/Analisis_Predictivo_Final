"""Descarga de préstamos de Kiva desde la API GraphQL pública.

Toma una muestra aleatoria de IDs por año (semilla fija) y la baja por bloques
a data/raw/ como jsonl.gz. Es reanudable: los bloques ya guardados se saltean.

Uso (desde la raíz del proyecto):
    .venv/Scripts/python src/descarga_kiva.py                 # muestra completa
    .venv/Scripts/python src/descarga_kiva.py --limite 500    # prueba: 500 IDs por año
    .venv/Scripts/python src/descarga_kiva.py --todos         # todos los IDs desde 2023
    .venv/Scripts/python src/descarga_kiva.py --socios        # datos de los socios

Los préstamos se piden con la búsqueda lend.loans filtrando por loanIds y
status:all: devuelve hasta 100 préstamos por petición con todos los campos
(incluidos los expirados) y los mismos préstamos que la consulta por ID con
alias, que con estos campos solo admite 3 por petición (complejidad <= 230).
Los IDs que la API no devuelve son préstamos no públicos (nulos).
"""

import argparse
import gzip
import json
import logging
import random
import sys
import time
from pathlib import Path

import requests
import truststore

# Usar los certificados del sistema operativo (necesario si un antivirus o un
# proxy inspecciona TLS con su propia CA, como Avast en la máquina de desarrollo).
truststore.inject_into_ssl()

URL_API = "https://gateway.production.kiva.org/graphql"
RAIZ = Path(__file__).resolve().parents[1]
SALIDA_POR_DEFECTO = RAIZ / "data" / "raw"

# Rangos de ID aproximados por año de fundraisingDate (búsqueda binaria, nov-2026).
RANGOS_ID = {
    2023: (2_502_542, 2_705_173),
    2024: (2_705_173, 2_907_633),
    2025: (2_907_633, 3_105_536),
    2026: (3_105_536, 3_278_000),
}

# Campos conocidos al publicar + los necesarios para la target. Sin lenders ni
# loanFundraisingInfo. Ver la clasificación completa en CLAUDE.md.
CAMPOS_PRESTAMO = """
id __typename status fundraisingDate plannedExpirationDate raisedDate expiredDate
loanAmount minNoteSize borrowerCount gender anonymizationLevel distributionModel
dafEligible inPfp repaymentInterval lenderRepaymentTerm disbursalDate previousLoanId
researchScore whySpecial description use tags
originalLanguage { isoCode }
video { id }
sector { id name }
activity { id name }
geocode { city state latitude longitude country { isoCode region ppp } }
terms { currency flexibleFundraisingEnabled lossLiabilityCurrencyExchange
        lossLiabilityNonpayment graceMonths repaymentCount }
isMatchable matcherName matchRatio
... on LoanPartner { partnerId themes }
... on LoanDirect { trusteeId yearsInBusiness ageAtTimeOfLoan }
"""

# Datos del socio. Son los valores actuales, no los de la fecha de publicación.
CAMPOS_SOCIO = """
id name status startDate riskRating defaultRate arrearsRate loansAtRiskRate
avgBorrowerCost avgBorrowerCostType chargesFeesInterest currencyExchangeLossRate
loansPosted totalAmountRaised averageTimeToFundDays averageLoanSize
loansToWomenBorrowersPct avgProfitability sector
"""

log = logging.getLogger("descarga_kiva")


def muestra_ids(anio, n, semilla=42):
    """IDs aleatorios del rango del año. El orden es estable para una semilla dada."""
    inicio, fin = RANGOS_ID[anio]
    return random.Random(f"{semilla}-{anio}").sample(range(inicio, fin), n)


def consultar(sesion, query, pausa, reintentos=6):
    """POST a la API con espera creciente ante errores de red, HTTP (403, 5xx) o GraphQL."""
    for intento in range(reintentos):
        time.sleep(pausa)
        try:
            r = sesion.post(URL_API, json={"query": query}, timeout=90)
            if r.status_code == 200:
                datos = r.json()
                if datos.get("data") is not None:
                    return datos["data"]
                motivo = str(datos.get("errors"))[:200]
            else:
                motivo = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            motivo = repr(e)[:200]
        espera = min(5 * 2**intento, 300)
        log.warning("Error (%s). Reintento %d/%d en %d s", motivo, intento + 1, reintentos, espera)
        time.sleep(espera)
    raise RuntimeError("La API falló después de todos los reintentos")


def bajar_prestamos(sesion, ids, pausa):
    """Préstamos de una lista de hasta 100 IDs. Los no públicos no vienen."""
    query = (
        "{ lend { loans(filters: {status: all, loanIds: %s}, limit: %d) "
        "{ values { %s } } } }" % (json.dumps(ids), len(ids), CAMPOS_PRESTAMO)
    )
    return consultar(sesion, query, pausa)["lend"]["loans"]["values"]


def guardar_jsonl_gz(ruta, filas):
    """Escribe a un temporal y renombra, para no dejar bloques a medias."""
    temporal = ruta.with_suffix(".tmp")
    with gzip.open(temporal, "wt", encoding="utf-8") as f:
        for fila in filas:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
    temporal.replace(ruta)


def nueva_sesion():
    sesion = requests.Session()
    sesion.headers.update({"User-Agent": "kiva-predictiva/1.0"})
    return sesion


def id_maximo(sesion, pausa):
    """Mayor ID entre los 100 préstamos publicados más recientemente (newest
    ordena por fecha, no por ID)."""
    query = "{ lend { loans(filters: {status: all}, sortBy: newest, limit: 100) { values { id } } } }"
    return max(v["id"] for v in consultar(sesion, query, pausa)["lend"]["loans"]["values"])


def tareas_muestra(salida, anios, por_anio, limite, por_archivo, semilla):
    """Bloques de la muestra aleatoria por año."""
    tareas = []
    for anio in anios:
        ids = muestra_ids(anio, por_anio, semilla)[: limite or por_anio]
        for k in range(0, len(ids), por_archivo):
            bloque = ids[k : k + por_archivo]
            nombre = f"prestamos_{anio}_{k // por_archivo:03d}_{len(bloque)}.jsonl.gz"
            tareas.append((salida / nombre, bloque))
    return tareas


def tareas_todos(salida, desde, hasta, por_archivo):
    """Bloques de IDs contiguos [desde, hasta]. Las ventanas están alineadas a
    `desde`, así que al subir `hasta` solo se agregan bloques nuevos. Un último
    bloque incompleto lleva el ID final en el nombre; si después se baja el
    bloque completo, los préstamos repetidos se descartan por id al procesar."""
    tareas = []
    for inicio in range(desde, hasta + 1, por_archivo):
        fin = min(inicio + por_archivo - 1, hasta)
        sufijo = "" if fin - inicio + 1 == por_archivo else f"_hasta_{fin}"
        tareas.append((salida / f"todos_{inicio}{sufijo}.jsonl.gz", list(range(inicio, fin + 1))))
    return tareas


def descargar(salida, tareas, por_peticion, pausa):
    salida.mkdir(parents=True, exist_ok=True)
    sesion = nueva_sesion()

    pendientes = [(r, b) for r, b in tareas if not r.exists()]
    log.info("Bloques: %d en total, %d ya guardados, %d pendientes",
             len(tareas), len(tareas) - len(pendientes), len(pendientes))

    inicio = time.time()
    pedidos = bajados = 0
    for i, (ruta, bloque) in enumerate(pendientes, 1):
        filas = []
        for k in range(0, len(bloque), por_peticion):
            filas += bajar_prestamos(sesion, bloque[k : k + por_peticion], pausa)
        guardar_jsonl_gz(ruta, filas)
        pedidos += len(bloque)
        bajados += len(filas)
        transcurrido = time.time() - inicio
        restante = transcurrido / i * (len(pendientes) - i)
        log.info("%s: %d préstamos, %d nulos | total %d/%d IDs, nulos %.1f%% | %.0f s, faltan ~%.0f min",
                 ruta.name, len(filas), len(bloque) - len(filas), pedidos,
                 sum(len(b) for _, b in pendientes), 100 * (1 - bajados / pedidos),
                 transcurrido, restante / 60)
    log.info("Listo: %d préstamos de %d IDs en %.0f s", bajados, pedidos, time.time() - inicio)


def descargar_socios(salida, pausa, por_peticion=8):
    """Datos actuales de cada socio presente en los bloques descargados."""
    ejemplo = {}
    for ruta in sorted(salida.glob("*.jsonl.gz")):
        if ruta.name == "socios.jsonl.gz":
            continue
        with gzip.open(ruta, "rt", encoding="utf-8") as f:
            for linea in f:
                p = json.loads(linea)
                if p.get("partnerId") is not None:
                    ejemplo.setdefault(p["partnerId"], p["id"])
    log.info("Socios distintos: %d", len(ejemplo))

    sesion = nueva_sesion()
    socios = []
    items = sorted(ejemplo.items())
    for k in range(0, len(items), por_peticion):
        alias = " ".join(
            f"s{sid}: loan(id: {lid}) {{ ... on LoanPartner {{ partner {{ {CAMPOS_SOCIO} }} }} }}"
            for sid, lid in items[k : k + por_peticion]
        )
        datos = consultar(sesion, "{ lend { %s } }" % alias, pausa)["lend"]
        socios += [v["partner"] for v in datos.values() if v and v.get("partner")]
    guardar_jsonl_gz(salida / "socios.jsonl.gz", socios)
    log.info("Guardados %d socios en socios.jsonl.gz", len(socios))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--salida", type=Path, default=SALIDA_POR_DEFECTO)
    p.add_argument("--anios", type=int, nargs="+", default=list(RANGOS_ID))
    p.add_argument("--por-anio", type=int, default=25_000, help="IDs muestreados por año")
    p.add_argument("--limite", type=int, default=None,
                   help="usar solo los primeros N IDs de la muestra de cada año (pruebas)")
    p.add_argument("--por-peticion", type=int, default=100, help="IDs por petición (máx. 100)")
    p.add_argument("--por-archivo", type=int, default=1_000, help="IDs por archivo jsonl.gz")
    p.add_argument("--pausa", type=float, default=0.5, help="segundos entre peticiones")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--socios", action="store_true", help="bajar los datos de los socios")
    p.add_argument("--todos", action="store_true",
                   help="bajar todos los IDs contiguos de --desde a --hasta (en lugar de la muestra)")
    p.add_argument("--desde", type=int, default=RANGOS_ID[2023][0], help="primer ID con --todos")
    p.add_argument("--hasta", type=int, default=None,
                   help="último ID con --todos (por defecto, el más reciente publicado)")
    a = p.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    a.salida.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(a.salida / "descarga.log", encoding="utf-8")],
    )
    if a.socios:
        descargar_socios(a.salida, a.pausa)
        return
    if a.todos:
        hasta = a.hasta or id_maximo(nueva_sesion(), a.pausa)
        log.info("Todos los IDs de %d a %d", a.desde, hasta)
        tareas = tareas_todos(a.salida, a.desde, hasta, a.por_archivo)
    else:
        tareas = tareas_muestra(a.salida, a.anios, a.por_anio, a.limite, a.por_archivo, a.semilla)
    descargar(a.salida, tareas, min(a.por_peticion, 100), a.pausa)


if __name__ == "__main__":
    main()
