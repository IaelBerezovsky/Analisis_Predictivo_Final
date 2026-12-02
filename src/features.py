"""Variables del modelo, calculadas para cada préstamo con información disponible al publicarlo.

Para un préstamo publicado en t:

- Los resultados (en_riesgo) de otros préstamos solo se usan si se publicaron al menos 21 días antes
  de t: en ese momento ya se sabe si se financiaron en 21 días.
- Las fechas de financiamiento o expiración solo se usan si son anteriores o iguales a t.
- Los montos de otros préstamos se conocen al publicarlos: se usan los publicados antes de t.

Lo que sale de los datos y no de la historia de cada préstamo (lista de tags y themes) se ajusta
con la partición train (`ajustar_referencia`) y se aplica igual a todo.

Calentamiento: los préstamos publicados antes del 1/3/2023 (en_calentamiento) solo sirven como
historia para las variables de los demás; no se usan para entrenar, validar ni ajustar nada. La
descarga empieza el 1/1/2023, así que sus variables de historia están incompletas (pueden ser NaN).

Uso:
    base = cargar_base()
    ref = ajustar_referencia(base)
    variables, reemplazos = construir_variables(base, ref)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROCESADO = RAIZ / "data" / "processed"

DIA, HORA = pd.Timedelta(days=1), pd.Timedelta(hours=1)
DIAS_RIESGO = 21
VENTANA_HISTORIAL = (111, 21)  # préstamos publicados entre 111 y 21 días antes de t (90 días con resultado conocido)
PESO_SUAVIZADO = 20            # peso de la tasa de referencia, en préstamos
VENTANA_MONTO = 365            # días para la mediana de montos del socio
MIN_TAG_TRAIN = 500            # tags y themes con al menos 500 préstamos en train
INICIO_MODELADO = pd.Timestamp("2023-03-01", tz="UTC")  # antes: período de calentamiento
T0_GRILLA = pd.Timestamp("2022-12-01", tz="UTC")  # origen de la grilla horaria (antes del primer préstamo)
SOCIO_DIRECTO = -1             # clave de socio para los préstamos directos (LoanDirect, sin partnerId)

COLUMNAS_BASE = ["id", "fundraisingDate", "raisedDate", "expiredDate", "particion", "en_riesgo", "loanAmount",
                 "borrowerCount", "lenderRepaymentTerm", "dias_desembolso_previo", "desembolsado_antes", "lat", "lon",
                 "partnerId", "pais", "region", "moneda", "activity", "gender", "repaymentInterval", "idioma",
                 "perdida_cambio", "sector", "flexibleFundraisingEnabled", "tipo", "n_themes", "socio_cobra_intereses"]

# Tipo de cada columna: "numerica", "categorica" o "booleana". Los tags y themes que se usan
# (booleanas, prefijos tag_ y theme_) dependen de train: ver columnas().
COLUMNAS_REDUCIDO = {
    "log_monto": "numerica",
    "socio_pct_riesgo_90d_suav": "numerica",
    "socio_n_90d": "numerica",
    "socio_riesgo_relativo": "numerica",
    "monto_relativo_socio": "numerica",
    "dias_desembolso_previo": "numerica",
    "riesgo_rezagado_21a28d": "numerica",
    "financiado_cohorte_2a3d": "numerica",
    "recaudando": "numerica",
    "borrowerCount": "numerica",
    "lenderRepaymentTerm": "numerica",
    "n_themes": "numerica",
    "desembolsado_antes": "booleana",
    "socio_cobra_intereses": "booleana",
    "falta_geo": "booleana",
    "es_grupal": "booleana",
    "flexibleFundraisingEnabled": "booleana",
    "gender": "categorica",
    "repaymentInterval": "categorica",
    "idioma": "categorica",
    "perdida_cambio": "categorica",
    "sector": "categorica",
    "tipo": "categorica",
}
COLUMNAS_COMPLETO = {
    **COLUMNAS_REDUCIDO,
    "log_monto_por_prestatario": "numerica",
    "pais_pct_riesgo_90d_suav": "numerica",
    "pais_n_90d": "numerica",
    "lat": "numerica",   # NaN si falta (solo árboles)
    "lon": "numerica",
    "moneda": "categorica",
    "pais": "categorica",
    "region": "categorica",
    "activity": "categorica",
}
# Candidatas (etapa 4): están en features.parquet, pero no en REDUCIDO ni en COMPLETO hasta que pasen el
# criterio de selección. Se evalúan con el conjunto "reducido_candidatas" (REDUCIDO + candidatas).
CANDIDATAS = {
    "dia_del_mes": "numerica",
    "semana_del_mes": "numerica",
}
# Variables que dependen del fold (se calculan en src/socios.py con los grupos ajustados en cada fold): no están
# en features.parquet. Se evalúan con el conjunto "reducido_grupo" (REDUCIDO + estas).
POR_FOLD = {
    "grupo_pct_riesgo_90d_suav": "numerica",
}
# Puntaje del submodelo de texto (src/texto.py, encadenado por trimestre): no está en features.parquet.
# Se evalúa con el conjunto "reducido_texto" (REDUCIDO + texto_puntaje).
TEXTO = {
    "texto_puntaje": "numerica",
}

# (descripción, valor de reemplazo cuando no hay dato)
DESCRIPCIONES = {
    "log_monto": ("log10 del monto del préstamo (USD)", ""),
    "socio_pct_riesgo_90d_suav": ("% en riesgo (0-1) de los préstamos del socio publicados entre 111 y 21 días antes, "
                                  "suavizado con peso 20 hacia la tasa del país", "tasa del país (sin historia del socio)"),
    "socio_n_90d": ("préstamos del socio con resultado conocido en esa ventana", "0 = sin historia"),
    "socio_riesgo_relativo": ("% en riesgo del socio en la misma ventana (suavizado con peso 20 hacia la tasa global) "
                              "dividido por la tasa global de la plataforma en la ventana", "1 = igual que el promedio (sin historia del socio)"),
    "monto_relativo_socio": ("log10(monto / mediana de montos del socio en los 365 días previos)", "0 = monto típico (sin historia)"),
    "dias_desembolso_previo": ("días entre el desembolso y la publicación, si el desembolso fue antes", "0 si el desembolso es posterior o no hay fecha"),
    "riesgo_rezagado_21a28d": ("% en riesgo (0-1) de los préstamos publicados entre 21 y 28 días antes (toda la plataforma)",
                               "tasa global conocida en t si no hubo publicados"),
    "financiado_cohorte_2a3d": ("% (0-1) de los publicados entre 2 y 3 días antes que ya se financiaron en t",
                                "último valor anterior con publicados (no hizo falta fuera del calentamiento)"),
    "recaudando": ("préstamos publicados antes de t que seguían recaudando en t", ""),
    "borrowerCount": ("cantidad de prestatarios", ""),
    "lenderRepaymentTerm": ("plazo de devolución a los prestamistas (meses)", ""),
    "n_themes": ("cantidad de themes del préstamo (todos, no solo los frecuentes)", ""),
    "socio_cobra_intereses": ("el socio cobra intereses (dato actual del socio, estructural)", "False en préstamos directos (no hay socio; tipo los distingue)"),
    "desembolsado_antes": ("el socio desembolsó antes de publicar", ""),
    "falta_geo": ("el préstamo no tiene latitud/longitud", ""),
    "es_grupal": ("más de un prestatario", ""),
    "flexibleFundraisingEnabled": ("recaudación flexible habilitada", ""),
    "gender": ("género (female, male, nonbinary, unspecified)", ""),
    "repaymentInterval": ("frecuencia de pago (monthly, irregularly, at_end)", ""),
    "idioma": ("idioma original de la descripción", ""),
    "perdida_cambio": ("quién asume la pérdida por tipo de cambio (lender, none, shared)", ""),
    "sector": ("sector del préstamo", ""),
    "tipo": ("LoanPartner (vía socio) o LoanDirect", ""),
    "log_monto_por_prestatario": ("log10(monto / borrowerCount)", ""),
    "pais_pct_riesgo_90d_suav": ("% en riesgo (0-1) de los préstamos del país publicados entre 111 y 21 días antes, "
                                 "suavizado con peso 20 hacia la tasa global conocida en t", "tasa global (sin historia del país)"),
    "pais_n_90d": ("préstamos del país con resultado conocido en esa ventana", "0 = sin historia"),
    "lat": ("latitud", "NaN (solo árboles)"),
    "lon": ("longitud", "NaN (solo árboles)"),
    "moneda": ("moneda del préstamo", ""),
    "pais": ("país (ISO)", ""),
    "region": ("región del mundo", ""),
    "activity": ("actividad (más específica que el sector)", ""),
    "dia_del_mes": ("día del mes de publicación (1-31, fundraisingDate en UTC); candidata", ""),
    "semana_del_mes": ("semana del mes de publicación (1: días 1-7, 2: 8-14, 3: 15-21, 4: 22-28, 5: 29-31); candidata", ""),
    "grupo_pct_riesgo_90d_suav": ("% en riesgo de los préstamos del grupo de socios (K-means, src/socios.py) publicados entre "
                                  "111 y 21 días antes, suavizado con peso 20 hacia la tasa del país; candidata, por fold",
                                  "tasa del país (sin historia del grupo)"),
    "texto_puntaje": ("probabilidad de la logística sobre TF-IDF de description + use (src/texto.py), entrenada con "
                      "préstamos publicados antes del inicio del trimestre menos 35 días; candidata",
                      "NaN en marzo-junio de 2023 (sin modelo de texto)"),
}


def cargar_base(ruta=PROCESADO / "prestamos.parquet"):
    """Columnas de prestamos.parquet que usan las variables (más los tags y themes)."""
    import fastparquet

    todas = fastparquet.ParquetFile(ruta).columns
    etiquetas = [c for c in todas if c.startswith(("tag_", "theme_"))]
    base = pd.read_parquet(ruta, engine="fastparquet", columns=COLUMNAS_BASE + etiquetas)
    base["en_riesgo"] = base["en_riesgo"].astype(float)
    return base.sort_values(["fundraisingDate", "id"]).reset_index(drop=True)


def en_calentamiento(fechas):
    return fechas < INICIO_MODELADO


def ajustar_referencia(base):
    """Lo que se ajusta con train (sin el calentamiento): la lista de tags y themes."""
    tr = base[(base["particion"] == "train") & ~en_calentamiento(base["fundraisingDate"])]
    etiquetas = [c for c in base.columns if c.startswith(("tag_", "theme_"))]
    return {"etiquetas": [c for c in etiquetas if int(tr[c].sum()) >= MIN_TAG_TRAIN]}


def guardar_referencia(ref, ruta=PROCESADO / "referencia_features.json"):
    Path(ruta).write_text(json.dumps(ref, indent=1, ensure_ascii=False), encoding="utf-8")


def columnas(conjunto, ref):
    """{columna: tipo} del conjunto ("reducido", "completo", "reducido_candidatas", "reducido_grupo" o
    "reducido_texto"), con los tags y themes de train."""
    base = {"reducido": COLUMNAS_REDUCIDO, "completo": COLUMNAS_COMPLETO,
            "reducido_candidatas": {**COLUMNAS_REDUCIDO, **CANDIDATAS},
            "reducido_grupo": {**COLUMNAS_REDUCIDO, **POR_FOLD},
            "reducido_texto": {**COLUMNAS_REDUCIDO, **TEXTO}}[conjunto]
    return {**base, **{c: "booleana" for c in ref["etiquetas"]}}


def _historial(fechas, en_riesgo, grupos=None, desde=VENTANA_HISTORIAL[0], hasta=VENTANA_HISTORIAL[1]):
    """Para cada préstamo: cuántos préstamos del mismo grupo se publicaron en (t - desde, t - hasta]
    y cuántos de ellos quedaron en riesgo. Con hasta ≥ 21 días, su resultado ya se conoce en t."""
    n = np.zeros(len(fechas))
    k = np.zeros(len(fechas))
    claves = np.zeros(len(fechas)) if grupos is None else grupos.to_numpy()
    df = pd.DataFrame({"t": fechas.dt.tz_convert(None).to_numpy(), "y": en_riesgo.to_numpy(), "g": claves, "fila": np.arange(len(fechas))})
    for _, g in df.sort_values(["g", "t"], kind="stable").groupby("g", sort=False):
        t = g["t"].to_numpy()
        acum = np.concatenate([[0.0], np.cumsum(g["y"].to_numpy())])
        fin = np.searchsorted(t, t - np.timedelta64(hasta, "D"), side="right")
        ini = np.searchsorted(t, t - np.timedelta64(desde, "D"), side="right")
        fila = g["fila"].to_numpy()
        n[fila] = fin - ini
        k[fila] = acum[fin] - acum[ini]
    return n, k


def historial_socio_pais(base, ref):
    """Historial de 90 días con resultado conocido: global, del país y del socio, suavizados en cascada.
    Sin historia global (solo en el calentamiento) las tasas quedan NaN."""
    t, y = base["fundraisingDate"], base["en_riesgo"]
    g_n, g_k = _historial(t, y)
    tasa_global = np.where(g_n > 0, g_k / np.maximum(g_n, 1), np.nan)
    p_n, p_k = _historial(t, y, base["pais"].astype(str))
    pais_suav = (p_k + PESO_SUAVIZADO * tasa_global) / (p_n + PESO_SUAVIZADO)
    socio = base["partnerId"].astype("Int64").fillna(SOCIO_DIRECTO).astype("int64")
    s_n, s_k = _historial(t, y, socio)
    socio_suav = (s_k + PESO_SUAVIZADO * pais_suav) / (s_n + PESO_SUAVIZADO)
    # relativo a la plataforma: suavizado hacia la tasa global, dividido por la tasa global (sin historia = 1)
    socio_rel = (s_k + PESO_SUAVIZADO * tasa_global) / (s_n + PESO_SUAVIZADO) / tasa_global
    out = pd.DataFrame({"socio_pct_riesgo_90d_suav": socio_suav, "socio_n_90d": s_n, "socio_riesgo_relativo": socio_rel,
                        "pais_pct_riesgo_90d_suav": pais_suav, "pais_n_90d": p_n}, index=base.index)
    return out, pd.Series(tasa_global, index=base.index), pd.Series(g_n == 0, index=base.index)


def monto_relativo_socio(base):
    """log10(monto / mediana de los montos del socio publicados en los 365 días anteriores a t).
    Devuelve (valor, sin_historia); sin préstamos previos del socio el valor es 0 (monto típico)."""
    df = pd.DataFrame({"t": base["fundraisingDate"].dt.tz_convert(None).to_numpy(), "monto": base["loanAmount"].to_numpy(),
                       "socio": base["partnerId"].astype("Int64").fillna(SOCIO_DIRECTO).astype("int64").to_numpy()},
                      index=base.index)
    df = df.sort_values(["socio", "t"], kind="stable")
    partes = [g.rolling(f"{VENTANA_MONTO}D", on="t", closed="left")["monto"].median()
              for _, g in df.groupby("socio", sort=False)]
    mediana = pd.concat(partes).reindex(base.index)
    sin = mediana.isna()
    valor = np.log10(base["loanAmount"] / mediana).where(~sin, 0.0)
    return valor, sin


def estado_plataforma(base, tasa_global):
    """Estado de la plataforma en t, en una grilla horaria: t se redondea hacia abajo a la hora h ≤ t
    y solo se usan préstamos publicados en horas anteriores a h y eventos con fecha ≤ h.

    - riesgo_rezagado_21a28d: % en riesgo de los publicados entre 21 y 28 días antes (resultado conocido).
    - financiado_cohorte_2a3d: de los publicados entre 2 y 3 días antes, % financiado en h.
    - recaudando: publicados antes de h que en h no se habían financiado ni expirado.
    Ventanas vacías: el rezagado usa la tasa global conocida en t; la cohorte, el último valor de una
    hora anterior que sí tuvo publicados (NaN si no hay ninguno).
    Devuelve (DataFrame, sin_datos) con sin_datos = ventanas vacías."""
    pub = ((base["fundraisingDate"] - T0_GRILLA) // HORA).to_numpy().astype(np.int64)
    if pub.min() < 0:
        raise ValueError("Hay préstamos anteriores al origen de la grilla")
    nh = int(pub.max()) + 1
    inicio = T0_GRILLA + pd.to_timedelta(pub, unit="h")
    publicados = np.bincount(pub, minlength=nh).astype(float)

    def ventana(arr, d_desde, d_hasta):  # suma de arr en las horas h - d_hasta ... h - d_desde
        out = np.zeros(nh)
        for d in range(d_desde, d_hasta + 1):
            out[d:] += arr[:nh - d]
        return out

    # Rezagado: publicados en las horas h-672 ... h-505 (todos con fecha < h - 21 días)
    y = base["en_riesgo"].to_numpy()
    riesgo_pub = np.bincount(pub, weights=np.where(np.isnan(y), 0, y), minlength=nh)
    desconocido = np.bincount(pub, weights=np.isnan(y).astype(float), minlength=nh)
    n_rez = ventana(publicados, 21 * 24 + 1, 28 * 24)
    if ventana(desconocido, 21 * 24 + 1, 28 * 24)[pub].any():
        raise ValueError("La ventana rezagada incluye préstamos sin resultado conocido")
    rez = ventana(riesgo_pub, 21 * 24 + 1, 28 * 24) / np.maximum(n_rez, 1)

    # Cohorte 2-3 días: publicados en las horas h-72 ... h-49, financiados con raisedDate ≤ h
    horas_fin = np.ceil((base["raisedDate"] - inicio) / HORA).to_numpy()  # financiado en h si h - pub ≥ horas_fin
    dmax = 3 * 24
    ok = ~np.isnan(horas_fin) & (horas_fin <= dmax)
    c = np.zeros((nh, dmax + 1), dtype=np.int32)
    np.add.at(c, (pub[ok], horas_fin[ok].astype(int)), 1)
    c = c.cumsum(axis=1)
    fin_coh, n_coh = np.zeros(nh), np.zeros(nh)
    for d in range(2 * 24 + 1, dmax + 1):
        fin_coh[d:] += c[:nh - d, d]
        n_coh[d:] += publicados[:nh - d]
    coh = pd.Series(np.where(n_coh > 0, fin_coh / np.maximum(n_coh, 1), np.nan)).ffill().to_numpy()

    # Recaudando: publicados en horas < h menos los terminados (financiados o expirados) con fecha ≤ h
    fin = base["raisedDate"].fillna(base["expiredDate"])
    h_fin = np.ceil((fin - T0_GRILLA) / HORA).to_numpy()
    terminado = ~np.isnan(h_fin)
    terminados = np.bincount(np.minimum(h_fin[terminado].astype(np.int64), nh), minlength=nh + 1)[:nh].cumsum()
    publicados_antes = np.concatenate([[0.0], publicados.cumsum()[:-1]])
    recaudando = publicados_antes - terminados

    sin_rez, sin_coh = n_rez[pub] == 0, n_coh[pub] == 0
    out = pd.DataFrame({
        "riesgo_rezagado_21a28d": np.where(sin_rez, tasa_global.to_numpy(), rez[pub]),
        "financiado_cohorte_2a3d": coh[pub],
        "recaudando": recaudando[pub],
    }, index=base.index)
    return out, pd.DataFrame({"rezagado_sin_datos": sin_rez, "cohorte_sin_datos": sin_coh}, index=base.index)


def construir_variables(base, ref):
    """Todas las variables para todos los préstamos de base. Devuelve (variables, reemplazos):
    variables tiene id, fundraisingDate, particion, en_calentamiento, en_riesgo, las columnas de COLUMNAS_COMPLETO
    y CANDIDATAS, y los tags y themes de ref; reemplazos marca qué préstamos usan cada valor de reemplazo."""
    hist, tasa_global, global_sin = historial_socio_pais(base, ref)
    dia = base["fundraisingDate"].dt.tz_convert("UTC").dt.day
    estado, estado_sin = estado_plataforma(base, tasa_global)
    monto_rel, monto_sin = monto_relativo_socio(base)
    v = pd.DataFrame({
        "id": base["id"],
        "fundraisingDate": base["fundraisingDate"],
        "particion": base["particion"],
        "en_calentamiento": en_calentamiento(base["fundraisingDate"]),
        "en_riesgo": base["en_riesgo"],
        "log_monto": np.log10(base["loanAmount"]),
        **hist[["socio_pct_riesgo_90d_suav", "socio_n_90d", "socio_riesgo_relativo"]],
        "monto_relativo_socio": monto_rel,
        "dias_desembolso_previo": base["dias_desembolso_previo"].fillna(0.0),
        **estado,
        "borrowerCount": base["borrowerCount"].astype(float),
        "lenderRepaymentTerm": base["lenderRepaymentTerm"].astype(float),
        "n_themes": base["n_themes"].astype(float),
        "desembolsado_antes": base["desembolsado_antes"].astype(bool),
        "socio_cobra_intereses": base["socio_cobra_intereses"].astype("boolean").fillna(False).astype(bool),
        "falta_geo": base["lat"].isna() | base["lon"].isna(),
        "es_grupal": base["borrowerCount"].astype(float) > 1,
        "flexibleFundraisingEnabled": base["flexibleFundraisingEnabled"].astype(bool),
        **{c: base[c].astype(str) for c in ["gender", "repaymentInterval", "idioma", "perdida_cambio", "sector", "tipo"]},
        "log_monto_por_prestatario": np.log10(base["loanAmount"] / base["borrowerCount"].astype(float)),
        **hist[["pais_pct_riesgo_90d_suav", "pais_n_90d"]],
        "lat": base["lat"],
        "lon": base["lon"],
        **{c: base[c].astype(str) for c in ["moneda", "pais", "region", "activity"]},
        "dia_del_mes": dia.astype(float),
        "semana_del_mes": ((dia - 1) // 7 + 1).astype(float),
        **{c: base[c].astype(bool) for c in ref["etiquetas"]},
    }, index=base.index)
    reemplazos = pd.DataFrame({
        "socio_sin_historia": hist["socio_n_90d"] == 0,
        "pais_sin_historia": hist["pais_n_90d"] == 0,
        "global_sin_historia": global_sin,
        "monto_relativo_sin_historia": monto_sin,
        "desembolso_posterior_o_sin_fecha": ~base["desembolsado_antes"].astype(bool),
        **estado_sin,
    }, index=base.index)
    return v, reemplazos
