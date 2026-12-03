"""Series semanales y pronóstico del % en riesgo: el ARIMAX con calendario del notebook 09.

Atraso de información: en T (un lunes a las 0:00 UTC) la última semana con resultado conocido es la que empezó en
T − 4 semanas. El pronóstico de la semana que empieza en T es a 4 pasos.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from calibracion import ATRASO_SEMANAS, semana_de

PRIMERA_SEMANA = pd.Timestamp("2023-03-06")  # primera semana completa después del calentamiento


def serie_semanal(fechas, en_riesgo):
    """publicados, en_riesgo y pct (en %) por semana (lunes a domingo, UTC)."""
    s = pd.DataFrame({"semana": semana_de(fechas).to_numpy(), "y": np.asarray(en_riesgo, float)})
    sem = s.groupby("semana")["y"].agg(publicados="size", en_riesgo="sum")
    sem = sem.loc[PRIMERA_SEMANA:].asfreq("W-MON")
    if sem["publicados"].isna().any():
        raise ValueError("Hay semanas sin préstamos")
    sem["pct"] = 100 * sem["en_riesgo"] / sem["publicados"]
    return sem


def calendario(lunes):
    """Promedio semanal del coseno y el seno de la posición del día en el mes."""
    dias = pd.date_range(lunes.min(), lunes.max() + pd.Timedelta(days=6))
    ang = 2 * np.pi * (dias.day - 1) / dias.days_in_month
    c = pd.DataFrame({"cal_cos": np.cos(ang), "cal_sin": np.sin(ang)}, index=dias)
    return c.groupby(c.index - pd.to_timedelta(c.index.dayofweek, unit="D")).mean().loc[lunes]


def _ajustar(y, x, orden):
    return SARIMAX(y, exog=x, order=orden, trend="c" if orden[1] == 0 else "n").fit(disp=False)


def _elegir_orden(y, x):
    d = 0 if adfuller(y, autolag="AIC")[1] < 0.05 else 1
    mejor = (np.inf, None)
    for p in range(3):
        for q in range(3):
            try:
                aic = _ajustar(y, x, (p, d, q)).aic
            except Exception:
                continue
            if aic < mejor[0]:
                mejor = (aic, (p, d, q))
    return mejor[1]


def pronostico_arimax(sem, origenes):
    """% en riesgo pronosticado para la semana que empieza en cada origen T, con lo conocido en T (hasta T − 4 semanas).
    El orden se elige por AIC en el primer origen de cada trimestre. sem: salida de serie_semanal."""
    out, orden = {}, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, T in enumerate(origenes):
            y = sem.loc[: T - pd.Timedelta(weeks=ATRASO_SEMANAS), "pct"]
            semanas = pd.date_range(y.index[0], T, freq="W-MON")
            x = calendario(semanas)
            if i == 0 or T.quarter != (T - pd.Timedelta(weeks=1)).quarter:
                orden = _elegir_orden(y, x.iloc[: len(y)])
            r = _ajustar(y, x.iloc[: len(y)], orden)
            out[T] = float(np.clip(np.asarray(r.forecast(ATRASO_SEMANAS, exog=x.iloc[len(y):]))[-1], 0, 100))
    return pd.Series(out, name="pct_pronosticado")
