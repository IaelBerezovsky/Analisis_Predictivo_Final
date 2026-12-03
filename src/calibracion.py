"""Recalibración de las probabilidades del modelo.

Métodos con parámetros fijos: Platt (logística sobre el logit) e isotónica.

Métodos dinámicos: cada semana (lunes a domingo, UTC) se suma un desplazamiento al logit, calculado con la última
semana de resultado conocido. El resultado de una semana se conoce cuando su último préstamo cumple 21 días, así
que para la semana t la última conocida es la t − 4 (ATRASO_SEMANAS).
- desplazar_nivel: la probabilidad media de la semana t iguala el % en riesgo real de la semana t − 4.
- desplazar_error: el desplazamiento que habría corregido el nivel del modelo en la semana t − 4 se aplica a la t.
  Mantiene las diferencias de composición entre semanas (qué préstamos se publican en cada una).
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ATRASO_SEMANAS = 4
EPS = 1e-4            # las probabilidades recalibradas quedan en [EPS, 1 - EPS]
MIN_PCT = 0.002       # piso del % real semanal usado como objetivo (una semana sin ningún caso daría −infinito)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sigmoide(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def semana_de(fechas):
    """Lunes (UTC) de la semana de cada fecha."""
    f = pd.to_datetime(pd.Series(fechas)).dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    return f - pd.to_timedelta(f.dt.dayofweek, unit="D")


class Platt:
    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=np.inf, max_iter=1000).fit(logit(p).reshape(-1, 1), np.asarray(y, int))
        return self

    def predict(self, p):
        return np.clip(self.lr_.predict_proba(logit(p).reshape(-1, 1))[:, 1], EPS, 1 - EPS)

    def parametros(self):
        return {"pendiente": float(self.lr_.coef_[0, 0]), "constante": float(self.lr_.intercept_[0])}


class Isotonica:
    def fit(self, p, y):
        self.iso_ = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(np.asarray(p, float), np.asarray(y, float))
        return self

    def predict(self, p):
        return self.iso_.predict(np.asarray(p, float))

    def parametros(self):
        return {"umbrales_x": self.iso_.X_thresholds_.tolist(), "umbrales_y": self.iso_.y_thresholds_.tolist()}


def _desplazamiento(z, objetivo):
    """delta tal que la media de sigmoide(z + delta) es objetivo."""
    objetivo = float(np.clip(objetivo, MIN_PCT, 1 - MIN_PCT))
    return brentq(lambda d: sigmoide(z + d).mean() - objetivo, -25, 25)


def _por_semana(p, semana, delta_de):
    z, semana = logit(p), pd.Series(np.asarray(semana)).reset_index(drop=True)
    out = np.empty(len(z))
    deltas = {}
    for s, filas in semana.groupby(semana).indices.items():
        deltas[s] = delta_de(pd.Timestamp(s), z[filas])
        out[filas] = sigmoide(z[filas] + deltas[s])
    return np.clip(out, EPS, 1 - EPS), pd.Series(deltas).sort_index()


def desplazar_nivel(p, semana, pct_real):
    """pct_real: Serie (índice = lunes de la semana, valor = fracción en riesgo real). Solo se lee la semana t − 4.
    Devuelve (probabilidades, desplazamiento por semana)."""
    def delta(s, z):
        return _desplazamiento(z, pct_real.loc[s - pd.Timedelta(weeks=ATRASO_SEMANAS)])
    return _por_semana(p, semana, delta)


def desplazar_error(p, semana, pct_real, p_ref, semana_ref):
    """p_ref, semana_ref: predicciones sin recalibrar que cubren también las 4 semanas previas a la primera de
    `semana`. El desplazamiento de la semana t es el que iguala, en la t − 4, la media predicha al % real.
    Si no hay predicciones de la semana t − 4, no se desplaza."""
    z_ref = logit(p_ref)
    por_sem = pd.Series(np.asarray(semana_ref)).reset_index(drop=True)
    indices = {pd.Timestamp(k): v for k, v in por_sem.groupby(por_sem).indices.items()}

    def delta(s, z):
        previa = s - pd.Timedelta(weeks=ATRASO_SEMANAS)
        return _desplazamiento(z_ref[indices[previa]], pct_real.loc[previa]) if previa in indices else 0.0
    return _por_semana(p, semana, delta)
