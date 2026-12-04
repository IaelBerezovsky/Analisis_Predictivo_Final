"""Formato de entrada del modelo final (lo comparten train.py y predict.py)."""
import pandas as pd


def preparar(datos, columnas, categorias):
    """Columnas del modelo en su orden: categóricas con los niveles de train (las no vistas quedan vacías) y booleanas como 0/1."""
    X = datos[list(columnas)].copy()
    for c, tipo in columnas.items():
        if tipo == "categorica":
            X[c] = pd.Categorical(X[c].astype(str), categories=categorias[c])
        elif tipo == "booleana":
            X[c] = X[c].astype(float)
    return X
