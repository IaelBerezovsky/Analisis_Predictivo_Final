"""Aplica el modelo final a los datos de test. Uso: python predict.py [archivo.parquet]

Entrada: models/modelo_final.pkl y .json (los guarda train.py) y data/processed/features.parquet, u otro archivo con las
mismas columnas. Se usan las filas con particion = "test" (todas, si el archivo no tiene esa columna).
Salida: predicciones/predicciones_test.csv (id, fundraisingDate, proba y proba_platt).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
from preparacion import preparar

modelo = pickle.loads((RAIZ / "models/modelo_final.pkl").read_bytes())
info = json.loads((RAIZ / "models/modelo_final.json").read_text(encoding="utf-8"))

datos = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else RAIZ / "data/processed/features.parquet", engine="fastparquet")
if "particion" in datos:
    datos = datos[datos["particion"] == "test"]

proba = modelo.predict_proba(preparar(datos, info["columnas"], info["categorias"]))[:, 1]
logit = np.log(proba / (1 - proba))
proba_platt = 1 / (1 + np.exp(-(info["platt"]["pendiente"] * logit + info["platt"]["constante"])))

salida = datos[["id", "fundraisingDate"]].assign(proba=proba, proba_platt=proba_platt)
salida.to_csv(RAIZ / "predicciones/predicciones_test.csv", index=False)
print(f"{len(salida)} predicciones guardadas en predicciones/predicciones_test.csv")

if "en_riesgo" in datos:
    y = datos["en_riesgo"].to_numpy(int)
    print(f"AUC: {roc_auc_score(y, proba):.4f}")
    orden = np.argsort(-proba, kind="stable")
    for k in (0.10, 0.20):
        top = y[orden[:int(np.ceil(k * len(y)))]]
        print(f"Top {k:.0%}: recall {top.sum() / y.sum():.1%}, precisión {top.mean():.1%}")
