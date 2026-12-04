"""Entrena y guarda el modelo final. Uso: python train.py

Entrada: data/processed/features.parquet, data/processed/referencia_features.json y models/parametros_lgbm_08.json.
Salida: models/modelo_final.pkl (LightGBM) y models/modelo_final.json (lo que predict.py necesita para usarlo).
"""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
from features import columnas as columnas_del_conjunto
from preparacion import preparar

CORTE = pd.Timestamp("2025-05-27", tz="UTC")  # entrena con lo publicado antes: 35 días de margen antes del test
ARBOLES = 1922  # mediana de los árboles elegidos en los 6 folds de la CV
# Recalibración de Platt ajustada con las predicciones out-of-fold de la CV (notebooks/13_modelo_final.ipynb, sección 1)
PLATT = {"pendiente": 0.9406106649168539, "constante": -0.4546456030869533}

referencia = json.loads((RAIZ / "data/processed/referencia_features.json").read_text(encoding="utf-8"))
parametros = json.loads((RAIZ / "models/parametros_lgbm_08.json").read_text(encoding="utf-8"))
parametros = {**parametros["fijos"], **parametros["optimizados"], "n_estimators": ARBOLES,
              "n_jobs": 8, "force_row_wise": True}  # fijos: el redondeo de LightGBM depende de los hilos y del método

tipos = columnas_del_conjunto("reducido", referencia)
columnas = {c: t for tipo in ("numerica", "categorica", "booleana") for c, t in tipos.items() if t == tipo}

datos = pd.read_parquet(RAIZ / "data/processed/features.parquet", engine="fastparquet",
                        columns=["fundraisingDate", "en_calentamiento", "en_riesgo", *columnas])
# El muestreo de LightGBM depende del orden de las filas: se ordena el archivo completo y después se filtra
datos = datos.sort_values("fundraisingDate")
datos = datos[(datos["fundraisingDate"] < CORTE) & ~datos["en_calentamiento"].astype(bool)]

categorias = {c: sorted(datos[c].astype(str).unique()) for c, t in columnas.items() if t == "categorica"}
modelo = LGBMClassifier(**parametros).fit(preparar(datos, columnas, categorias), datos["en_riesgo"].astype(int))

(RAIZ / "models/modelo_final.pkl").write_bytes(pickle.dumps(modelo))
(RAIZ / "models/modelo_final.json").write_text(json.dumps({
    "columnas": columnas,
    "categorias": categorias,
    "parametros": parametros,
    "arboles": ARBOLES,
    "entrenamiento": {"desde": str(datos["fundraisingDate"].min()), "hasta": str(datos["fundraisingDate"].max()), "prestamos": len(datos)},
    "platt": PLATT,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Modelo guardado: {len(columnas)} variables, {ARBOLES} árboles, {len(datos)} préstamos")
