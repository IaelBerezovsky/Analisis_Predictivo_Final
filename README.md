# Préstamos "en riesgo" en Kiva

Presentación: [presentacion/presentacion_final.pdf](presentacion/presentacion_final.pdf)

## Reproducir el modelo final

Con el [entorno](#entorno) instalado y `kiva_datos_modelo.zip` descomprimido en la carpeta del proyecto (ver [Datos](#datos)):

```bash
python train.py     # entrena y guarda el modelo en models/ (~1,5 min)
python predict.py   # predice el test y guarda predicciones/predicciones_test.csv (~30 s)
```

`train.py` replica exactamente el modelo final. Los resultados son idénticos con las versiones de `requirements.txt`; en otro sistema operativo pueden aparecer diferencias mínimas por el cálculo en paralelo.

`predict.py` también acepta otro archivo con las mismas columnas: `python predict.py archivo.parquet`.

## El proyecto

Trabajo final de Análisis Predictivo.

[Kiva](https://www.kiva.org) es una plataforma de micropréstamos: cada préstamo se publica y queda abierto unos 35 días para que los prestamistas lo financien. El objetivo es predecir, **al momento de publicar un préstamo**, si va a quedar "en riesgo":

- `en_riesgo = 1`: no se financió dentro de los 21 días desde la publicación, o expiró sin financiarse.
- `en_riesgo = 0`: se financió completo en 21 días o menos.

Solo se usan variables conocidas al publicar (monto, plazo, sector, país, historial del socio, estado de la plataforma, etc.). Los datos son préstamos publicados entre 2023 y 2026, obtenidos de la API GraphQL pública de Kiva. La evaluación es temporal: se entrena con ene-2023 a jun-2025 y se evalúa con jul-2025 a oct-2026.

## Estructura

```
train.py              entrena y guarda el modelo final
predict.py            aplica el modelo final a los datos de test
src/
  descarga_kiva.py    descarga desde la API GraphQL de Kiva
  procesamiento.py    limpieza, target y partición
  features.py         construcción de variables
  modelado.py         folds temporales, evaluación, métricas y comparación de modelos
  socios.py           perfil de los socios y grupos (K-means)
  texto.py            submodelo de texto (TF-IDF + logística)
  preparacion.py      formato de entrada del modelo final (train.py y predict.py)
  calibracion.py      recalibración de probabilidades
  series.py           series semanales y pronóstico ARIMAX
notebooks/            EDA y modelos (ejecutados, con salidas)
data/raw/             datos descargados (no se suben)
data/processed/       datos procesados y cachés de los notebooks (no se suben)
models/               parámetros elegidos (.json); los .pkl y las bases de Optuna no se suben
predicciones/         predicciones out-of-fold de cada experimento (no se suben)
presentacion/         presentación final (PDF), figuras y el script que las genera
registro_modelos.csv  resultados de cada experimento
```

## Entorno

Requiere Python 3.13.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Datos

Los datos no están en el repositorio. Los dos primeros archivos se descargan del Release público, https://github.com/IaelBerezovsky/Analisis_Predictivo_Final/releases/tag/v1.0. El tercero se comparte por Google Drive solo para la corrección, https://drive.google.com/file/d/1xnMYU2O6q0Jcv8igei6GAR5Lv3Tb3CMM/view?usp=drive_link.

| Archivo | Para qué sirve | Contenido |
|---|---|---|
| `kiva_datos_modelo.zip` (33 MB) | correr `train.py` y `predict.py` | `features.parquet` y `referencia_features.json` |
| `kiva_datos_sin_textos.zip` (42 MB) | correr los notebooks, salvo los que usan textos | `prestamos.parquet` y `resumen.json` |
| `kiva_datos_completos.zip` (456 MB, Drive) | correr los notebooks que usan textos y `src/procesamiento.py` | lo anterior, `textos.parquet` y los datos crudos |

**Por qué los textos no son públicos:** las descripciones de los préstamos suelen incluir el nombre de la persona que lo pidió. El proyecto no usa el nombre como variable por equidad y, con el mismo criterio, no vuelve a publicarlo.

Qué necesita cada notebook:

| Notebooks | Archivos |
|---|---|
| `04`, `06`, `07`, `08`, `09`, `10`, `13` | `kiva_datos_modelo.zip` |
| `01`, `03` | `kiva_datos_sin_textos.zip` |
| `05`, `09b`, `11` | los dos públicos |
| `02` | `kiva_datos_sin_textos.zip` hasta la sección g; completo, `kiva_datos_completos.zip` |
| `12` | `kiva_datos_modelo.zip` y `kiva_datos_completos.zip` |

Desde el `06`, los notebooks también usan resultados de los anteriores (ver [Orden de ejecución](#orden-de-ejecución)). El `00` no se vuelve a ejecutar.

Todos se descomprimen en la carpeta del proyecto (la que contiene `train.py`): los archivos quedan en `data/processed/` y `data/raw/`.

SHA-256, para verificar la descarga:

```
22fab9ac47c966b977d0ecc7b7e420b4bb4f41c93f53c9508e24592b8870023a  kiva_datos_modelo.zip
1c7f91aa12e1d53b14ad07d0bb8ea36f283daf68de29405dd5570029a528ecdf  kiva_datos_sin_textos.zip
8ab0986fa96e88ad8183f48383a33f4beb250dc6366f65bfe822369d80fcf0dc  kiva_datos_completos.zip
```

Es una copia de datos públicos de Kiva, descargada el 23 y 24 de noviembre de 2026, para uso académico.

### Alternativa: descargar desde la API

Tarda unas 6,5 horas y puede dar valores distintos, porque los datos de Kiva cambian con el tiempo.

```bash
python src/descarga_kiva.py --todos    # todos los préstamos desde 2023 (~775.000 IDs, ~6,5 h, ~205 MB)
python src/descarga_kiva.py --socios   # datos de los socios (organizaciones de campo)
python src/procesamiento.py            # dataset en data/processed (~6 min)
```

- La descarga es reanudable: si se corta, al volver a correrla sigue desde el último bloque guardado.
- Sin `--todos` baja una muestra fija de 25.000 IDs aleatorios por año (semilla 42, ~1 h).
- `--desde` / `--hasta`: rango de IDs con `--todos` (por defecto, desde el primer préstamo de 2023 hasta el más reciente).

Opciones útiles:

- `--limite 500`: prueba rápida con los primeros 500 IDs de cada año.
- `--pausa`: segundos entre peticiones (0,5 por defecto).
- `--salida`: otra carpeta de destino.

Ver `python src/descarga_kiva.py --help` para el resto.

## Orden de ejecución

Con los archivos de [Datos](#datos) descomprimidos, se empieza en el paso 3.

1. `src/descarga_kiva.py --todos` y `src/descarga_kiva.py --socios`.
2. `src/procesamiento.py`: genera `data/processed/prestamos.parquet` y `textos.parquet`.
3. Los notebooks, en este orden. Cada uno usa lo que dejaron los anteriores: `03` construye `features.parquet`, y los notebooks de modelos comparan contra las predicciones guardadas en `predicciones/` por los anteriores.

| Notebook | Contenido | Tiempo aprox. sin caché |
|---|---|---|
| `00_diagnostico_2025` | diagnóstico del régimen de feb-jun 2025, `disbursalDate` y `minNoteSize` | se ejecutó con una versión anterior del dataset; no se re-ejecuta |
| `01_datos` | descripción del dataset | < 1 min |
| `02_eda` | análisis exploratorio (solo train) | 10 min |
| `03_preparacion` | variables (`features.parquet`) y test de no-leakage | 10 min |
| `04_evaluacion` | esquema de validación temporal (6 folds) | < 1 min |
| `05_baseline` | modelos de referencia | < 1 min |
| `06_modelos_etapa1` | logística, LDA, QDA, árbol, kNN, Naive Bayes, ARD | 1 h |
| `07_modelos_etapa2` | Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost | 75 min |
| `08_optimizacion` | Optuna sobre LightGBM (40 pruebas) | 2,3 h |
| `09_arima` | pronóstico semanal de la cantidad en riesgo | 2 min |
| `09b_dia_del_mes` | variable candidata: día del mes | 22 min |
| `10_ensamble` | promedios de predicciones | segundos |
| `11_socios_kmeans` | PCA y K-means sobre los socios | 25 min |
| `12_texto` | submodelo de texto | 10 min |
| `13_modelo_final` | recalibración, importancia por grupos, modelo final y evaluación en test | 70 min |

Para ejecutar un notebook y guardar sus salidas sin abrir Jupyter (desde la carpeta del proyecto, con el entorno activado):

```bash
python -c "import nbformat, sys; from nbclient import NotebookClient; p = sys.argv[1]; nb = nbformat.read(p, 4); NotebookClient(nb, timeout=10800, kernel_name='python3', resources={'metadata': {'path': 'notebooks'}}).execute(); nbformat.write(nb, p)" notebooks/03_preparacion.ipynb
```

Los notebooks largos guardan cachés en `data/processed/cache_etapa*/` y `data/processed/cache_final/`: si se vuelven a ejecutar, reutilizan los resultados ya calculados. Para recalcular desde cero, borrar esas carpetas, `predicciones/` y `models/optuna_lgbm.db`.

Notas:
- `requests` usa `truststore` (certificados del sistema operativo), para funcionar detrás de antivirus o proxies que interceptan TLS.
- Se usa `fastparquet` como motor de parquet; no instalar `pyarrow`.
- `CLAUDE.md` resume el estado del proyecto, las decisiones y los resultados de cada etapa.
