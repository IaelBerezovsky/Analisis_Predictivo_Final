# Préstamos "en riesgo" en Kiva

Trabajo final de Análisis Predictivo.

[Kiva](https://www.kiva.org) es una plataforma de micropréstamos: cada préstamo se publica y queda abierto unos 35 días para que los prestamistas lo financien. El objetivo es predecir, **al momento de publicar un préstamo**, si va a quedar "en riesgo":

- `en_riesgo = 1`: no se financió dentro de los 21 días desde la publicación, o expiró sin financiarse.
- `en_riesgo = 0`: se financió completo en 21 días o menos.

Solo se usan variables conocidas al publicar (monto, plazo, sector, país, socio, texto de la descripción, etc.). Los datos son préstamos publicados entre 2023 y 2026, obtenidos de la API GraphQL pública de Kiva. La evaluación es temporal: se entrena con ene-2023 a jun-2025 y se evalúa con jul-2025 a oct-2026.

## Estructura

```
src/
  descarga_kiva.py    descarga de la muestra desde la API
  procesamiento.py    limpieza, target y partición
  features.py         construcción de variables
  modelado.py         funciones comunes de entrenamiento y evaluación
notebooks/            EDA y modelos (ejecutados, con salidas)
data/raw/             datos descargados (no se suben)
data/processed/       datos procesados (no se suben)
models/               modelos entrenados (los .pkl no se suben)
presentacion/         material de la presentación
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

Los datos no están en el repositorio. Para regenerarlos:

```bash
python src/descarga_kiva.py --todos    # todos los préstamos desde 2023 (~775.000 IDs, ~6,5 h, ~205 MB)
python src/descarga_kiva.py --socios   # datos de los socios (organizaciones de campo)
python src/procesamiento.py            # dataset en data/processed (~6 min)
```

- La descarga es reanudable: si se corta, al volver a correrla sigue desde el último bloque guardado.
- Sin `--todos` baja una muestra fija de 25.000 IDs aleatorios por año (semilla 42, ~1 h).
- `--desde` / `--hasta`: rango de IDs con `--todos` (por defecto, desde el primer préstamo de 2023 hasta el más reciente).
- Los préstamos que hoy están publicados pueden cambiar de estado, por lo que una descarga posterior puede dar valores distintos para los más recientes.

Opciones útiles:

- `--limite 500`: prueba rápida con los primeros 500 IDs de cada año.
- `--pausa`: segundos entre peticiones (0,5 por defecto).
- `--salida`: otra carpeta de destino.

Ver `python src/descarga_kiva.py --help` para el resto.

## Orden de ejecución

1. `src/descarga_kiva.py` (`--todos` y `--socios`).
2. `src/procesamiento.py`.
3. Notebooks de `notebooks/` en orden numérico (se irán agregando).
