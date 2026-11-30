# Trabajo final - Análisis Predictivo: préstamos "en riesgo" en Kiva

> Memoria del proyecto. Leer al empezar cada sesión. Al terminar una tarea que cambie el estado del proyecto (datos nuevos, una transformación, un modelo, una decisión), actualizar "Estado actual" y "Próximos pasos" y agregar las decisiones nuevas. Mantenerlo corto: es un resumen, no una copia de los notebooks.

## Tema y target
- Predecir, al momento de publicar un préstamo en Kiva, si va a estar "en riesgo".
- en_riesgo = 1 si se financió en más de 21 días desde fundraisingDate, si expiró, o si al descargarlo seguía en fundraising con más de 21 días publicado (fecha de descarga = mtime del bloque); 0 si se financió en 21 días o menos. Refunded con raisedDate: target normal.
- Excluidos: fundraising con ≤ 21 días (resultado desconocido; todos publicados después del 2/11/2026, quedaban fuera de rango igual) y refunded sin raisedDate.
- Dataset final: 739.380 préstamos, en_riesgo 26,7% (train 482.907, 26,65%; test 256.473, 26,90%). Expirados 0,2%: la clase positiva es casi toda "tardó más de 21 días".
- Feb-jun 2025 (final de train) es un período de financiamiento mucho más rápido: en_riesgo 16% en feb, 1,2% en mar, 2,4% en abr, 16% en may, 13% en jun (p90 de días ~16 vs ~33). El resto de los meses va de ~20% a ~36%. Decisión (diagnóstico en notebooks/00_diagnostico_2025.ipynb): es un régimen real de financiamiento rápido, de toda la plataforma (todos los socios grandes, misma mezcla, menos prestamistas por préstamo), causa no identificada. Se deja en train; la CV temporal usa varios folds (no solo el final de train) y se agregan variables del estado de la plataforma al momento de publicar.

## Datos
- Fuente: API GraphQL pública https://gateway.production.kiva.org/graphql (api.kivaws.org da 403; los snapshots CSV no están disponibles).
- src/descarga_kiva.py --todos (la usada): todos los IDs contiguos de --desde (2.502.542) a --hasta (por defecto el mayor ID entre los 100 más nuevos) → data/raw/todos_{inicio}.jsonl.gz (1.000 IDs por archivo), reanudable. Un último bloque parcial se llama todos_{inicio}_hasta_{fin}.jsonl.gz: al procesar, deduplicar por id. Sin --todos: muestra aleatoria de 25.000 IDs por año (semilla 42) → prestamos_{año}_{bloque}_{n}.jsonl.gz. --socios → data/raw/socios.jsonl.gz (socios presentes en todos los bloques). Log en data/raw/descarga.log.
- Descarga hecha (23-24/11/2026, 6,4 h, 205 MB): IDs 2.502.542 a 3.277.997 → 751.576 préstamos (funded 742.466, fundraising 6.697, expired 1.654, refunded 759), 221 socios. fundraisingDate: 174 de 2022, 193.345 de 2023, 196.017 de 2024, 193.886 de 2025, 168.154 de 2026. Nulos por rango de ID: 2023 4,4%, 2024 2,6%, 2025 2,5%, 2026 2,8%.
- Rangos de ID por año (búsqueda binaria sobre fundraisingDate): 2023 desde 2.502.542, 2024 desde 2.705.173, 2025 desde 2.907.633, 2026 desde 3.105.536 hasta ~3.278.000.
- Se pide con lend.loans(filters: {status: all, loanIds: [...]}, limit: 100): 100 préstamos por petición con todos los campos, incluidos los expirados. Comparado contra la consulta por ID con alias en 3 rangos: los mismos préstamos. Con alias, estos campos cuestan ~58 de complejidad por préstamo (límite 230) → solo 3 por petición.
- Límites de la API: complejidad ≤ 230 por consulta (no aplica igual a la búsqueda), consultas muy grandes → 403 del firewall, offset de búsqueda ≤ 20.000. ~3 s por petición de 100 con 0,5 s de pausa.
- ~3% de los IDs no son públicos (la API no los devuelve): nulos, no se pueden recuperar.
- Los datos no se suben al repo: se regeneran con el script.

## Clasificación de campos (LoanPartner / LoanBasic)
- Conocidos al publicar (candidatos a variables): loanAmount, borrowerCount, gender, sector, activity, geocode (country isoCode/region, city, state, latitude, longitude), description, use, whySpecial, originalLanguage, repaymentInterval, lenderRepaymentTerm, terms (currency, flexibleFundraisingEnabled, lossLiabilityCurrencyExchange, lossLiabilityNonpayment), distributionModel / __typename (socio o directo), partnerId, anonymizationLevel, plannedExpirationDate − fundraisingDate (ventana: 35 días en el 98%), fundraisingDate (día, hora, mes), disbursalDate solo como dias_desembolso_previo y desembolsado_antes (ver Dudosos), previousLoanId, video, image, LoanDirect: trusteeId, yearsInBusiness, ageAtTimeOfLoan.
- Posteriores a la publicación (leakage, nunca en X): status, statusLabel, raisedDate, expiredDate, refundedDate, defaultedDate, endedDate, lenders, lendingActions, loanFundraisingInfo (fundedAmount, reservedAmount, isExpiringSoon), teams, comments, updates, managedAccountLending, paidAmount, arrearsAmount, delinquent, hasCurrencyExchangeLossLenders, endorser, journalCount, repayments.
- Verificados en notebooks/00 (reconsulta a las 3 h):
  - disbursalDate: posterior a fundraisingDate en 2,2% de train y 1,3% de test; en esos casos el 84% es posterior a raisedDate (leakage). procesamiento.py deja dias_desembolso_previo (fundraisingDate − disbursalDate, en días, solo si disbursalDate ≤ fundraisingDate; NaN en el resto) y desembolsado_antes; la cruda se saca.
  - minNoteSize: 5 en el 100% (no cambia con la antigüedad ni en 3 h). Constante: se saca.
- Dudosos (verificar antes de usar):
  - Matching (isMatchable, matcherName, matchRatio, matchingText, simultaneousMatching): es el estado actual; se borra al financiarse (2 de 1.936 con matcher). No sirve como histórico.
  - inPfp, pfpMinLenders, dafEligible: estado actual.
  - researchScore: del socio; verificar.
- Tags y themes (verificado nov-2026 con los 6.872 préstamos en fundraising, reconsultados a los 10 min y a las 4 h):
  - "user_favorite" y "volunteer_pick" → leakage, nunca en X. user_favorite se agrega mientras recauda (+10 en 4 h; 12% en <1 día, 22% en 1-7 días, 46% en 7-35 días). volunteer_pick solo aparece en los financiados.
  - Tags "#..." → válidos (se cargan al publicar). Ninguno cambió en 4 h en ningún grupo de antigüedad. Las diferencias de frecuencia por antigüedad (p. ej. #Parent: 15% en <1 día, 39% en 7-35 días) vienen de qué socios publican y de que los lentos quedan más tiempo recaudando: es la relación con la target, no leakage.
  - themes → válidos: 0 cambios en 4 h. Las diferencias por antigüedad también vienen de la mezcla de socios. Son del socio: al codificarlos, el historial sale de train.
  - Límite de la verificación: ventana de 4 h. Si un tag se agregara después de días, no se vería; pero los préstamos con 7-35 días tampoco cambiaron.
  - Otros tags sin "#" (volunteer_like, LGBTQ, US Refugee, Viral, tags de equipos como christians o team_canada): se descartan (volunteer_like como volunteer_pick; los demás no verificados).
- Nombre del prestatario (name): decisión, no se descarga ni se usa. No aporta información que no dé borrowerCount y como feature traería problemas de equidad (el nombre aproxima género, etnia y religión). Se llegó a probar un modo --nombres en la descarga y se sacó.
- Otros dudosos:
  - Datos del socio (riskRating, defaultRate, arrearsRate, loansPosted, averageTimeToFundDays, totalAmountRaised...): son valores de hoy, no de la fecha de publicación. averageTimeToFundDays incluye el resultado de los préstamos de la muestra. Preferir variables del socio calculadas con train (historial previo a cada préstamo).
  - geocode.country.ppp: valor actual del país.
  - Casi vacíos: video, graceMonths, repaymentCount, previousLoanId, campos de LoanDirect (99,7% de los préstamos son de socio).

## Estructura
- src/descarga_kiva.py: descarga (ver Datos).
- src/procesamiento.py: cargar_crudo → aplanar → construir_target → asignar_particion → data/processed/prestamos.parquet (123 columnas, sin texto), textos.parquet (id, description, use, whySpecial) y resumen.json (conteos). ~6 min, carga por bloque (la máquina tiene ~2,5 GB de RAM libre).
  - prestamos.parquet incluye columnas solo para la target, nunca en X: status, raisedDate, expiredDate, fecha_descarga, dias_hasta_financiarse, caso_target.
  - Socio: solo socio_nombre, socio_inicio, socio_sector, socio_cobra_intereses (los indicadores son de hoy y no entran).
  - tag_* (50) y theme_* (28) booleanas con el vocabulario de todo el crudo (no es un ajuste a los datos); filtrar las raras con train en features.py.
- src/features.py: cargar_base → ajustar_referencia (con train sin calentamiento: solo la lista de tags/themes con ≥ 500 préstamos → data/processed/referencia_features.json) → construir_variables (todos los préstamos, ~15 s) → data/processed/features.parquet (id, fundraisingDate, particion, en_calentamiento, en_riesgo + 87 variables). COLUMNAS_REDUCIDO / COLUMNAS_COMPLETO con el tipo de cada una; columnas(conjunto, ref) agrega los tags y themes; DESCRIPCIONES con el valor de reemplazo.
  - Historial (socio, país, global): préstamos publicados entre 111 y 21 días antes; suavizado en cascada con peso 20 (socio → tasa del país → tasa global en t; sin historia global, NaN: solo pasa en el calentamiento). Préstamos directos: un solo "socio" (-1).
  - Estado de la plataforma en grilla horaria (h ≤ t, solo horas anteriores); ventanas vacías: rezagado → tasa global en t, cohorte → último valor anterior (no pasa fuera del calentamiento). monto_relativo_socio: rolling de 365 días cerrado a la izquierda.
- src/modelado.py: folds_temporales (6 trimestres 2024-T1 a 2025-T2, ventana expansiva, margen 35 días), tabla_folds, metricas (AUC + recall_top_k; empates en orden aleatorio fijo), chequeo_calibracion (log loss + curva), preprocesador(conjunto, tipo_modelo) con tipo "otro" (raras < 30 y no vistas → "otras", one-hot, RobustScaler; solo REDUCIDO), "lightgbm" (dtype category) o "catboost" (texto + cat_features), sin_calentamiento, evaluar_modelo (descarta el calentamiento; conjunto = "reducido"/"completo" o lista de columnas numéricas con StandardScaler en el fold; devuelve métricas por fold, media, desvío, oof, id, fold y los pipelines), muestra_train (muestra estratificada por fold), columnas (subconjunto de un conjunto con nombre), parada_temprana (últimas 6 semanas del train del fold) y tiempos por fold (n, árboles, segundos); OrdinalPorTasa y tipo de preprocesador "arbol_ordinal" (RF, ET, XGBoost); calibracion_por_fold (% real, % predicho medio, log loss); test_delong (Sun y Xu), comparar_contra_referencia (dif. de AUC por fold, folds ganados, DeLong total y por fold, mejora_de_verdad); PuntajeColumna (una columna como puntaje, sin entrenar), ProbabilidadLineal (ARD sobre 0/1 como puntaje), SeleccionARD (columnas que ARD no lleva a 0, dentro del fold), guardar_predicciones (predicciones/{nombre}.parquet: id, fold, en_riesgo, puntaje; fuera de git), registrar_modelo (reemplaza las filas con el mismo nombre: re-ejecutar no duplica).
- notebooks/00_diagnostico_2025.ipynb: diagnóstico de feb-jun 2025, disbursalDate y minNoteSize (corrido con el dataset de dd7e7af, que tenía esas columnas crudas; no se re-ejecuta).
- notebooks/01_datos.ipynb: sección "Dataset" (fuente, exclusiones, tamaño, target por mes, calidad, limitaciones).
- notebooks/02_eda.ipynb: EDA solo con train (~3 min). Conclusiones al final; resumen en "Hallazgos del EDA".
- notebooks/03_preparacion.ipynb: construye features.parquet, test de no-leakage (200 préstamos, ~7 min), outliers, reemplazos, categorías raras, tabla de variables.
- notebooks/04_evaluacion.ipynb: métrica, tabla y línea de tiempo de los folds, chequeo del pipeline con un modelo trivial (~5 min).
- notebooks/05_baseline.ipynb: chequeo de recaudando en mar-2023, baselines B1-B3 y trivial, gráficos, coeficientes, traducción a negocio.
- notebooks/06_modelos_etapa1.ipynb: variable relativa del socio, modelos de la etapa 1 con REDUCIDO, comparación contra B2, selección ARD vs L1. Caché de resultados en data/processed/cache_etapa1/ (fuera de git; sin caché ~1 h, la L1 es lo más lento). Ejecutar con timeout de celda alto (ejecutar_nb con 10800 s). Al final: f) contribución por grupo de variables (logística L2) y g) calibración por fold de B2, B3 y L2.
- notebooks/07_modelos_etapa2.ipynb: árboles (RF, ET, XGBoost, LightGBM con REDUCIDO y COMPLETO; CatBoost solo REDUCIDO, CORRER_CATBOOST_COMPLETO = False), comparación contra la logística L2, calibración, importancia. Caché en data/processed/cache_etapa2/ (~75 min sin caché, 38 de CatBoost).
- notebooks/08_optimizacion.ipynb: Optuna sobre LightGBM REDUCIDO (models/optuna_lgbm.db, fuera de git; reanudable), bordes, fANOVA, comparación contra la etapa 2, simplificación. Toma un bloqueo models/optuna_lgbm.lock (no correr dos veces a la vez). Caché en data/processed/cache_etapa3/ (~2,3 h sin caché; con el estudio completo, segundos).
- notebooks/: EDA y modelos. data/raw, data/processed (fuera de git). models/ (los .pkl fuera de git). presentacion/.
- registro_modelos.csv: una fila por experimento de CV (nombre, conjunto, AUC por fold, media y desvío, recall top 10% y 20%, fecha, notas). Las métricas de test se agregan al final.

## Convenciones
- Partición temporal por fundraisingDate: train ene-2023 a jun-2025, test jul-2025 a oct-2026. Excluir préstamos todavía recaudando.
- Todo lo que se calcula con datos (encodings, medianas, frecuencias, historial del socio, vocabularios de texto) sale de train y se aplica igual a test. Validación dentro de train también temporal.
- Las explicaciones y textos de los notebooks van en español.
- Al crear o modificar un notebook, dejarlo ejecutado con las salidas guardadas: correrlo con nbclient (venv, kernel python3) y escribir el resultado en el mismo archivo.
- Entorno: .venv (Python 3.13, pandas 3). No instalar pyarrow (en el TP3 rompía regex con pandas 3); para parquet, fastparquet.
- requests usa truststore (certificados del sistema): en esta máquina Avast intercepta TLS con su propia CA.
- La computadora es una notebook: para corridas largas, cargador conectado y tapa abierta.

## Hallazgos del EDA (train)
- Prometen (AUC univariada): log_monto 0,83 (0,81 dentro de socio: no es solo proxy del socio); socio (TE 0,79) o su historial dinámico socio_pct_riesgo_90d_suav 0,78 (préstamos del socio publicados entre 111 y 21 días antes, suavizado con peso 20); país/moneda 0,76/0,75 (casi lo mismo que el socio: 33 de 76 países tienen un solo socio); lenderRepaymentTerm 0,68; activity 0,64; idioma, gender, repaymentInterval, perdida_cambio, flexibleFundraisingEnabled, socio_cobra_intereses, borrowerCount, n_themes.
- Estado de la plataforma (calculado en grilla horaria con préstamos publicados antes de t; verificado sin información futura): por préstamo separa poco (AUC 0,54-0,60), por semana acompaña al % en riesgo (corr. hasta 0,70); refleja el régimen de feb-jun 2025 pero no anticipa su comienzo. Recomendadas: riesgo_rezagado_21a28d y financiado_cohorte_2a3d (ρ −0,05 entre sí); recaudando como alternativa.
- Descartar: perdida_impago, tiene_prestamo_previo, tiene_video, anonymizationLevel (constantes), ageAtTimeOfLoan, yearsInBusiness (solo LoanDirect), día de la semana, hora y mes (sin señal o aprendería el régimen), socio_antiguedad_anios, largo de los textos. Las palabras de la descripción que más separan identifican socios.
- lat/lon faltan en el 4,7% (54% en riesgo): es efecto del socio (CAURIE, PADECOMSM); dentro de socio +2,6 pp. Usar indicador de faltante.
- Redundancias (Spearman ≥ 0,7): log_monto y log_monto_por_prestatario (0,86), historial completo y de 90 días (0,87), ventanas de velocidad entre sí.

## Decisiones de modelado (después del EDA)
- Descartadas: perdida_impago, tiene_prestamo_previo, tiene_video, anonymizationLevel, ageAtTimeOfLoan, yearsInBusiness, socio_antiguedad_anios, ventana_dias (Kiva extiende plazos: posible leakage), día/hora/mes de publicación. El texto queda fuera del modelo principal (experimento opcional al final).
- Dos conjuntos: REDUCIDO (logística, LDA, QDA, Naive Bayes, kNN, SVM), sin redundantes; COMPLETO (árboles) = REDUCIDO + log_monto_por_prestatario, historial del país, moneda, país, región, activity, lat, lon. La validación decide si COMPLETO mejora en los árboles.
- Métrica principal: AUC-ROC. Complementaria: recall en el top k% (k = 5, 10, 15, 20, 30, 40, 50%): de todos los en riesgo, qué % queda en el k% con mayor puntaje. Log loss y curva de calibración solo como chequeo del modelo final.
- CV temporal: un fold por trimestre, validación de 2024-T1 a 2025-T2 (6 folds), ventana expansiva, margen de 35 días entre el último préstamo de entrenamiento y el primero de validación.
- Faltantes: ningún valor inventado; cada vacío se completa con un valor que significa algo, igual para todos los modelos (lat/lon quedan NaN, solo en COMPLETO).
- Calentamiento: los préstamos publicados del 1/1 al 28/2/2023 (26.496, columna en_calentamiento) solo son historia para calcular variables; no se usan para entrenar, validar ni ajustar nada (folds_temporales y evaluar_modelo los excluyen). Con eso no queda ningún respaldo calculado con train: todo reemplazo usa información anterior a t.
- n_themes y socio_cobra_intereses entran en REDUCIDO y COMPLETO. socio_cobra_intereses es un dato actual del socio, pero estructural (cómo trabaja), no de desempeño; en préstamos directos (sin socio) vale False.
- Selección de modelos, referencia B2 (logística con solo log_monto, AUC 0,844): un modelo mejora de verdad si supera a B2 en AUC media, en al menos 5 de 6 folds y con DeLong significativo (p < 0,05) sobre todas las predicciones out-of-fold juntas (modelado.comparar_contra_referencia).
- Etapa 1 (conjunto REDUCIDO): logística L2 y L1, LDA, QDA, árbol de decisión, kNN (con muestra), Naive Bayes (referencia rápida) y ARD. SVM queda afuera (la lineal ≈ logística, la RBF no escala). K-means + PCA sobre socios y ARIMA quedan para la etapa 4.
- Desde la etapa 2, la referencia es la logística L2 (C = 1, REDUCIDO, AUC 0,901): un modelo mejora de verdad si la supera en AUC media, en al menos 5 de 6 folds y con DeLong p < 0,05. Si ningún árbol la supera, el modelo elegido es la logística.
- Etapa 2 (árboles, hiperparámetros razonables sin optimizar): Random Forest, Extra Trees, XGBoost, LightGBM y CatBoost, cada uno con REDUCIDO y COMPLETO. Parada temprana solo con las últimas 6 semanas del train de cada fold (antes del margen), 100 rondas; no se reentrena con esas semanas. LightGBM/CatBoost con categorías nativas sin agrupar; RF, ET y XGBoost con OrdinalPorTasa (raras < 30 → "otras", entero ordenado por % en riesgo del train del fold; elegido en vez del one-hot por memoria).
- Etapa 3: se optimiza SOLO LightGBM REDUCIDO (XGBoost empata y es 4 veces más lento; CatBoost no superó a LightGBM: 4/6 folds y DeLong en contra, así que no se corre Optuna para CatBoost). Optuna (estudio final, models/optuna_lgbm.db): 40 pruebas en un solo proceso, TPE semilla 42, SQLite (reanudable); prueba 0 = parámetros de la etapa 2, prueba 1 = mejor de la exploración; rangos ampliados: min_child_samples 5-1000 (log), reg_alpha 1e-5-10 (log), min_data_per_group 1-500 (log), colsample_bytree 0,2-1; el resto como en la exploración; objetivo = AUC media de los 6 folds con la misma parada temprana. Referencia: LightGBM REDUCIDO de la etapa 2; la versión optimizada mejora de verdad si la supera en AUC media, ≥ 5 de 6 folds y DeLong p < 0,05; si no, se quedan los parámetros de la etapa 2.
- Incidente de Optuna (30/11/2026): el primer estudio (50 pruebas) quedó lanzado dos veces; dos procesos escribieron en paralelo en el mismo SQLite (87 pruebas completas, sin reproducibilidad de semilla). Se frenaron los dos; el registro tenía una fila E3 de ese estudio (no corrupto) y se restauró con git; su caché y predicciones se apartaron a data/processed/cache_etapa3/exploracion/. Se conserva como exploración: models/optuna_lgbm_exploracion.db y parametros_lgbm_08_exploracion.json (mejor: prueba 80, AUC 0,9319; en el borde inferior: min_child_samples 22 de 20-1000, reg_alpha 0,0011 de 1e-3-10, min_data_per_group 12 de 10-500, colsample_bytree 0,43 de 0,4-1). Desde entonces notebooks/08 toma un bloqueo (models/optuna_lgbm.lock) y falla si ya hay otra corrida; si queda un .lock sin proceso vivo, borrarlo a mano.
- Simplificación (etapa 3): con los mejores parámetros, LightGBM REDUCIDO sin idioma, dias_desembolso_previo, desembolsado_antes ni falta_geo; si el AUC no baja de forma consistente (diferencia < 0,001 y DeLong no significativo), esas variables salen del conjunto final. Resultado: bajó 0,0011 en los 6 folds → se mantienen.
- socio_riesgo_relativo: % en riesgo del socio en su ventana (111 a 21 días antes), suavizado con peso 20 hacia la tasa global, dividido por la tasa global en la misma ventana; sin historia = 1. En REDUCIDO y COMPLETO.
- Categorías: LightGBM/CatBoost con manejo nativo; el resto agrupa las categorías con < 30 préstamos en el train del fold (y las no vistas) en "otras" antes del one-hot.

## Estado actual
- Paso 0 hecho: estructura, venv, esquema, script de descarga.
- Descarga completa hecha con --todos (población, no muestra) y socios. Tags y themes verificados (ver Clasificación).
- Paso 1 hecho: dataset en data/processed y notebooks/01_datos.ipynb.
- Diagnóstico feb-jun 2025, disbursalDate y minNoteSize hecho (notebooks/00); procesamiento.py ya tiene dias_desembolso_previo/desembolsado_antes y no tiene minNoteSize.
- EDA hecho (notebooks/02_eda.ipynb).
- Variables hechas (features.py, notebooks/03): REDUCIDO 78 (12 numéricas, 6 categóricas, 60 booleanas con 55 tags/themes; 108 columnas después del one-hot), COMPLETO 87. Test de no-leakage: 0 diferencias en 200 préstamos (fuera del calentamiento); el control con leakage falla en los 200. Fuera del calentamiento, sin NaN salvo lat/lon (29.234) y sin respaldos de train. Outliers (> p99,5 de train = 7.175 USD) reales: 42% LoanDirect, 46% grupales; no se tocan.
- Modelado: train sin calentamiento 456.411 (26,8% en riesgo), test 256.473.
- recaudando en mar-2023 (6.015, contra 6.912 en mar-2024 y ~8.470 en nov-dic 2023) es real, no arrastre: los préstamos de un mes casi no siguen recaudando a mediados del mes subsiguiente (3-18 de ~15.000), el volumen publicado es el de 2024 y el stock es menor porque la recaudación duraba menos (10,8 días de stock contra 13-15).
- Esquema de evaluación hecho (modelado.py, notebooks/04). Folds (train desde 1/3/2023): n train 146.587 a 387.379; % en riesgo de validación 30,4 / 30,8 / 30,5 / 27,9 / 13,0 / 10,2.
- Calidad: 0 duplicados, 0 raisedDate < fundraisingDate, 0 montos ≤ 0. Ventana ≠ 35 días: 8.609 (1,2%; 45 días 0,6%). ~20.900 financiados después de plannedExpirationDate, 1.687 en más de 36 días (máx. 173): Kiva extiende plazos; no afecta la target.

- Baselines hechos (notebooks/05, AUC media ± desvío en la CV; recall top 20%):
  - trivial 0,500; B1 historial del socio como puntaje 0,760 ± 0,043 (42,2%), se degrada de 0,81 en 2024-T1 a 0,69 en 2025-T2.
  - B2 logística con log_monto 0,844 ± 0,012 (50,3%), estable también en 2025.
  - B3 logística con log_monto + socio 0,847 ± 0,013 (51,7%): le gana a B1 en los 6 folds, pero a B2 solo en 3 (los primeros de 2024). Coeficientes estandarizados: monto +1,03, socio +0,74 (correlación entre ambas 0,50).
  - Negocio (B3, folds de 2024): ayudar al 20% de mayor puntaje = ~39.000 préstamos/año, captura el 48% de los en riesgo (~28.000 de 58.500); el 72% de los ayudados está en riesgo (azar: 30%).

- Etapa 1 hecha (notebooks/06, AUC media ± desvío; recall top 20%; todos con REDUCIDO):
  - Logística L2 C=1 0,9012 ± 0,0091 (60,2%), L1 C=0,1 0,9012; la regularización casi no importa (C 0,1-10 igual). ARD + L2 0,9009 con 73-81 de 108 columnas. kNN k=100 (entrena con 30.000) 0,8985. Árbol d=8 0,8981 ± 0,0225 (mejor en 2024-T2 a T4, se cae a 0,859 en 2025-T2). ARD lineal 0,8925, LDA 0,8923, QDA reg 0,5 0,8568 (reg 0 no ajusta: covarianza singular), Naive Bayes 0,7676 (peor que B2).
  - Mejoran de verdad sobre B2: logísticas, ARD + L2, kNN, árbol, ARD lineal, LDA, QDA 0,5. No: NB, QDA 0,1, monto + socio relativo.
  - socio_riesgo_relativo no reemplaza al historial absoluto: con el monto da 0,846 (B3 0,847); peor en 2025-T1 (−0,014), mejor en 2025-T2 (+0,011).
  - ARD descarta en ≥ 4 folds recaudando, financiado_cohorte_2a3d, borrowerCount, dias_desembolso_previo, falta_geo y varios tags/themes; L1 descarta sobre todo una categoría de cada one-hot (redundancia de codificación).

- Análisis por grupos (notebooks/06 f): sacar el monto cuesta 0,058 de AUC; condiciones del préstamo 0,010, socio 0,008, sector 0,006, tags/themes/estado de la plataforma ~0,003 cada uno, prestatario 0,003; idioma, desembolso y falta_geo ~0 en los dos sentidos (candidatos a salir). El estado de la plataforma solo aporta en 2025 (−0,018 al sacarlo en 2025-T2); el socio aporta en 2024-T1 y resta en 2025-T2.
- Calibración: ningún modelo ajusta el nivel en 2025 (2025-T1 real 13%, predicen 27-30%; 2025-T2 real 10%, B2 30%, B3 20%, L2 17%). Para usar probabilidades en un régimen nuevo hace falta recalibrar.
- Etapa 2 hecha (notebooks/07; AUC media ± desvío; recall top 20%; log loss): XGBoost COMPLETO 0,9307 ± 0,0161 (64,5%; 0,293), XGBoost REDUCIDO 0,9305 (64,2%; 0,291), LightGBM COMPLETO 0,9299, LightGBM REDUCIDO 0,9294 (64,1%; 0,289; 0,7 min los 6 folds), RF REDUCIDO 0,9197, RF COMPLETO 0,9184, ET COMPLETO 0,8988, ET REDUCIDO 0,8900. Mejoran de verdad sobre la logística L2: XGBoost, LightGBM y RF (los dos conjuntos); ET no. La ventaja se achica en 2025-T2 (XGBoost +0,008; RF −0,005). COMPLETO ≈ REDUCIDO en los boostings. Importancia (XGBoost): log_monto 35%, lenderRepaymentTerm 13%, log_monto_por_prestatario 8%.
- CatBoost REDUCIDO (38 min los 6 folds, hasta 1.673 árboles): AUC 0,9298 ± 0,0183 (64,0%; log loss 0,294), mejora de verdad sobre la L2 (6/6, +0,029), pero empata con LightGBM REDUCIDO (gana 4/6, +0,0004; DeLong total −0,0005) y XGBoost REDUCIDO (3/6, −0,0007); peor nivel en 2025-T2 (20,6% vs 10,2% real). COMPLETO no se corrió: no mejoró en ningún otro modelo. Queda afuera de la etapa 3.
- Etapa 3 hecha (notebooks/08; estudio final de 40 pruebas, 132 min, mediana 3,4 min por prueba). Mejor: prueba 14, AUC 0,9320 ± 0,0164 (recall top 10% 37,0%, top 20% 64,4%; log loss 0,282); prueba 0 (etapa 2) 0,9298, prueba 1 (mejor de la exploración) 0,9319. Parámetros en models/parametros_lgbm_08.json: learning_rate 0,011, num_leaves 58, min_child_samples 29, colsample_bytree 0,33, subsample 0,71, reg_lambda 0,022, reg_alpha 0,011, cat_smooth 15,6, min_data_per_group 9.
  - Contra LightGBM REDUCIDO etapa 2: mejora de verdad (+0,0026, gana 5/6, pierde 2025-T1 −0,001, gana 2025-T2 +0,009; DeLong +0,0027, p ≈ 1e-165). Optimista: los parámetros se eligieron con los mismos folds.
  - fANOVA: colsample_bytree 47%, min_data_per_group 35%, learning_rate 9%; reg_lambda/reg_alpha ~0.
  - Borde: learning_rate 0,011 queda en el borde inferior (0,01) y en 4 de 6 folds se usan 1.918-1.998 de los 2.000 árboles: el tope de n_estimators limita. Los otros cuatro ya no quedan en el borde.
  - Simplificación: sin idioma, desembolso ni falta_geo la AUC baja 0,0011 (0/6 folds, DeLong p ≈ 3e-88) → las 4 variables se mantienen (en la logística no aportaban; LightGBM sí las usa). E3_LGBM_optimizado_simple queda registrado como experimento.
  - Calibración: no ajusta el nivel en 2025 (2025-T1 predice 25% contra 13% real; 2025-T2 18% contra 10%).
- Modelo elegido hasta ahora: LightGBM REDUCIDO (78 variables) con models/parametros_lgbm_08.json.

## Próximos pasos
1. Decidir si se extiende learning_rate por debajo de 0,01 / n_estimators por encima de 2.000 (quedó en el borde y el tope de árboles limita).
2. Etapa 4: ensamble, K-means + PCA sobre socios, ARIMA y texto.
3. Modelo final: recalibración (el nivel no ajusta en 2025), SHAP y evaluación en test.
