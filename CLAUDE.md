# Trabajo final - Análisis Predictivo: préstamos "en riesgo" en Kiva

> Memoria del proyecto. Leer al empezar cada sesión. Al terminar una tarea que cambie el estado del proyecto (datos nuevos, una transformación, un modelo, una decisión), actualizar "Estado actual" y "Próximos pasos" y agregar las decisiones nuevas. Mantenerlo corto: es un resumen, no una copia de los notebooks.

## Tema y target
- Predecir, al momento de publicar un préstamo en Kiva, si va a estar "en riesgo".
- en_riesgo = 1 si no se financió dentro de los 21 días desde fundraisingDate (raisedDate − fundraisingDate > 21 días) o si expiró (sin raisedDate); 0 si se financió antes.
- Se excluyen los préstamos todavía recaudando (status = fundraising). Otros estados sin raisedDate (refunded, etc.) se revisan en el EDA.
- Prueba con 1.936 préstamos: en_riesgo ≈ 25,5% (2023 28%, 2024 28%, 2025 19%, 2026 27%). Expirados ≈ 0,1%: la clase positiva es casi toda "tardó más de 21 días".

## Datos
- Fuente: API GraphQL pública https://gateway.production.kiva.org/graphql (api.kivaws.org da 403; los snapshots CSV no están disponibles).
- src/descarga_kiva.py: muestra aleatoria de 25.000 IDs por año (2023-2026, semilla 42 por año) → data/raw/prestamos_{año}_{bloque}_{n}.jsonl.gz (1.000 IDs por archivo), reanudable; --socios → data/raw/socios.jsonl.gz; log en data/raw/descarga.log.
- Rangos de ID por año (búsqueda binaria sobre fundraisingDate): 2023 desde 2.502.542, 2024 desde 2.705.173, 2025 desde 2.907.633, 2026 desde 3.105.536 hasta ~3.278.000.
- Se pide con lend.loans(filters: {status: all, loanIds: [...]}, limit: 100): 100 préstamos por petición con todos los campos, incluidos los expirados. Comparado contra la consulta por ID con alias en 3 rangos: los mismos préstamos. Con alias, estos campos cuestan ~58 de complejidad por préstamo (límite 230) → solo 3 por petición.
- Límites de la API: complejidad ≤ 230 por consulta (no aplica igual a la búsqueda), consultas muy grandes → 403 del firewall, offset de búsqueda ≤ 20.000. ~3 s por petición de 100 con 0,5 s de pausa.
- ~3% de los IDs no son públicos (la API no los devuelve): nulos, no se pueden recuperar.
- Los datos no se suben al repo: se regeneran con el script.

## Clasificación de campos (LoanPartner / LoanBasic)
- Conocidos al publicar (candidatos a variables): loanAmount, minNoteSize, borrowerCount, gender, sector, activity, geocode (country isoCode/region, city, state, latitude, longitude), description, use, whySpecial, originalLanguage, repaymentInterval, lenderRepaymentTerm, terms (currency, flexibleFundraisingEnabled, lossLiabilityCurrencyExchange, lossLiabilityNonpayment), distributionModel / __typename (socio o directo), partnerId, anonymizationLevel, plannedExpirationDate − fundraisingDate (ventana: 35 días en el 98%), fundraisingDate (día, hora, mes), disbursalDate (desembolso previo: 98% antes de publicar), previousLoanId, video, image, LoanDirect: trusteeId, yearsInBusiness, ageAtTimeOfLoan.
- Posteriores a la publicación (leakage, nunca en X): status, statusLabel, raisedDate, expiredDate, refundedDate, defaultedDate, endedDate, lenders, lendingActions, loanFundraisingInfo (fundedAmount, reservedAmount, isExpiringSoon), teams, comments, updates, managedAccountLending, paidAmount, arrearsAmount, delinquent, hasCurrencyExchangeLossLenders, endorser, journalCount, repayments.
- Dudosos (verificar antes de usar):
  - Matching (isMatchable, matcherName, matchRatio, matchingText, simultaneousMatching): es el estado actual; se borra al financiarse (2 de 1.936 con matcher). No sirve como histórico.
  - inPfp, pfpMinLenders, dafEligible: estado actual.
  - tags: mezcla etiquetas de Kiva y de prestamistas; "user_favorite" (29%) la ponen los prestamistas → leakage. Las "#..." pueden agregarse después de publicar.
  - themes (LoanPartner, 31% vacío) y researchScore: del tema del socio; pueden incluir campañas posteriores (p. ej. "Earth Day Campaign").
  - Datos del socio (riskRating, defaultRate, arrearsRate, loansPosted, averageTimeToFundDays, totalAmountRaised...): son valores de hoy, no de la fecha de publicación. averageTimeToFundDays incluye el resultado de los préstamos de la muestra. Preferir variables del socio calculadas con train (historial previo a cada préstamo).
  - geocode.country.ppp: valor actual del país.
  - Casi vacíos: video, graceMonths, repaymentCount, previousLoanId, campos de LoanDirect (99,7% de los préstamos son de socio).

## Estructura
- src/descarga_kiva.py: descarga (ver Datos). src/procesamiento.py, src/features.py, src/modelado.py: vacíos por ahora.
- notebooks/: EDA y modelos. data/raw, data/processed (fuera de git). models/ (los .pkl fuera de git). presentacion/.
- registro_modelos.csv: una fila por experimento (métricas sobre test y CV en train).

## Convenciones
- Partición temporal por fundraisingDate: train ene-2023 a jun-2025, test jul-2025 a oct-2026. Excluir préstamos todavía recaudando.
- Todo lo que se calcula con datos (encodings, medianas, frecuencias, historial del socio, vocabularios de texto) sale de train y se aplica igual a test. Validación dentro de train también temporal.
- Las explicaciones y textos de los notebooks van en español.
- Al crear o modificar un notebook, dejarlo ejecutado con las salidas guardadas: correrlo con nbclient (venv, kernel python3) y escribir el resultado en el mismo archivo.
- Entorno: .venv (Python 3.13, pandas 3). No instalar pyarrow (en el TP3 rompía regex con pandas 3); para parquet, fastparquet.
- requests usa truststore (certificados del sistema): en esta máquina Avast intercepta TLS con su propia CA.
- La computadora es una notebook: para corridas largas, cargador conectado y tapa abierta.

## Estado actual
- Paso 0 hecho: estructura, venv, introspección del esquema, script de descarga probado con 2.000 IDs (500 por año): 1.936 préstamos, 3,2% nulos, 62 s.
- Descarga completa (100.000 IDs, ~1 h estimada) todavía no lanzada.

## Próximos pasos
1. Lanzar la descarga completa y la de socios.
2. procesamiento.py: aplanar los jsonl.gz, target, filtros (fundraising), partición temporal → data/processed.
3. EDA en notebooks/ (incluye verificar los campos dudosos).
4. Modelo base y registro en registro_modelos.csv.
