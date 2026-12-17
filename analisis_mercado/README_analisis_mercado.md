# Análisis exploratorio del mercado spot TL

Todo el informe está en una sola libreta: `informe_mercado_spot.ipynb`. Contiene el texto, el código, las tablas y las figuras de cada sección, y se amplía con cada sección nueva.

## Contenido de la carpeta

- `informe_mercado_spot.ipynb`: el informe.
- `codigo/01_calidad_datos.py`: lee los 153 archivos diarios y deja en `datos_procesados/` los paneles hub-día y región-día, más las tablas `tablas/calidad_*.csv`. `codigo/comun.py` tiene rutas, periodos, feriados y la carga de datos.
- `metricas_fidelidad.md`: métricas, tolerancias y regla de aceptación para comprobar el generador de mercado sintético.
- `codigo/metricas.py`: funciones de medición del informe (memoria por hub y por lane, descomposición de la lane) para aplicarlas igual al mercado real y al simulado. `codigo/verificar_metricas.py` comprueba que reproducen las cifras del informe (`tablas/verificacion_metricas_hub.csv` y `_lane.csv`). Las referencias de ida y vuelta y de tendencia se miden en las ventanas (`ventanas_referencia.py`).
- `insumos_generador/`: parámetros del generador estimados solo con entrenamiento (`codigo/estimar_insumos.py`): nivel y escala por hub, dependencia por distancia y memoria objetivo por región, y (`codigo/estimar_insumos_lane.py`) el universo de lanes con su nivel, patrón semanal, escala y pesos. El diagnóstico contra el informe está en `tablas/insumos_01_diagnostico.csv`.
- `codigo/generador_mercado.py`: generador de mercado sintético a nivel lane-día (ver «Generador de mercado»). No usa nada del simulador del DRL.
- `datos_procesados/`: paneles que usa la libreta (`hub_dia.csv`, `region_dia.csv`) y los residuos que ella genera (`residuos_hub_dia.csv`).
- `tablas/` y `figuras/`: cada tabla y figura de la libreta, también como archivo.

## Cómo ejecutar

1. Desde `codigo/`: `python 01_calidad_datos.py` (Python 3 con pandas, numpy y openpyxl). Solo hace falta una vez, o si cambian los datos.
2. Abrir `informe_mercado_spot.ipynb` desde esta carpeta y ejecutar todas las celdas (además de lo anterior, scipy y matplotlib).

Las rutas de `01_calidad_datos.py` se calculan desde su ubicación y se pueden cambiar con las variables de entorno `TESIS_DIR` (raíz del proyecto) y `ANALISIS_DIR` (esta carpeta). La libreta también respeta `ANALISIS_DIR`. Desde la sección 6 la libreta vuelve a leer los CSV diarios (carpeta `datos/datos_finales_jun_oct_2026/`) para trabajar con cada lane y día; los busca en la carpeta que contiene a `analisis_mercado/`, o en `TESIS_DIR` si está definida. Esa celda tarda cerca de 10 segundos y necesita unos 2 GB de memoria. Las distancias salen de `datos/distance.csv` (matriz de 194 × 194, origen en filas y destino en columnas), también desde esa carpeta raíz o desde `TESIS_DIR`; `hubs_id.xlsx` aporta la región de cada hub.

## Paneles que deja `01_calidad_datos.py`

- `datos_procesados/hub_dia.csv`: 29.682 filas (194 hubs × 153 días) con cargas salientes (con y sin diagonal), cargas entrantes, LTR, camiones, `q1`, `q2`, `q3` y media ponderadas por cargas, mediana de `q2` entre lanes con cargas, distancia ponderada (de `distance.csv`), región, periodo, día de la semana y feriado. Solo 62 hub-días no tienen cargas salientes y por eso no tienen tarifa.
- `datos_procesados/region_dia.csv`: 765 filas (5 regiones × 153 días) con cargas, camiones, LTR regional y `q2` ponderada.
- El panel lane-día no se guarda (pesa cientos de MB); `codigo/comun.py` lo reconstruye cuando una sección lo necesita.

## Cómo se reproduce

`codigo/01_calidad_datos.py` lee los 153 archivos y deja en `datos_procesados/` los paneles por hub-día y región-día, más las tablas de calidad. La libreta parte de esos paneles; cada tabla y figura que genera se guarda además en `tablas/` y `figuras/`. Las rutas se calculan desde la carpeta de la libreta; la variable de entorno `ANALISIS_DIR` permite cambiarlas.

## Generador de mercado

Representa el mercado lane-día con lo que encontró el informe: memoria entre días por hub y por lane, correlación entre hubs según distancia, reparto de la varianza de la lane, presencia de lanes (cadena de dos estados), forma de la tarifa (seis cuantiles ordenados más la media), LTR por hub y camiones como cargas ÷ LTR. De él se sortean los escenarios de entrenamiento del DRL y de los baselines. Una segunda configuración, `codigo/regimen_sep_oct.py`, mueve la memoria de la tarifa, la correlación entre hubs y el volumen hacia septiembre-octubre y sirve solo para evaluar una política ya entrenada.

Vocabulario: un **escenario** es un bloque de 30 días simulado, con los tres parámetros de abajo fijos durante todo el bloque. Un **episodio** del DRL es un ciclo de como máximo 77 horas (unos 7 días) que arranca en un día sorteado dentro de un escenario. Se usa un escenario nuevo por episodio. Los nombres del código (`fijar_episodio`, `fijar_episodio_tipico`, `nivel_episodio.csv`) usan la palabra «episodio» y se refieren al escenario. Se fija solo con el entrenamiento (15 jun – 31 ago), medido en 7 ventanas de 30 días (la misma duración que una réplica); septiembre y octubre solo se informan.

Por escenario se sortean tres cosas, todas uniformes e independientes (`GeneradorMercado().simular(semilla, dias=30, u_tarifa=None, u_cargas=None, u_nivel=None)`):
- `u_tarifa`: memoria de la parte propia de la lane en la tarifa, entre los extremos 0,426 y 0,506.
- `u_cargas`: lo mismo para las cargas, entre 0,290 y 0,376.
- `u_nivel`: cambio de nivel de volumen y de tarifa, entre el mínimo y el máximo observado en las ventanas (`insumos_generador/nivel_episodio.csv`); `"ninguno"` lo desactiva.

Los extremos salen de la media y la desviación de las 7 ventanas (media ± √3 · desviación). La memoria del hub y la correlación entre hubs no se sortean: su variación entre ventanas es la misma que produce el muestreo de una réplica de 30 días. Detalle en `metricas_fidelidad.md`.

Ejecución rápida: `python generador_mercado.py` desde `codigo/` (cerca de 0,7 s por 50 días). `simular` devuelve un diccionario con `lanes` (por lane-día: `load_availability`, `q2`, `min`, `q1`, `q3`, `p90`, `max`, `mean`) y `hubs` (por hub-día: `cargas_salientes`, `q2_pond`, `ltr`, `camiones`). `fijar_episodio_tipico()` deja el escenario en `u = 0,5` y nivel central, que es donde se hacen los ajustes.

### Scripts (en `codigo/`) y orden para rehacer el ajuste

1. `estimar_insumos.py`, `estimar_insumos_lane.py`: insumos por hub y por lane, solo con entrenamiento.
2. `forma.py estimar`: forma de la tarifa (`forma_lane.csv`, `forma_param.csv`, `forma_sd.csv`, `forma_corr.csv`). Reinicia las correcciones de `calibrar_forma.py`.
3. `ventanas_referencia.py <idx,...|todas>` y luego `ventanas_referencia.py resumen`: mide las 113 métricas en las 7 ventanas (34 de ellas forman el núcleo de la prueba de fidelidad), en septiembre y en octubre. Deja `tablas/ventanas_01_valores.csv` y `ventanas_02_resumen.csv`.
4. `fijar_objetivos_ventanas.py`: escribe `memoria_objetivo.csv`, `memoria_lane_ventanas.csv` y `hub_sd_ventanas.csv`.
5. `calcular_nivel_episodio.py`: rango del cambio de nivel.
6. `calibrar_presencia.py`: `presencia.csv`.
7. `calibrar_generador.py hubs [rondas]` (memoria y escala por hub: `phi_hub.csv`, `hub_escala.csv`) y `sd [rondas]` (solo la escala).
8. `calibrar_extras.py [iteraciones]`: `ajustes.csv` (escala de la desviación de la lane por tamaño).
9. `calibrar_forma.py [iteraciones]`: corrige `forma_param.csv` contra las ventanas.
10. `calibrar_generador.py lanes [rondas]`: `phi_propia.csv` (extremos bajo y alto de la memoria propia de la lane).
11. `calibrar_dependencia.py [rondas]`: `dependencia_bandas.csv` (parte del archivo existente, si lo hay).
12. Comprobación: `python comprobar_generador.py [n] [evaluar]` (40 réplicas por omisión) y `python figura_fidelidad.py`. Variables de entorno: `FID_U`, `FID_V` (fijan `u_tarifa` y `u_cargas`), `FID_NIVEL` (`ninguno` o «a,b») y `FID_SUF` (sufijo de los archivos). Salidas: `tablas/fidelidad_01.csv`, `fidelidad_01_replicas.csv` y `figuras/fidelidad_01_resumen.png`. La regla de aceptación vive en `fidelidad.py`.

13. Fidelidad en semanas (la escala de un ciclo del DRL): `python fidelidad_semanal.py real`, `python fidelidad_semanal.py replicas 1 40` y `python fidelidad_semanal.py evaluar`. Salidas: `tablas/semanal_01_valores_reales.csv`, `semanal_02_valores_replicas.csv` y `semanal_03_fidelidad.csv`.

14. Configuración alterna tipo septiembre-octubre (solo para evaluar una política, no para entrenar): `python regimen_sep_oct.py ajustar`, luego `replicas 4000 4039` y `evaluar`. Parámetros en `insumos_generador/regimen_sep_oct.csv`; salidas `tablas/regimen_01_replicas.csv` y `regimen_01_sep_oct.csv`. En código: `from regimen_sep_oct import aplicar; g = aplicar(GeneradorMercado())`. 14 de 34 métricas del núcleo coinciden con septiembre-octubre, frente a 8 de 34 con la base (detalle y límites en `metricas_fidelidad.md`).

15. Escenarios en el formato del DRL: `codigo/escenarios_drl.py` (`FuenteEscenarios(nodos, regimen).escenario(semilla)` y `python escenarios_drl.py banco ...` para bancos reanudables), con configuración base o alterna. Lo que debe hacer el repo del DRL para leerlos está en `integracion_drl.md`.

Todos los calibradores se ejecutan con el escenario típico.

Métricas, reglas de aceptación, resultados (33 de las 34 métricas del núcleo pasan en ventanas de 30 días y 31 de 34 en semanas) y limitaciones: `metricas_fidelidad.md`. Todo el trabajo del generador queda dentro de `analisis_mercado/`.
