# Métricas de fidelidad del generador de mercado

Fecha: 2026-12-10. Las referencias salen de `tablas/ventanas_01_valores.csv` (generado por `codigo/ventanas_referencia.py`); las funciones de medición están en `codigo/metricas.py` y `codigo/forma.py` y reproducen las cifras del informe (`tablas/verificacion_metricas_hub.csv` y `verificacion_metricas_lane.csv`).

## Periodos

| Periodo | Fechas | Uso |
|---|---|---|
| Entrenamiento | 15 jun – 31 ago (78 días) | Único periodo con el que se fijan los valores del generador |
| Validación | septiembre (1 a 30) | Solo se informa; no entra en ningún ajuste ni en la regla de aceptación |
| Prueba | octubre (1 a 30) | Solo se informa; ver «Septiembre y octubre» |

Los días 1 a 14 de junio no se usan. Son los mismos periodos del DRL, de modo que el generador representa el mercado en el que entrena el agente.

## Referencias en ventanas de 30 días

Cada réplica del generador dura 30 días. Las cifras del informe para el entrenamiento se miden sobre 78 días, y una ventana más larga incluye más variación lenta y da una memoria más alta. Por eso todas las referencias del entrenamiento se miden en **7 ventanas de 30 días** dentro de 15 jun – 31 ago, que empiezan el 15 jun y avanzan de 7 en 7 días (la última empieza el 27 jul y termina el 25 ago). Cada ventana lleva 20 días previos de calentamiento. `codigo/ventanas_referencia.py` mide las 113 métricas en las 7 ventanas más septiembre y octubre con la misma función que se aplica a las réplicas (`tablas/ventanas_01_valores.csv` y `ventanas_02_resumen.csv`).

Memoria de un día de las cargas y de la tarifa, 78 días frente a ventanas de 30 días:

| Medida | 78 días | Ventanas (media, mínimo – máximo) | Septiembre | Octubre |
|---|---|---|---|---|
| Hub, tarifa | 0,707 | 0,594 (0,515 – 0,635) | 0,485 | 0,495 |
| Hub, cargas | 0,662 | 0,558 (0,503 – 0,638) | 0,455 (0,585 sin Labor Day) | 0,598 |
| Lane, parte propia, cargas | 0,40 | 0,333 (0,284 – 0,356) | 0,33 | 0,29 |
| Lane, parte propia, tarifa | 0,57 | 0,466 (0,423 – 0,489) | 0,37 | 0,35 |
| Autocorrelación de cargas a 2 días | 0,389 | 0,181 | 0,27 | 0,31 |

Con esta referencia, la memoria de las cargas de septiembre (sin Labor Day) y de octubre queda dentro del rango del entrenamiento: en cargas no hay un cambio de régimen. La memoria de la tarifa baja de forma gradual y en septiembre y octubre queda por debajo del rango de las ventanas: ese cambio es real y no se puede representar desde el entrenamiento.

## Regla de aceptación

Se generan 40 réplicas de 30 días (semillas 1 a 40), cada una con los parámetros del escenario sorteados (ver más abajo). Cada métrica se calcula con la misma función que el informe. Una métrica pasa si:

- **A.** La mediana de las réplicas cae entre el mínimo y el máximo de las 7 ventanas de entrenamiento, con una tolerancia de 1 % de la magnitud más 0,003.
- **B.** El intervalo del 5 % al 95 % de las réplicas se traslapa con el cubrimiento de los intervalos de las ventanas (misma tolerancia). La versión sin tolerancia queda en `B_estricta` y `pasa_estricta`.

Se puntúan las 34 métricas del núcleo (ver «Métricas»); el resto se mide y no se reporta. Las reglas están en `REGLAS` y los grupos puntuados en `NUCLEO`, ambos en `codigo/fidelidad.py`.

Septiembre y octubre aparecen como columnas informativas (`val_sep`, `val_oct`, `val_sep_dentro`, `val_oct_dentro`: el valor real cae dentro del intervalo 5–95 % de las réplicas) y como `sd_ventanas` y `sd_replicas` (dispersión entre ventanas y entre réplicas).

## Qué fija cada cosa

Todos los valores salen del entrenamiento (las 7 ventanas). Cada ajuste se hace en lazo cerrado: se simula el generador en un **escenario típico** (`u = 0,5` y nivel en el centro del rango) y se corrige hasta igualar la media de las ventanas.

| Qué | Archivo en `insumos_generador/` | Script |
|---|---|---|
| Nivel por hub y por lane, patrón semanal, universo de lanes | `hub.csv`, `lane_universo.csv`, `lane_patron_semanal.csv`, `lane_escala.csv`, `lane_pesos.csv` | `estimar_insumos.py`, `estimar_insumos_lane.py` |
| Objetivos: memoria del hub por región, memoria propia de la lane, desviación del residuo por hub | `memoria_objetivo.csv`, `memoria_lane_ventanas.csv`, `hub_sd_ventanas.csv` | `fijar_objetivos_ventanas.py` |
| Rango del cambio de nivel | `nivel_episodio.csv` | `calcular_nivel_episodio.py` |
| Memoria del hub (φ por región) y escala de los residuos por hub | `phi_hub.csv`, `hub_escala.csv` | `calibrar_generador.py hubs` y `sd` |
| Memoria propia de la lane (extremos bajo y alto) | `phi_propia.csv` | `calibrar_generador.py lanes` |
| Dependencia entre hubs por (misma región o no, banda de distancia) | `dependencia_bandas.csv` | `calibrar_dependencia.py` |
| Presencia de lanes (cadena de dos estados) | `presencia.csv` | `calibrar_presencia.py` |
| Desviación del residuo de la lane por tamaño | `ajustes.csv` | `calibrar_extras.py` |
| Forma de la tarifa (mínimo, q1, q3, p90, máximo y media respecto a q2) | `forma_lane.csv`, `forma_param.csv`, `forma_sd.csv`, `forma_corr.csv` | `forma.py estimar` y `calibrar_forma.py` |

`forma.py estimar` calcula la forma con las medianas de todo el entrenamiento y `calibrar_forma.py` la corrige contra las ventanas: el desplazamiento medio (S1), la memoria (S4), el coeficiente sobre el residuo de q2 (S3) y la escala de q1 y q3 (S5). El piso de la desviación de origen en tarifa es 0,01.

## Parámetros sorteados por escenario

**Memoria de la parte propia de la lane (`u_tarifa` y `u_cargas`, uniformes en [0, 1] e independientes).** Interpolan solo el φ propio de la lane entre dos extremos (`phi_propia.csv`). Cada extremo es el de una uniforme con la misma media y desviación que las 7 ventanas (media ± √3 · desviación):

| Variable | Media de las ventanas | Desviación | Extremo bajo | Extremo alto | φ propio bajo | φ propio alto |
|---|---|---|---|---|---|---|
| Cargas, parte propia | 0,333 | 0,025 | 0,290 | 0,376 | 0,397 | 0,483 |
| Tarifa, parte propia | 0,466 | 0,023 | 0,426 | 0,506 | 0,536 | 0,616 |

Ningún extremo se tomó de septiembre ni de octubre.

La memoria del hub, la correlación entre hubs y la forma de la tarifa **no se sortean**. Al fijar φ del hub y repetir réplicas, la desviación de la memoria del hub entre réplicas (0,049 cargas, 0,041 tarifa) iguala a la que hay entre ventanas reales (0,042 y 0,044): esa variación es ruido de muestreo, y sortearla añadiría variación que ya tiene el generador. En la memoria propia de la lane ocurre lo contrario: entre réplicas la desviación es 0,002 y entre ventanas 0,023 a 0,025, de modo que es variación real y sí se sortea.

**Cambio de nivel (`u_nivel`).** Un par de uniformes, una para el volumen y otra para la tarifa, entre el mínimo y el máximo del nivel de las ventanas (en log, relativo a la media de 78 días): `nivel_episodio.csv`. Con `"ninguno"` el escenario no cambia de nivel.

| Variable | Media | Desviación | Mínimo | Máximo |
|---|---|---|---|---|
| Volumen | 0,094 | 0,076 | −0,037 | 0,225 |
| Tarifa | 0,007 | 0,024 | −0,034 | 0,048 |

## Métricas (núcleo de 34)

La prueba puntúa 34 métricas: de 1 a 8 por cada ítem «no puede faltar» de la sección 11 del informe. Para cada ítem se puntúa una cifra global o dos extremos (lunes y domingo; cerca, medio y lejos en distancia) y no cada celda de un desglose. Están en `NUCLEO` de `codigo/fidelidad.py`.

| Ítem del informe | Métricas puntuadas | Nº | Regla |
|---|---|---|---|
| 1. Tamaño y ritmo semanal | Factor semanal de las cargas: lunes y domingo | 2 | A |
| 2. Memoria de las cargas | Memoria de un día del hub (global); autocorrelación a 2 y a 3 días; memoria de un día por lane (todas las lanes y solo el componente propio) | 5 | A y B la memoria, A la autocorrelación |
| 3. Memoria de la tarifa | Memoria de un día del hub (global) y por lane (todas las lanes y solo el componente propio) | 3 | A y B |
| 4. Movimiento conjunto | Correlación según distancia en tres puntos (misma región < 250, otra región 500-1.000, otra región > 2.000), en cargas y en tarifa | 6 | A |
| 5. Tarifa según la distancia | Elasticidad entre lanes | 1 | A |
| 6. Desbalance e ida y vuelta | Spearman del desbalance por hub; cociente mediano de ida y vuelta; parte de la varianza que explica la pareja | 3 | A |
| 7. Parte propia de la lane | Porcentaje de la varianza que es propia de la lane, en cargas y en tarifa | 2 | A y B |
| 8. Forma de la tarifa | Mediana del cociente respecto a q2 (mínimo, q1, q3, p90, máximo y media); correlación con el residuo de q2 (mínimo y máximo) | 8 | A y B |
| 9. Presencia | Con cargas hoy si tuvo ayer y si no tuvo ayer (todas las lanes); porcentaje de lanes con cargas el lunes y el domingo | 4 | A y B |

El movimiento conjunto (ítem 4) se puntúa por distancia, no por región: el informe indica que a igual distancia la región casi no agrega, y que conviene un factor nacional más una dependencia que baja con la distancia.

Lo demás se sigue midiendo (`tablas/ventanas_01_valores.csv` tiene 113 métricas) pero ni se puntúa ni se reporta: la correlación media dentro de la región, los desgloses por región y por tamaño de lane, la forma por tamaño, la memoria de la forma, la pendiente dentro de la ventana, la memoria del LTR y el tamaño por hub.

**Lo que el núcleo no cubre.** No hay métrica puntuada para el tamaño de cada hub (ítem 1): el nivel de cada lane sale del entrenamiento y el volumen total se revisa aparte (ver Limitaciones). Tampoco la tendencia lenta de nivel ni el detalle de los hubs grandes, ambos «conviene» del informe.

## Resultado

Tabla: `tablas/fidelidad_01.csv`; valores por semilla en `tablas/fidelidad_01_replicas.csv`. Pasan **33 de 34** filas con 40 réplicas (referencias = 7 ventanas de entrenamiento; `u_tarifa`, `u_cargas` y nivel sorteados por réplica). No pasa una:

| Métrica | Mediana de las réplicas | Rango de las ventanas |
|---|---|---|
| Correlación en tarifa, misma región < 250 | 0,530 | 0,563 – 0,675 |

### Septiembre y octubre (solo información)

El valor real cae dentro del intervalo 5–95 % de las réplicas en 7 de 34 filas para septiembre y 8 de 34 para octubre. Era de esperar: ambos meses están fuera de la distribución de entrenamiento y los intervalos de las réplicas son angostos. La mediana de la razón entre la desviación de las réplicas y la de las ventanas es 0,74. Lo que muestran:

- **Memoria de las cargas.** Hub: septiembre 0,455 (0,585 sin Labor Day) y octubre 0,598, frente a ventanas de 0,503 a 0,638: dentro del rango (septiembre solo por el feriado). Lane propia: 0,333 y 0,295, con las ventanas en 0,284 a 0,356.
- **Memoria de la tarifa.** Hub: 0,485 y 0,495, por debajo del mínimo de las ventanas (0,515). Lane propia: 0,374 y 0,350, por debajo de 0,423.
- **Correlación entre hubs en cargas.** Septiembre y octubre están por encima del máximo de las ventanas en casi todas las bandas de distancia (por ejemplo, dentro de la región 0,59 y 0,57 frente a 0,23 – 0,51).
- **Correlación entre hubs en tarifa.** Cae a 0,0 – 0,3 en distancias largas, por debajo de las ventanas.
- **Reparto de la varianza de la tarifa.** Hub de destino 16,6 % y 18,6 % (ventanas 3,8 – 5,6 %); parte propia 64 % y 61 % (ventanas 72 – 82 %).
- **Forma.** Mínimo y máximo más anchos y presencia de fin de semana más baja.
- **Volumen.** El total de cargas baja: 13,2 millones en septiembre y 12,3 millones en octubre, frente a 15,5 – 19,1 millones en las ventanas.

El generador con parámetros de entrenamiento no representa estas diferencias; la configuración alterna (más abajo) mueve parte de ellas. **Octubre no es virgen:** sus valores del informe se leyeron antes de fijar parte del diseño, de modo que su evaluación es informativa y no una prueba fuera de muestra.

## Fidelidad en ventanas de 7 días

Un ciclo del DRL dura como máximo 77 horas, así que el agente decide dentro de semanas, no de meses. `codigo/fidelidad_semanal.py` repite la comprobación con las mismas métricas y la misma función de medición, en semanas de lunes a domingo:

- **Reales:** 11 semanas consecutivas del entrenamiento que empiezan el 15 de junio (`tablas/semanal_01_valores_reales.csv`). La primera no tiene historia previa para el nivel regional de los hubs, por lo que sus métricas de hub quedan vacías y no entran en el rango (10 semanas para esas métricas).
- **Réplicas:** 40 réplicas de 30 días y, de cada una, 3 semanas que empiezan en lunes (120 semanas; `tablas/semanal_02_valores_replicas.csv`). Las 3 semanas de una réplica comparten parámetros de escenario, de modo que no son independientes entre sí.
- **Diferencias frente a la comprobación de 30 días:** se excluye la pendiente (7 días no la identifican) y la memoria por lane exige 4 días con cargas (en 30 días son 8), con un parámetro opcional en `metricas.lane_memoria` y `fidelidad.medir_replica`.
- **Regla:** la misma A y B, con las 11 semanas reales como rango. Resultado en `tablas/semanal_03_fidelidad.csv` (`python fidelidad_semanal.py evaluar`).

Pasan **31 de 34** filas del núcleo. No pasan 3:

| Métrica | Mediana de las réplicas | Rango de las semanas reales |
|---|---|---|
| Memoria de un día de las cargas del hub, global | 0,183 | 0,291 – 0,383 |
| Autocorrelación de las cargas del hub a 3 días | −0,350 | −0,614 – −0,370 |
| Memoria de un día por lane en cargas, todas las lanes | 0,068 | 0,081 – 0,181 |

A escala de una semana la memoria de las **cargas** del generador es más baja que la real, tanto en hubs como en lanes. La memoria de la tarifa, la presencia y la forma pasan. En las semanas reales la memoria de las cargas de los hubs es muy estable (0,29 a 0,38, desviación 0,03), mientras que en las réplicas varía mucho más (0,07 a 0,31, desviación 0,08). La razón mediana entre la dispersión de las réplicas y la de las semanas reales, sobre las métricas del núcleo, es 0,52; en esta métrica es 2,6.

La memoria real de las cargas del hub (global, ventanas que empiezan el 29 de junio y avanzan de 7 en 7 días) sube con el largo de la ventana: 0,34 a 7 días, 0,38 a 10, 0,49 a 14, 0,55 a 21, 0,56 a 30, 0,62 a 45 y 0,66 a 60. El generador se fija a 30 días. Separando el residuo en la parte común de la región y la parte propia de cada hub, la diferencia a 7 días está en las dos partes.

## Piezas del generador que no están en el informe

El informe pide 9 componentes (sección 11). El generador tiene además tres piezas ajustadas contra las ventanas:

| Pieza | Para qué | Efecto medido al quitarla (20 réplicas, sin reajustar el resto) |
|---|---|---|
| Escala de la desviación de la lane por tamaño (`ajustes.csv`) | Iguala la desviación del residuo de la lane en pequeñas, medianas y grandes | Neutra en las métricas medidas |
| Escala por hub (`hub_escala.csv`) | Iguala la desviación del residuo de cada hub | Mueve más de media desviación a 31 métricas |
| Correlación por (misma región, banda de distancia) (`dependencia_bandas.csv`) | Fija la correlación entre hubs en cada banda | Solo importa en la tarifa |

Que el núcleo no distinga la escala por hub o por tamaño no significa que sobren: afectan sobre todo al reparto de la varianza y a la desviación de la lane, que el núcleo mide poco.

## Configuración alterna tipo septiembre-octubre (solo para evaluar una política)

El generador se ajusta con entrenamiento y esa es la distribución con la que se entrena el DRL. Septiembre y octubre están fuera de ese rango, así que existe una segunda configuración, `codigo/regimen_sep_oct.py`, para **evaluar** una política ya entrenada en un mercado de otro régimen. No es un segundo mercado para entrenar ni una predicción: es una prueba de robustez.

**Qué cambia.** Solo lo que el generador deja mover con sus parámetros y que septiembre y octubre sacan del rango. Los valores están en `insumos_generador/regimen_sep_oct.csv` y se aplican en memoria con `aplicar(g)`; los archivos del generador y sus insumos no se modifican.

| Parámetro | Entrenamiento | Alterna |
|---|---|---|
| Nivel del volumen (log respecto al promedio del entrenamiento) | −0,04 a 0,23 (rango sorteado) | −0,254 |
| Nivel de la tarifa (log) | −0,03 a 0,05 | 0,033 |
| Memoria de un día del hub en la tarifa, por región | φ por región de `phi_hub.csv` | Midwest 0,81, Northeast 0,90 (tope), Southeast 0,49, Southwest 0,64, West 0,70 |
| Memoria de la parte propia de la lane en la tarifa | extremos de `phi_propia.csv` (sorteo) | 0,456 fija |
| Correlación latente entre hubs, 22 celdas (misma región o no, banda de distancia) en cargas y tarifa | `dependencia_bandas.csv` | ajustada a las métricas 7 de septiembre-octubre |

El objetivo de cada parámetro es el promedio de septiembre y octubre. El ajuste es en lazo cerrado, con 10 semillas por ronda y las mismas reglas de actualización de `calibrar_generador.py` y `calibrar_dependencia.py`. El volumen simulado queda en 12,4 millones en 30 días (8 semillas, suma de cargas de los hubs), frente a 13,2 y 12,3 millones reales. No se sortean `u_tarifa`, `u_cargas` ni `u_nivel` en esta configuración.

**Resultado** (40 réplicas, semillas 4000 a 4039; `python regimen_sep_oct.py replicas 4000 4039` y `evaluar`; salida en `tablas/regimen_01_sep_oct.csv`). Regla: la mediana de las réplicas cae entre el menor y el mayor de los valores de septiembre y octubre, con la tolerancia de siempre (1 % de la magnitud más 0,003).

- Núcleo de 34: **14 de 34** métricas coinciden con septiembre-octubre con la configuración alterna, frente a **8 de 34** con la base.
- Mejoran por la configuración: memoria de la tarifa del hub, autocorrelación de cargas a 2 días, correlación de cargas entre hubs en 500-1.000 y más de 2.000, correlación de tarifa a 500-1.000, y memoria de la tarifa de la lane (las dos filas).
- Dos filas más pasan en la alterna sin que la configuración las mueva: memoria propia de la lane en cargas (0,334 frente a 0,340 de la base) y su reparto de varianza (75,9 % frente a 76,1 %); el límite superior de septiembre-octubre queda a 0,001 y 0,04 puntos de la base.
- Se pierden 3 que la base cumple: factor semanal del domingo (0,540 frente a 0,512 y 0,454) y los cuantiles q3 y p90 de la forma de la tarifa (7,55 % y 16,5 %, cuando septiembre-octubre dan 8,2 a 9,0 % y 17,5 a 19,2 %). La forma de la tarifa se corre al subir la memoria y mover el nivel, y no se reajusta.
- No coinciden (20 de 34): ida y vuelta (cociente y varianza de la pareja), elasticidad a la distancia, desbalance, forma de la tarifa (mínimo, q1, máximo, media, q3, p90), S3, presencia (si no tuvo ayer, lunes, domingo), reparto de la varianza de la tarifa, memoria de la lane en cargas (todas las lanes), factor semanal del domingo.
- Dos metas del ajuste no se alcanzan por una restricción del generador: la correlación de cargas a menos de 250 km queda en 0,750 (0,766 y 0,764 reales; la celda llega al tope de 0,97) y la correlación de tarifa a más de 2.000 km en 0,041 (reales −0,006 y −0,021): la correlación latente no puede ser negativa.

**Límites.**
- Es un ajuste dentro de la muestra: la configuración se fijó con esos dos meses y se evalúa contra ellos. Mide si el ajuste cumplió, no si predice. Octubre además no es virgen.
- Con 34 métricas y solo dos meses, 14 de 34 no demuestra que sea «el régimen real»: demuestra que mueve en la dirección documentada las métricas elegidas (memoria de la tarifa, correlación entre hubs, volumen).
- Lo que depende de los niveles por lane (ida y vuelta, elasticidad, desbalance) y del reparto de varianza no se movió, de modo que ese lado de septiembre-octubre no se representa.
- Uso previsto: correr el DRL y las líneas base en ambas configuraciones. Si el desempeño relativo se mantiene, el resultado es robusto a este cambio de régimen; si no, esa es información para decidir si se amplía el sorteo de escenarios.

## Limitaciones conocidas

- **Métricas medidas que el núcleo no puntúa y no pasan (regla A, 40 réplicas).** Memoria del LTR del hub (0,044 frente a 0,115 – 0,179; el LTR del generador es el nivel del hub más ruido independiente, porque el informe no encuentra evidencia para modelar su memoria), memoria de la tarifa del hub en Southeast (0,578 frente a 0,590 de mínimo), correlación media dentro de la región en tarifa (0,288 frente a 0,300), correlación en tarifa misma región 250-500 (0,316 frente a 0,351), memoria por lane en cargas en pequeñas (0,352 frente a 0,231 – 0,297), medianas (0,392 frente a 0,324 – 0,382) y Southwest (0,455 frente a 0,329 – 0,436), y reparto de la varianza en cargas del hub de origen (15,6 % frente a 13,5 – 14,8 %).
- **Cambio de régimen de septiembre y octubre.** La memoria de la tarifa baja por debajo del rango del entrenamiento, la correlación entre hubs en cargas sube, la tarifa pierde correlación a larga distancia y el volumen cae. El generador con parámetros de entrenamiento no las cubre; la configuración alterna cubre parte.
- **Memoria de la tarifa del hub en Northeast y Midwest.** El φ de la tarifa se limita a 0,90 (`PHI_T_MAX` en `calibrar_generador.py`); por encima, la memoria medida baja en lugar de subir. En el escenario típico Northeast mide 0,529 frente al objetivo 0,585, dentro del rango de las ventanas (0,479 – 0,748). El error máximo de este ajuste es 0,056.
- **Southeast en la evaluación sorteada.** Al sortear nivel y `u`, la memoria de la tarifa del hub baja unas 0,04 respecto al escenario típico en el que se ajusta, y queda por debajo de la ventana mínima (0,578 frente a 0,590).
- **Memoria de la lane en cargas (pequeñas, medianas, Southwest).** Queda por encima de las ventanas. Causa probable, sin comprobar: las lanes pequeñas reales tienen un ruido de conteo tipo Poisson que el modelo lognormal con redondeo no reproduce. Una capa Poisson o binomial negativa sobre el nivel es la mejora estructural más clara y no está hecha.
- **Volumen.** Con 8 semillas, el total de cargas en 30 días es 19,0 millones (16,5 – 23,2) frente a 18,1 millones de media en las ventanas (15,5 – 19,1), cerca de 6 % por encima en promedio. El rango de las réplicas excede al de las ventanas por arriba porque el cambio de nivel se sortea de forma uniforme entre el mínimo y el máximo observados y se suma al ruido propio. El p99 de cargas por lane-día no está medido.
- **Escala semanal.** A escala de 7 días la memoria de las cargas queda por debajo de la real (sección «Fidelidad en ventanas de 7 días»). El generador usa un único patrón semanal para todos los hubs, y el nivel de las regiones Southwest, Southeast y West varía entre ventanas mucho más en el real que en el generador (Northeast y Midwest coinciden). La causa de la brecha semanal no está resuelta.
- **Ventanas.** Son 7, solapadas en gran parte (avance de 7 días con 30 de largo), por lo que el rango es una estimación gruesa de la variación real y las referencias dentro de él no son independientes. Los extremos de `u` y el rango del nivel salen de solo 7 valores.
- La aceptación del agente (curva logística en el LTR) es un supuesto del DRL, no un dato de este análisis.
