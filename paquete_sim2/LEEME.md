# Simulador corregido (sim2): corridas a 150 y 200 hubs

Paquete preparado el 15 de diciembre de 2026 sobre el commit `fb5884d` del repositorio de la tesis.

## 1. Para qué es

Los indicadores operativos del simulador de la tesis no se parecen a los de un camión refrigerado real: casi no hay millas vacías (2 a 4 %), cada carga solo consume 4 horas fijas y el ciclo dura 77 horas con días de mercado de 14 horas. Este paquete vuelve esos supuestos parámetros, los calibra contra referencias de la industria y deja listas las corridas del DRL contra la programación dinámica (DP) a 150 y 200 hubs.

El paquete se probó de punta a punta desde un clon limpio del commit: parche, indicadores a 20 hubs, entrenamiento corto a 20 y a 50 hubs (con transfer y ahorro de memoria), evaluación, armado de la red de 200, la fase de prueba del plan y el empaque de resultados.

Los datos tienen 194 hubs. La red de 200 se arma con `hacer_200.py`, que agrega 6 hubs gemelos: copias de los 6 hubs con más cargas salientes. Cada gemelo queda a 50 millas de su original (la distancia de la diagonal), con las mismas distancias al resto de la red y el mismo mercado diario; el generador sortea cada lane por separado, así que sus tableros simulados no son idénticos. Esto hay que decirlo en el paper. Los tamaños hasta 150 usan los datos originales; solo la corrida de 200 usa la copia ampliada.

Sin ninguna variable `SIM_*` definida, el código parchado se comporta igual que el de la tesis. Verificado a 20 hubs con la política de la DP: 3.0 cargas por ciclo y 4 % de millas vacías, como en los resultados entregados.

## 2. Qué cambia y por qué

| Parámetro | Variable | Tesis | sim2 | Sustento |
|---|---|---|---|---|
| Duración del ciclo | `SIM_DURACION_H`, `SIM_TOLERANCIA` | 77 h (70 h más 10 %) | 134 h | Una semana de 168 h menos el reinicio de 34 h. `duration.csv` es exactamente 4 h + millas / 27.9 mph, es decir tiempo de reloj con descansos incluidos, así que el límite debe ser de reloj y no las 70 horas de servicio |
| Día de mercado | `SIM_HORAS_DIA` | 14 h | 24 h | Con tiempos de reloj, el tablero cambia cada 24 h. El valor 14 estaba escrito a mano en la DP, los baselines y las features; ahora todos leen `config.HORAS_DIA_MERCADO` |
| Horas fijas por tramo | `SIM_HORAS_TRAMO` | 4 h | 16 h | Tiempo por carga que no es manejo cargado: cargue y descargue con sus esperas, espera de despacho y acceso vacío a la recogida. En los datos operativos de un transportista refrigerado (GPS y despacho) suma cerca de 16 h por carga. Para el paper falta fijar la cita pública |
| Millas vacías de acceso por carga | `SIM_DEADHEAD_MI` | 0 | 65 | Calibrado para que las millas vacías queden cerca del 16.5 % que reporta ATRI (2026, datos de 2025, sin tanqueros). Su costo se descuenta de la tarifa de la lane: tarifa neta = tarifa menos costo por milla × 65 / distancia |
| Costo por milla sin diésel | `SIM_COSTO_MILLA` | 1.73 | 1.854 | ATRI, An Analysis of the Operational Costs of Trucking, actualización 2026 (datos de 2025) |
| Aceptación de la cotización | `SIM_A0` | a0 = -1.1 | sin cambio | Sigue siendo un supuesto. La DP y el DRL reciben los mismos parámetros de aceptación |
| Memoria del mercado | `REGIMEN_K`, `REGIMEN_P` | no existe | K = 0, 1.5 y 3, P = 0.8 | Cada hub tiene un régimen oculto (bajo, normal, alto) que persiste de un día al siguiente con probabilidad P. K = 0 es el mercado de la tesis; K = 1.5 reproduce la persistencia medida en los datos; K = 3 es el caso de memoria fuerte |

Los valores están en `sim2.env`. Todo el parche está en `sim2.patch`.

## 3. Indicadores que reproduce (política de la DP, 300 escenarios de octubre)

| Indicador | Referencia de la industria | Tesis, 20 hubs | sim2, 20 | sim2, 50 | sim2, 100 | sim2, 150 |
|---|---|---|---|---|---|---|
| Cargas por semana | 2 a 5, típico 3.5 | 3.0 en 69 h | 3.06 | 3.67 | 3.79 | 3.73 |
| Millas vacías | 12 a 20 % (ATRI 16.5 %) | 4.0 % | 13.2 % | 15.4 % | 15.4 % | 16.1 % |
| Tramo cargado medio (millas) | 366 a 807, mediana 555 | 442 | 535 | 424 | 416 | 428 |
| Millas por ciclo | 2,500 a 2,900 por semana de 168 h | 1,382 en 69 h | 1,885 | 1,839 | 1,866 | 1,900 |
| Margen por ciclo (USD) | cerca de 300 por día | 2,440 | 2,235 | 2,795 | 3,491 | 3,779 |

Las tablas de la DP para estos indicadores usan 300 sorteos a 20 y 50 hubs, 200 a 100 hubs y 150 a 150 hubs.

Falta el indicador a 200 hubs: en una GPU de 8 GB la tabla de la DP se calculó, pero el sorteo de los 300 escenarios no cupo en memoria. Se obtiene con `bash correr.sh indicadores 200 GPU` (paso 5.2) y debe quedar dentro de los rangos de la primera columna.

Limitación conocida: las millas por ciclo quedan por debajo de las reales porque el ciclo es de 134 h y no de 168 h.

## 4. Instalación

```bash
git clone <repositorio de la tesis> repo_sim2 && cd repo_sim2
git checkout fb5884d
git apply ../paquete_sim2/sim2.patch
cd .. && cp -a repo_sim2 repo_sim2_200 && python paquete_sim2/hacer_200.py repo_sim2_200     # red de 200 hubs, en una copia
```

El parche incluye, además del simulador corregido: el mercado con regímenes, la DP para un rango de casas (`DP_CASAS`), la DP con régimen fijo, `UPDATES_OVERRIDE` y el ahorro de memoria del entrenamiento (`ROLLOUT_TANDAS`, `PPO_MICRO`, `CRITICO_DIV`, `TRANS_CPU`), que da el mismo gradiente en trozos más pequeños.

## 5. Qué correr

En todos los comandos, `REPO` es la ruta del repositorio parchado y `REPO200` la de la copia ampliada a 200 hubs. Antes de cualquier comando hay que activar el entorno de Python del proyecto. Todo se lanza desde la carpeta `paquete_sim2`.

No hay que cambiar `sim2.env` ni ningún parámetro: los resultados de todos los tamaños se consolidan en una sola figura y tienen que ser comparables entre sí.

### 5.1 Prueba de instalación (unos 15 minutos)

```bash
REPO=/ruta/repo_sim2 REPO200=/ruta/repo_sim2_200 GPUS="0" FASES=p bash plan_corridas.sh
tail plan.log
```

Entrena unas pocas actualizaciones a 20 y 50 hubs y evalúa a 20. Si `plan.log` termina con "FASE p terminada" y sin líneas FALLO, la instalación está bien. Después hay que borrar lo de la prueba, antes de copiar los checkpoints del paso 5.3: `rm -rf corridas hecho plan.log *.jsonl *.npz *.npy *.log`.

### 5.2 Indicadores a 150 y 200 hubs

```bash
REPO=/ruta/repo_sim2 bash correr.sh indicadores 150 0
REPO=/ruta/repo_sim2 REPO200=/ruta/repo_sim2_200 bash correr.sh indicadores 200 0
```

En una GPU de 8 GB la tabla de la DP para los indicadores tardó 36 minutos a 150 hubs y cerca de dos horas a 200. El resultado queda en `kpi_sim.jsonl`.

### 5.3 Checkpoints de 100 hubs

Van aparte, en una carpeta `corridas/` ya armada (K = 3 y K = 1.5, semillas 42 y 7, régimen de 120 h). Se copia esa carpeta `corridas/` dentro de `paquete_sim2/`. Las fases 1 y 2 parten de ellos.

### 5.4 Plan completo

```bash
REPO=/ruta/repo_sim2 REPO200=/ruta/repo_sim2_200 GPUS="0 1" nohup bash plan_corridas.sh > /dev/null 2>&1 &
```

`GPUS` son los índices de las GPU disponibles; el plan corre una cadena de entrenamiento por GPU a la vez. Son varios días de cómputo. Se puede cortar y volver a lanzar con el mismo comando: lo terminado no se repite. El avance queda en `plan.log`.

| Fase | Qué corre | Para qué |
|---|---|---|
| 1 | K = 3, régimen de 120 h, semillas 42 y 7: 150 y 200 hubs | Extiende a 150 y 200 lo medido hasta 100 hubs con memoria fuerte |
| 2 | K = 1.5, régimen de 120 h, semillas 42 y 7: 150 y 200 hubs | Lo mismo con la persistencia medida en los datos |
| 3 | Régimen de 240 h (P = 0.9), K = 3 y 1.5: cadena completa de 20 a 200 hubs | Curva de ventaja contra la persistencia |
| 4 | Régimen de 48 h (P = 0.5), K = 3 y 1.5: cadena completa | Curva de ventaja contra la persistencia |
| 5 | K = 0, cadena de 20 a 150 hubs | Control: sin memoria el DRL no debería superar a la DP |
| 6 | K = 3, régimen de 120 h, semillas 1, 2 y 3: cadena completa | Llegar a cinco semillas |
| 7 | K = 1.5, régimen de 120 h, semillas 1, 2 y 3: cadena completa | Llegar a cinco semillas |
| 8 | Régimen de 69 h (P = 0.65), K = 3 y 1.5: cadena completa | Un punto más de la curva de persistencia |

Cada fase entrena y después evalúa, en los mismos escenarios de prueba (salida en octubre):

1. DRL contra la DP de promedios, en 1,000 escenarios.
2. DRL contra la DP con régimen estimado, en los primeros 300 escenarios, con la tabla del día y con un día de atraso. Es la DP con estado ampliado: estima el régimen de cada hub con el tablero del día de salida y recalcula su tabla.

En las cadenas completas se evalúan 100, 150 y 200 hubs; 20 y 50 solo se entrenan: son el punto de partida de la cadena.

Memoria y tiempo, medidos en una GPU de 8 GB con el ahorro de memoria activado: 20 hubs entrena en media hora; 50 hubs tardó entre 5 y 6.5 horas; 100 hubs entre 19 y 24 horas, usando cerca de 3 GB. A 150 hubs no está medido. A 194 hubs el sorteo de escenarios no cupo en 8 GB; se estima que para 200 hace falta una GPU de 24 GB o más. La DP con régimen calcula una tabla por escenario: cada tabla tardó unos 13 segundos a 20 hubs, 17 a 50 y entre 61 y 68 a 100.

Disco: cada corrida vive en su propia copia del repositorio (cerca de 1.6 GB). El plan completo son unas 80 corridas, es decir unos 130 GB.

Si una corrida falla, `plan.log` deja una línea FALLO con el nombre del log. El plan sigue con lo demás; hay que enviarnos ese log.

### 5.5 Comandos sueltos

`correr.sh` permite lanzar una sola corrida (`entrena`, `evalua`, `indicadores`); su encabezado explica los argumentos. El plan lo usa por dentro.

## 6. Qué enviar de vuelta

No hay que hacer tablas ni gráficas ni consolidar nada: con los archivos crudos se arma acá la figura de todos los tamaños.

Al terminar cada fase, y en cualquier momento en que pidamos un avance:

```bash
bash empacar_resultados.sh               # resultados_<fecha>.tar.gz, liviano: se envía por correo
bash empacar_resultados.sh checkpoints   # además checkpoints_<fecha>.tar, pesado: se comparte por Drive
```

Los checkpoints se envían al terminar la fase 2 y al terminar todo el plan.

El archivo de resultados lleva:

| Archivo | Qué es |
|---|---|
| `eval_reg2.jsonl` | Una línea por caso: DRL contra la DP de promedios, con diferencia pareada, intervalo de 95 % y desviación |
| `eval_dpreg2.jsonl` | Una línea por caso y atraso: DRL contra la DP con régimen estimado |
| `margenes_*.npz` y `dpreg_*.npy` | Márgenes por escenario de cada método, para rehacer cualquier comparación |
| `kpi_sim.jsonl` | Indicadores operativos |
| `plan.log`, `entrena_*.log`, `eval_*.log` | Bitácoras completas |
| `corridas/<caso>/` | Tiempo y curvas de entrenamiento de cada corrida |
| `maquina.txt` | GPU, versión de torch, parámetros y huellas de los scripts usados |

Además, en el correo de cada entrega: qué fases quedaron completas, cuáles fallaron y cuánto tardó cada una.

El criterio acordado para dar una diferencia por concluyente es una tolerancia de 150 USD por ciclo. El número de escenarios necesario es (1.96 × sd_dif / 150)²; si los 300 de la DP con régimen no alcanzan, lo ampliamos después con `M150` y `M200`.

## 7. Cómo responde esto a los comentarios de Juan Carlos Vélez

| Comentario | Cómo queda cubierto | Qué falta |
|---|---|---|
| 1. Exploración y varianza | La entropía ya se recoce de un valor inicial a uno final y sus coeficientes, la tasa de aprendizaje, el clip y λ salen de la búsqueda con Optuna. La evaluación es con política greedy. Se reportan diferencias pareadas con intervalo de 95 % | Llegar a cinco semillas por caso (fases 6 y 7 del plan) |
| 2. Entorno con memoria | `REGIMEN_K` y `REGIMEN_P` son el parámetro de persistencia; K = 0 recupera el simulador sin memoria. La DP con estado ampliado es `eval_dpreg2.py` | La curva de ventaja contra la persistencia (fases 3, 4 y 8 del plan) y la inspección de los pesos de atención |
| 3. Comparación equitativa | La DP y el DRL reciben los mismos parámetros de aceptación (a0, b, γ) como creencia; ninguno los estima | Decidir si ambos deben estimarlos de los datos |
| 4. Agentes por hub | No está en este paquete | Piloto a 20 hubs, después de cerrar el punto 2 |

Para el paper hay que reportar la tabla de la sección 2 completa, con su fuente, y la tabla de indicadores de la sección 3 para cada tamaño.
