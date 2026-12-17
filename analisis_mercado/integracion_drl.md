# Integración del generador de mercado con el DRL

Este documento es el encargo para quien modifique el repo del DRL (la raíz de `Tesis_Angie_Perez`, fuera de `analisis_mercado/`). El generador ya entrega los escenarios en el formato del DRL; falta que el DRL los lea.

## Lo que ya existe (en `analisis_mercado/codigo/escenarios_drl.py`)

```python
from escenarios_drl import FuenteEscenarios
fuente = FuenteEscenarios(nodos=hub_ids, regimen="entrenamiento")   # o "alterna"
e = fuente.escenario(semilla)
```

- `nodos`: los `hub_id` de los N nodos del DRL, **en el mismo orden que las posiciones del DRL** (`problem_data.orden_hubs` da el hub_id de cada posición). Cada nodo debe tener al menos una lane saliente hacia otro nodo; si no, lanza `ValueError` (igual que `indice_observado`).
- `regimen="entrenamiento"` es el mercado en el que se entrena y se evalúa en condiciones normales; `"alterna"` es el tipo septiembre-octubre y se usa solo para evaluar una política ya entrenada.
- Cada llamada devuelve un escenario de 30 días (cerca de 0,8 s) con los arreglos `loads (30, N, N) int32`, `cuant (30, N, N, 6) float32` en el orden `[min, q1, q2, q3, p90, max]` y ya ordenado, `ltr (30, N) float64`, `indice (30, N) float64`, `dow (30,) int64` (lunes = 0) y `dia0` (día de salida del episodio dentro del bloque, de 0 a 24), más los parámetros sorteados.
- La semilla fija todo: parámetros del escenario, día de la semana en que empieza el bloque (uniforme en los 7) y `dia0` (uniforme), de modo que el día de la semana de la salida es uniforme. La misma semilla da los mismos sorteos en las dos configuraciones; sirve para comparar por pares.
- **Semillas separadas para no memorizar.** Una semilla fija todo el escenario, así que los rangos de semillas definen qué escenarios ve el DRL: entrenamiento 1 a 5.000, validación desde 100.001 y prueba desde 200.001 (ajustar el tamaño al número de episodios de entrenamiento: cada escenario se repite unas E/K veces, con E episodios y K escenarios). Ningún escenario de validación o prueba se usa para entrenar, y si el desempeño en validación queda muy por debajo del de entrenamiento hay que ampliar el banco o generar escenarios nuevos durante el entrenamiento. La evaluación final con los días reales de septiembre y octubre (modo `"datos"`) es la prueba de que el DRL no solo aprendió el generador.
- Banco generado de antemano (reanudable, se detiene a los 150 s y se vuelve a llamar): `python escenarios_drl.py banco --n 5000 --semilla0 1 --regimen entrenamiento --nodos <hub_ids separados por coma o archivo con uno por línea> --salida banco_entrenamiento.npz`. Guarda los arreglos apilados en la primera dimensión más `nodos`, `regimen` y los sorteos. Tamaño aproximado por escenario: `30 · N² · 6 · 4` bytes en `cuant` (por ejemplo, 1,8 MB con N = 50).

## Lo que debe hacer el DRL

1. **Un `Escenarios` por episodio desde el generador.** `market_process.Escenarios` pide `loads (B, D, N, N)`, `ltr (B, D, N)`, `cuant (B, D, N, N, 6)`, `clave (B, 2)` y `dia0 (B,)`, con `D = MARKET_DIAS_EPISODIO` (6 días con 77 h). Para el episodio `b`, tomar del escenario los días `dia0 … dia0 + D − 1` y pasarlos a tensores en el dispositivo. `clave` (el uniforme de los competidores) se sortea aparte, como hoy.
2. **Todo lo que hoy el entorno lee por día absoluto** (`MarketProcess.tensores()`) tiene que leerse del escenario cuando la fuente es el generador: `indice (D, N)`, `dow (D,)`, y lo que dependa de los días reales (`cuant`, `ltr`, `cargas_hub`, `m_carg`). El generador entrega `indice` y `dow`; el resto sale de `loads`, `cuant` y `ltr` del escenario. El día absoluto del episodio deja de tener sentido: lo que cuenta es el día dentro del escenario.
3. **Mantener los dos modos.** Un parámetro (por ejemplo `fuente_mercado = "datos" | "generador"` y `regimen = "entrenamiento" | "alterna"`) que no cambie nada cuando es `"datos"`, para poder reproducir los resultados actuales.
4. **Líneas base.** Las políticas que usan el escenario real (los que cotizan sobre el mismo `Escenarios`) no necesitan cambios. Las que usan tablas construidas con los días reales de entrenamiento (`estadisticas_dow`, `sortear_cargas`, la media de cargas por lane y día de la semana) deben construirlas desde el mismo generador (por ejemplo, promediando un banco), o se les estaría dando conocimiento de otro mercado. Decidir cómo y dejarlo escrito.
5. **Pruebas** (en `tests/`): forma y tipo de los tensores; cuantiles ordenados; cargas no negativas; la misma semilla da el mismo escenario; con `"datos"` los resultados no cambian respecto a hoy; un paso de entrenamiento y una evaluación corren con `"generador"` en las dos configuraciones.

## Puntos que hay que verificar antes de dar el trabajo por bueno

- **LTR de referencia.** La aceptación usa `ubicacion_aceptacion_t(ltr, ltr_ref, a0, gamma)`. Comparar el LTR medio del generador con `ltr_ref` del mercado; si difieren, la probabilidad de aceptación cambia aunque el mercado esté bien generado. El LTR del generador es el nivel del hub más ruido independiente y no depende de las cargas de la red (el del DRL se escala con las cargas sorteadas).
- **Índice de mercado.** `indice` del generador usa la misma fórmula que `indice_observado` (desvío de la tarifa media de la lane respecto de su media, promediado por hub y centrado entre los nodos), con la media de cada lane tomada de una simulación de referencia del régimen de entrenamiento. Si el DRL usa además parámetros ajustados con datos reales (`rho`, `frac_var_lento`, `indice_std`), comprobar que su escala es compatible: en el generador la desviación típica del índice es cerca de 0,17 con 20 nodos.
- **Lanes sin cargas.** Donde no hay cargas, `cuant` toma el día más cercano con cargas del mismo bloque (0 si no hubo ninguno en los 30 días). Comprobar que ninguna parte del entorno cotiza con esos valores.
- **Volumen y número de lanes con cargas.** El escenario real y el generado deben dar volúmenes y lanes activas por día comparables en la red elegida. Con la configuración alterna el volumen es cerca de 26 % menor que con la de entrenamiento.
- **Qué no verifiqué.** Leí `market_process.py` (clase `Escenarios`, `tensores`, `sortear_escenarios`) y partes de `routing_env.py` y `problem_data.py`; no leí cómo construyen sus tablas las líneas base ni el código de entrenamiento.

## Cómo comparar al terminar

1. Entrenar con `regimen="entrenamiento"`.
2. Evaluar el DRL y las líneas base con las mismas semillas en `"entrenamiento"` y en `"alterna"`.
3. Mirar si el desempeño relativo (DRL frente a las líneas base) se mantiene. Si se mantiene, el resultado es robusto a este cambio de régimen; si no, esa diferencia indica si hay que ampliar el sorteo de escenarios.

La configuración alterna es una aproximación ajustada a septiembre y octubre, y esos dos meses están dentro de la muestra; su alcance y sus límites están en `metricas_fidelidad.md`.
