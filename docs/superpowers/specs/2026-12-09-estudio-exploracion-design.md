# Estudio de exploración del agente (20 nodos)

Diseño corto. Fecha: 2026-12-09.

## Para qué

El tutor pide un estudio de cómo explora y aprende el agente. El código ya tiene annealing de entropía,
crítico, término self-critical y evaluación greedy, pero la evolución de la exploración solo queda dibujada en un
PNG y no hay ninguna comparación que muestre su efecto.

**Se logra si** se puede mostrar con datos: cuándo deja de explorar el agente, hacia qué decisiones se concentra
y qué cambia en el aprendizaje con más o menos exploración.

**No se busca:** mejorar el margen del modelo, cambiar los hiperparámetros del modelo que se reporta, ni estudiar
tasa de aprendizaje, batch o crítico.

**Sería un fracaso** sacar conclusiones de diferencias pequeñas con una sola semilla, o perder resultados que ya
existen.

## Opciones consideradas

| Opción | A favor | En contra |
|---|---|---|
| A. Solo analizar lo que ya existe | Sin reentrenar | Optuna movió 9 parámetros a la vez: no aísla la entropía |
| B. Ablación dirigida | Aísla el efecto de cada cambio | Cuesta GPU |
| C. Nueva búsqueda con Optuna | Puede hallar mejores valores | No explica cómo explora |

**Elegida: B, reducida a la entropía** (3 configuraciones en vez de 9, 1 semilla), porque basta para la pregunta
sobre cómo explora y aprende.

## Corridas

Coeficiente de entropía al inicio → al final, con el decaimiento lineal que ya existe. Todo lo demás igual que en
`config.py`. Los valores del annealing fuerte son una propuesta.

| Corrida (BRAZO) | Destino | Precio |
|---|---|---|
| `expl_sin_entropia` | 0 → 0 | 0 → 0 |
| `expl_actual` | 0,013954 → 0,011705 | 0,071296 → 0,030753 |
| `expl_annealing_fuerte` | 0,05 → 0,001 | 0,15 → 0,005 |

20 nodos, precio aprendido, 2000 updates, semilla 42. Unos 10 minutos cada una en una RTX 5090; en T4, más (medirlo
con `medir_rendimiento.py`).

**Obligatorio:** cada corrida lleva su `BRAZO`. Sin `BRAZO`, `main.py` borra los resultados anteriores
(`main.py:786`).

**50 nodos:** lo de 20 es preliminar. Después de la búsqueda con Optuna en una red más grande, el estudio se repite a
50 nodos desde cero (sin heredar pesos) con los parámetros nuevos.

## Qué se registra en cada update

Destino y precio por separado, guardado como CSV en la carpeta de resultados de la corrida:

1. Entropía (ya se calcula).
2. Número de destinos válidos por decisión, para distinguir "ya se decidió" de "había pocas opciones".
3. Porcentaje de acciones muestreadas distintas de la más probable en ese mismo estado.
4. Distribución de los niveles de precio cotizados.

Registrar no debe cambiar el entrenamiento: con la misma semilla, la política resultante es la misma que sin
registro, dentro de la variación propia de la GPU.

## Qué se entrega

- Figura: las cuatro medidas a lo largo del entrenamiento, las tres corridas superpuestas.
- Figura: margen greedy en validación (septiembre) a lo largo del entrenamiento.
- Tabla: margen greedy en validación y en prueba (octubre) por corrida. Prueba solo se reporta; no se usa para
  elegir nada.
- Corrección del gráfico "Avg Reward per Update", que hoy mezcla recompensa dividida por 100 con margen en USD
  (agregado propuesto).

## Limitaciones que se declaran

- Una semilla: las diferencias de margen del orden de 100–150 USD no se distinguen del azar.
- Solo 20 nodos: en redes más grandes la exploración puede comportarse distinto.
- El minibatch no se varió.

## Queda a criterio de quien implemente

Cómo pasar los coeficientes a cada corrida, cómo calcular las medidas 2–4 (en el rollout normal y en el de CUDA
graphs) y el script que arma las figuras. Las corridas en GPU no se lanzan sin permiso.
