# Estudio de exploración del agente (20 nodos)

Diseño corto. Fecha: 2026-12-09.

## Para qué

El tutor pide un estudio de cómo explora y aprende el agente. El código ya tiene annealing de entropía,
crítico, término self-critical y evaluación greedy, pero la evolución de la exploración solo queda dibujada en un
PNG y no hay ninguna comparación que muestre su efecto.

**Se logra si** se puede mostrar con datos: cuándo deja de explorar el agente, hacia qué decisiones se concentra
y qué cambia en el aprendizaje con más o menos exploración.

**No se busca:** mejorar el margen del modelo, cambiar los hiperparámetros del modelo que se reporta, ni estudiar
batch o crítico.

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

**Ampliación (2026-12-09):** se agregan la tasa de aprendizaje, una segunda semilla, el largo de las rutas y la
figura de cómo aprende.

## Corridas

Cinco configuraciones; cada una cambia una sola cosa respecto de `expl_actual` (`config.py`). Entropía: coeficiente
al inicio → al final, con el decaimiento lineal que ya existe. Los valores del annealing fuerte son una propuesta.

| Configuración | Entropía destino | Entropía precio | PPO_LR |
|---|---|---|---|
| `expl_actual` | 0,013954 → 0,011705 | 0,071296 → 0,030753 | 0,000279 |
| `expl_sin_entropia` | 0 → 0 | 0 → 0 | 0,000279 |
| `expl_annealing_fuerte` | 0,05 → 0,001 | 0,15 → 0,005 | 0,000279 |
| `expl_lr_bajo` | como actual | como actual | 0,000093 (un tercio) |
| `expl_lr_alto` | como actual | como actual | 0,000837 (el triple) |

20 nodos, precio aprendido, 2000 updates, semillas 42 y 43 (`SEED`; los escenarios de entrenamiento no cambian):
10 entrenamientos, 5 por GPU, cada GPU con una semilla. El triple de la tasa de aprendizaje está fuera del rango que
buscó Optuna (hasta 0,0005) y puede ser inestable.

**Obligatorio:** cada corrida lleva su `BRAZO` (`<configuración>_s<semilla>`). Sin `BRAZO`, `main.py` borra los
resultados anteriores.

**50 nodos:** lo de 20 es preliminar. Después de la búsqueda con Optuna en una red más grande, el estudio se repite a
50 nodos desde cero (sin heredar pesos) con los parámetros nuevos.

## Qué se registra en cada update

Guardado como CSV en la carpeta de resultados de la corrida:

1. Entropía de destino y de precio.
2. Número de destinos válidos por decisión, para distinguir "ya se decidió" de "había pocas opciones".
3. Porcentaje de acciones muestreadas distintas de la más probable en ese mismo estado.
4. Distribución de los niveles de precio cotizados.
5. Largo de las rutas (tramos por ciclo) y tasa de llegadas fuera de tiempo.

Registrar no cambia el entrenamiento.

## Qué se entrega

Para cada comparación (entropía y tasa de aprendizaje), con la media de las dos semillas y la franja entre ambas:

- Figura de cómo explora: medidas 1 a 4.
- Figura de cómo aprende: margen en validación (septiembre), aceptación, rechazos, tramos por ciclo, varianza
  explicada del crítico y KL.
- Tabla: margen en validación y en prueba (octubre) por configuración y por semilla. Prueba solo se reporta.

También se corrigió el gráfico "Avg Reward per Update", que mezclaba recompensa dividida por 100 con margen en USD.

## Limitaciones que se declaran

- Dos semillas: muestran si una diferencia se repite, pero no alcanzan para una prueba estadística entre
  configuraciones.
- Solo 20 nodos: en redes más grandes la exploración puede comportarse distinto.
- El minibatch y el crítico no se varían.
