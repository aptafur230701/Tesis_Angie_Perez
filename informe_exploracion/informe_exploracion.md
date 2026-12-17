# Cómo explora y aprende el agente

Estudio de la entropía y de la tasa de aprendizaje en la red de 20 nodos, brazo de precio aprendido.

## 1. Resumen

La bonificación de entropía es necesaria para que el agente aprenda a fijar precios. Sin ella, el precio se concentra en un solo nivel durante los primeros cien updates y el margen en prueba baja de 2.376 a 2.095 USD por ciclo. Las rutas, en cambio, se aprenden igual de bien con o sin entropía.

La configuración actual ya usaba *annealing*, es decir, reducía gradualmente la exploración, antes de este estudio. Un *annealing* más fuerte, una tasa de aprendizaje tres veces menor y una tres veces mayor no mejoran la configuración actual de forma distinguible. Por eso se mantiene la configuración actual. Son resultados preliminares, obtenidos a 20 nodos y con dos semillas.

## 2. Qué se probó

La política del agente es una distribución de probabilidad sobre dos decisiones simultáneas: la ciudad de destino y el nivel de precio que se cotiza (nueve niveles, de p10 a p90). La entropía mide qué tan repartida está esa distribución, y su coeficiente en la función de pérdida controla cuánta exploración se fuerza durante el entrenamiento. El estudio buscó responder cómo explora el agente, cómo aprende y qué tan sensible es el resultado a ese coeficiente y a la tasa de aprendizaje.

Se llama *annealing* a reducir ese coeficiente poco a poco a lo largo del entrenamiento. Al principio, con un valor alto, el agente prueba muchas acciones; hacia el final, con un valor bajo, se concentra en las que mejor le han funcionado. La configuración actual ya lo aplicaba antes de este estudio. En el precio el *annealing* es claro, porque el coeficiente baja de 0,071 a 0,031, menos de la mitad. En el destino es casi un coeficiente fijo, porque solo baja de 0,0140 a 0,0117 (un 16 %). Por tanto, lo que se probó no es añadir *annealing*, sino hacerlo más fuerte: la variante `expl_annealing_fuerte` empieza más arriba y termina cerca de cero en las dos decisiones. No se probó un coeficiente completamente constante.

### 2.1 Configuraciones

Se entrenaron cinco configuraciones con dos semillas cada una (42 y 43), diez corridas en total. En cada configuración cambia un solo elemento respecto de la actual. Los coeficientes de entropía decaen linealmente y la tasa de aprendizaje sigue un decaimiento coseno hasta el 20 % de su valor inicial.

| Configuración | Entropía destino (inicio → fin) | Entropía precio (inicio → fin) | Tasa de aprendizaje inicial |
|---|---|---|---|
| `expl_actual` | 0,0140 → 0,0117 | 0,0713 → 0,0308 | 0,000279 |
| `expl_annealing_fuerte` | 0,050 → 0,001 | 0,150 → 0,005 | 0,000279 |
| `expl_sin_entropia` | 0 | 0 | 0,000279 |
| `expl_lr_bajo` | como la actual | como la actual | 0,000093 |
| `expl_lr_alto` | como la actual | como la actual | 0,000837 |

La tasa de aprendizaje del crítico cambia en la misma proporción que la del actor. Los valores de la configuración actual provienen de una búsqueda de hiperparámetros anterior con Optuna a 20 nodos.

### 2.2 Entrenamiento y evaluación

Cada corrida tuvo 2.000 updates de PPO con 700 episodios cada uno (1,4 millones de episodios) y tardó entre 52 y 81 minutos en una GPU T4 de Kaggle. Los escenarios de entrenamiento se generan con datos del 15 de junio al 31 de agosto y son los mismos para todas las corridas.

La evaluación usa la política *greedy*, es decir, la acción más probable. Durante el entrenamiento se midió el margen en 200 episodios fijos de septiembre y se conservó el mejor modelo. Ese modelo se evaluó después en 1.000 escenarios de octubre, que no se usaron para ninguna elección.

Además del margen se registraron, en cada update, la entropía de cada decisión, la proporción de acciones muestreadas que difieren de la más probable, los niveles de precio cotizados, la aceptación, los rechazos, la longitud de las rutas y la varianza explicada por el crítico.

## 3. Resultados

### 3.1 Margen en prueba

| Configuración | Validación, mejor (USD) | Prueba, semilla 42 | Prueba, semilla 43 | Prueba, media | Frente a B3 |
|---|---:|---:|---:|---:|---:|
| `expl_actual` | 2.460 | 2.417 | 2.335 | **2.376** | −4,5 % |
| `expl_lr_bajo` | 2.479 | 2.369 | 2.336 | **2.353** | −5,4 % |
| `expl_lr_alto` | 2.483 | 2.334 | 2.326 | **2.330** | −6,3 % |
| `expl_annealing_fuerte` | 2.458 | 2.343 | 2.282 | **2.312** | −7,0 % |
| `expl_sin_entropia` | 2.094 | 2.023 | 2.166 | **2.095** | −15,8 % |

B3, el mejor de los métodos de comparación (política de un paso sobre una tabla de programación dinámica), obtiene 2.487 USD en los mismos escenarios; B2 obtiene 1.933 y B1, 1.485.

Las cuatro configuraciones con entropía se separan como máximo 64 USD en la media. Las dos semillas de la configuración actual difieren entre sí en 82 USD, de modo que esas diferencias no se distinguen del azar del entrenamiento. La configuración sin entropía queda unos 280 USD por debajo de la actual, y sus dos semillas quedan por debajo de todas las demás corridas.

### 3.2 Cómo explora

![Exploración con distintos coeficientes de entropía](figuras/fig_exploracion_entropia.png)

*Figura 1. Exploración según el coeficiente de entropía. La línea es la media de las dos semillas y la banda va del mínimo al máximo.*

| Configuración | Momento | Entropía destino | Entropía precio | Destino distinto del más probable | Precio distinto del más probable |
|---|---|---:|---:|---:|---:|
| `expl_actual` | update 100 | 0,22 | 1,72 | 12 % | 71 % |
| `expl_actual` | final | 0,10 | 1,15 | 6 % | 50 % |
| `expl_annealing_fuerte` | update 100 | 0,42 | 1,91 | 22 % | 77 % |
| `expl_annealing_fuerte` | final | 0,06 | 0,94 | 4 % | 40 % |
| `expl_sin_entropia` | update 100 | 0,18 | 0,26 | 9 % | 7 % |
| `expl_sin_entropia` | final | 0,08 | 0,12 | 5 % | 5 % |

Las dos decisiones se exploran de forma muy distinta. En la configuración actual, hacia el update 100 el agente ya elige el destino más probable en cerca del 90 % de las decisiones. En promedio solo hay unos 4,3 destinos válidos en cada una, lo que puede explicar que esa exploración se cierre pronto, aunque el estudio no lo prueba. El precio sigue explorando hasta el final: la mitad de las cotizaciones muestreadas difiere del nivel más probable.

El annealing fuerte cumple lo que se esperaba de él. Explora más al principio y termina con menos exploración que la configuración actual, pero llega al mismo margen.

Sin entropía, la exploración del precio desaparece casi por completo antes del update 100. La tabla siguiente muestra qué niveles se cotizan al final del entrenamiento (porcentaje de cotizaciones en los últimos 200 updates).

| Configuración | Semilla | p10–p40 | p50 | p60 | p70 | p80 | p90 |
|---|---|---:|---:|---:|---:|---:|---:|
| `expl_actual` | 42 | 10 | 10 | 11 | 18 | 27 | 25 |
| `expl_actual` | 43 | 10 | 9 | 11 | 17 | 27 | 25 |
| `expl_sin_entropia` | 42 | 14 | 0 | **86** | 0 | 0 | 0 |
| `expl_sin_entropia` | 43 | 10 | 15 | 0 | **65** | 0 | 10 |

Cada semilla se queda en un nivel distinto (p60 una, p70 la otra), lo que indica una convergencia prematura: el agente fija un precio antes de saber cuál conviene. El panel de niveles de la Figura 1 promedia las dos semillas y por eso no deja ver esta concentración. Cada semilla tiene además un episodio de inestabilidad, con picos de divergencia KL (cerca del update 230 en la 42 y del 1700 en la 43).

### 3.3 Cómo aprende

![Aprendizaje con distintos coeficientes de entropía](figuras/fig_aprendizaje_entropia.png)

*Figura 2. Evolución del aprendizaje según el coeficiente de entropía.*

| Configuración | Update 100 | 250 | 500 | 1.000 | 2.000 |
|---|---:|---:|---:|---:|---:|
| `expl_actual` | 2.037 | 2.212 | 2.320 | 2.277 | 2.386 |
| `expl_annealing_fuerte` | 1.908 | 2.258 | 2.291 | 2.409 | 2.363 |
| `expl_sin_entropia` | 1.720 | 1.910 | 1.897 | 1.937 | 2.049 |
| `expl_lr_bajo` | 2.185 | 2.195 | 2.282 | 2.371 | 2.462 |
| `expl_lr_alto` | 1.826 | 2.202 | 2.234 | 2.352 | 2.422 |

*Margen greedy en validación (USD), media de las dos semillas.*

El margen sube rápido hasta cerca del update 500 y después mejora despacio. En ese proceso la configuración actual cambia su forma de cotizar: pasa a pedir precios más altos, la aceptación cae de alrededor del 35 % al 17 % y los rechazos por ciclo suben de 4 a 15. La longitud de las rutas se estabiliza pronto, en unos 3,2 tramos por ciclo. El crítico llega a explicar cerca del 90 % de la varianza de los retornos en todas las configuraciones.

### 3.4 Dónde pierde margen la configuración sin entropía

Para separar el efecto de las rutas del efecto del precio, a los destinos elegidos por cada modelo se les aplicó el precio de la tabla de programación dinámica y, por separado, un precio miope. Esta comparación usa una muestra propia de 1.000 escenarios de prueba, por lo que el margen del agente difiere algo del de la sección 3.1.

| Configuración | Semilla | Agente completo | Sus rutas, precio de la tabla | Sus rutas, precio miope | Correlación precio–*load-to-truck* |
|---|---|---:|---:|---:|---:|
| `expl_actual` | 42 | 2.367 | 2.391 | 2.150 | 0,74 |
| `expl_actual` | 43 | 2.283 | 2.420 | 2.166 | 0,76 |
| `expl_annealing_fuerte` | 42 | 2.310 | 2.375 | 2.158 | 0,77 |
| `expl_annealing_fuerte` | 43 | 2.270 | 2.372 | 2.084 | 0,79 |
| `expl_lr_bajo` | 42 | 2.355 | 2.433 | 2.206 | 0,75 |
| `expl_lr_bajo` | 43 | 2.327 | 2.388 | 2.091 | 0,76 |
| `expl_lr_alto` | 42 | 2.372 | 2.429 | 2.181 | 0,80 |
| `expl_lr_alto` | 43 | 2.352 | 2.441 | 2.247 | 0,78 |
| `expl_sin_entropia` | 42 | 2.042 | 2.419 | 2.143 | 0,40 |
| `expl_sin_entropia` | 43 | 2.143 | 2.438 | 2.186 | 0,61 |

*Márgenes en USD por ciclo.*

Con el precio de la tabla, todas las corridas quedan entre 2.372 y 2.441 USD, incluidas las dos sin entropía. Sus rutas son tan buenas como las demás y la pérdida está en el precio. Con entropía, el precio aprendido queda entre 24 y 137 USD por debajo del de la tabla; sin ella, entre 295 y 377. La última columna apunta en la misma dirección: el precio de los modelos sin entropía responde menos a las condiciones del mercado.

### 3.5 Tasa de aprendizaje

![Exploración con distintas tasas de aprendizaje](figuras/fig_exploracion_tasa_aprendizaje.png)

*Figura 3. Exploración según la tasa de aprendizaje.*

![Aprendizaje con distintas tasas de aprendizaje](figuras/fig_aprendizaje_tasa_aprendizaje.png)

*Figura 4. Aprendizaje según la tasa de aprendizaje.*

La tasa de aprendizaje cambia sobre todo la velocidad inicial. En el update 100 el margen de validación es mayor con la tasa baja (2.185 USD) que con la actual (2.037) y la alta (1.826). La tasa alta muestra además picos de divergencia KL en los primeros 800 updates. Al final las tres llegan a márgenes parecidos y exploran de forma casi igual.

## 4. Alcance y limitaciones

Los resultados corresponden a la red de 20 nodos y no se ha comprobado que se mantengan en redes mayores. Con dos semillas se puede ver si una diferencia se repite, pero no hacer una prueba estadística. La configuración sin entropía anula a la vez los coeficientes de destino y de precio; la sección 3.4 indica que el daño está en el precio, pero no se entrenó cada coeficiente por separado. No se variaron el tamaño de batch ni la arquitectura o el tipo de crítico.

## 5. Cómo se va a proceder

Se mantienen la entropía y la tasa de aprendizaje actuales, porque ninguna alternativa probada las supera.

El siguiente paso es una búsqueda de hiperparámetros con Optuna en una red de mayor tamaño (por definir), cuyos valores se fijarán después para todos los tamaños. La búsqueda cubre la tasa de aprendizaje del actor y del crítico, los coeficientes de entropía inicial y final de destino y de precio, el *clipping* de PPO, el λ de GAE y el peso del término *self-critical*, que actúa como *baseline* del gradiente. Hoy el código de la búsqueda está fijo en 20 nodos y hay que adaptarlo antes de lanzarla.

Con los hiperparámetros nuevos se repetirá la comparación entre la configuración elegida y la versión sin entropía en esa red mayor, entrenando desde cero, para comprobar si la conclusión se mantiene al crecer el número de ciudades.

El tamaño de batch queda fuera de la búsqueda porque fija el uso de memoria de la GPU y la forma del update compilado. Falta acordar con el tutor si conviene estudiarlo aparte, igual que otras variantes del crítico.

## Anexo: tablas

Los datos completos están en la carpeta [tablas](tablas/).

| Archivo | Contenido |
|---|---|
| `configuraciones.csv` | Coeficientes de entropía y tasa de aprendizaje, inicial y final |
| `margen.csv` | Margen en validación y en prueba, por semilla |
| `exploracion.csv` | Indicadores de exploración y aprendizaje en los updates 100, 500 y al final |
| `margen_validacion_por_update.csv` | Margen de validación a lo largo del entrenamiento |
| `niveles_precio.csv` | Porcentaje de cotizaciones por nivel, por semilla |
| `rutas_vs_precio.csv` | Separación del margen entre rutas y precio |
