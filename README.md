# Ruteo y cotización conjunta con DRL

Agente para un camión reefer que decide en cada ciudad **a dónde ir** y **qué precio cotizar**, para maximizar el margen
de un ciclo que sale de casa y vuelve dentro de 77 horas. Usa un Attention Model (Transformer) entrenado con PPO.

**Contenido**

1. [Instalación y uso](#1-instalación-y-uso)
2. [Datos de entrada](#2-datos-de-entrada)
3. [Resultados y scripts que los generan](#3-resultados-y-scripts-que-los-generan)
4. [Descripción del modelo](#4-descripción-del-modelo)
5. [Código](#5-código)

---

## 1. Instalación y uso

Python 3.10 – 3.12.

```bash
pip install -r requirements.txt
```

En un servidor con GPU, instalar primero el `torch` con CUDA que corresponda al driver
([pytorch.org](https://pytorch.org/get-started/locally/)).

### Cómo correr el modelo

Los datos ya vienen en el repositorio. El mercado de los episodios sale por defecto del **generador de escenarios**
(`FUENTE_MERCADO=generador`), así que, aparte de instalar las dependencias, hace falta el banco de escenarios en `bancos/` (uno
solo, de la red completa, que sirve a todos los tamaños; se genera una vez; ver [el generador de escenarios](#entrenar-con-el-mercado-del-generador-de-escenarios)).
`main.py` lo comprueba antes de borrar o entrenar nada y dice qué comando falta. Desde la carpeta raíz del proyecto:

```bash
python main.py
```

Ese comando corre, para 20, 50 y 100 nodos, en orden:

1. Carga los datos y el generador de mercado.
2. Entrena el agente con PPO (modelo principal, precio aprendido).
3. Lo evalúa en los escenarios de prueba, junto con B1, B2, B3 y la cota UB-IM.
4. Guarda los resultados en `results/<N>nodes/` (el resumen es `DRL_Routing_Summary_AM.xlsx`) y los pesos en
   `checkpoints/am_checkpoint_<N>nodes.pt` y `..._best.pt`.

Se necesita una **GPU** para reproducir los resultados: en una RTX 5090 solo el entrenamiento de los tres tamaños toma
unas 4 horas (ver [tiempos](#33-tiempos-de-cómputo-segundos)). En CPU el código usa tamaños reducidos y sus cifras no
son resultados.

#### Tamaño de nodos

El tamaño de la red **también se fija en [main.py](main.py)**, en la lista `NODE_SIZES` de la función `main()`:

```python
NODE_SIZES = [20, 50, 100]
```

Para correr un solo tamaño o más tamaños, se cambia esa lista:

| Qué se quiere correr | Línea en `main()` | Requisito |
|---|---|---|
| Solo 20 nodos | `NODE_SIZES = [20]` | Ninguno: es el primero de la cadena. |
| Solo 50 nodos | `NODE_SIZES = [50]` | `checkpoints/am_checkpoint_20nodes.pt` |
| Solo 100 nodos | `NODE_SIZES = [100]` | `checkpoints/am_checkpoint_50nodes.pt` |
| 20 y 50 | `NODE_SIZES = [20, 50]` | Ninguno. |
| La cadena completa, hasta la red de 194 hubs | `NODE_SIZES = [20, 50, 100, 150, 194]` | Ninguno. |

La cadena de transfer learning es 20 → 50 → 100 → 150 → 194: cada tamaño parte de los pesos del anterior, así que en la
lista van de menor a mayor. Si el anterior no está en la lista, su checkpoint debe existir en `checkpoints/`. Los
entregados están en `checkpoints/precio_aprendido/`: se pueden copiar a `checkpoints/`.

Solo cambia la línea `NODE_SIZES`; la corrida borra y reemplaza los resultados de los tamaños que estén en la lista.

Sin tocar el archivo, también se puede usar la variable de entorno `NODOS`, que tiene prioridad sobre la lista:

```bash
NODOS=20 python main.py                    # Linux / macOS / Git Bash
```

```powershell
$env:NODOS="20"; python main.py            # Windows PowerShell
```

En PowerShell la variable queda definida hasta cerrar la terminal (`Remove-Item Env:NODOS` la quita). Lo mismo aplica a
las demás variables de esta sección.

### Modelo principal

El modelo propuesto decide el destino y **aprende el precio**.

| Tarea | Comando |
|---|---|
| Entrenar y evaluar | `NODOS=20,50,100 python main.py` |
| En una GPU de servidor (SSH o SLURM) | `NODOS=20,50,100 bash correr_gpu.sh` |
| Evaluar los checkpoints entregados | `EVAL_ONLY=1 NODOS=20,50,100 PRECIO=aprendido python main.py` |

Una corrida nueva guarda en `results/<N>nodes/` y `checkpoints/`. Los resultados y checkpoints entregados del modelo
principal están en las carpetas `precio_aprendido/`, por eso para evaluarlos se indica `PRECIO=aprendido`.

### Estudio de ablación del precio (opcional)

Para medir cuánto aporta aprender el precio, el modelo principal se comparó con dos variantes que usan una regla fija:

| Variante | Precio |
|---|---|
| `aprendido` | Lo elige el modelo (modelo principal). |
| `mediana` | Siempre la tarifa mediana publicada. |
| `miope` | El que maximiza la ganancia esperada del tramo. |

Solo hace falta correrlas para reproducir ese estudio:

```bash
NODOS=20,50,100 PRECIO=mediana,miope python main.py      # entrena y evalúa las dos variantes
python comparar_ablacion.py                              # compara las tres
```

### Entrenar con el mercado del generador de escenarios

Por defecto (`FUENTE_MERCADO=generador`) todo sale del generador: entrenamiento, validación, prueba, DRL y baselines (B2 y B3, que
planifican con el mercado de hoy). Para volver a los días reales se corre con `FUENTE_MERCADO=datos`: sin banco del que estimar el
pronóstico, B2 y B3 no corren y quedan el DRL, B1 y la cota UB-IM. El log imprime
la fuente al inicio (`Mercado: fuente=...`). Con el generador, cada episodio toma, de un **banco de escenarios** sintéticos de 30 días, las cargas,
los cuantiles de precio, el LTR, el índice de mercado y el día de la semana (`mercado/fuente_generador.py`). El agente y las
líneas base conocen entonces el mercado por el mismo generador (`mercado/tablas_generador.py`: 200 días de referencia por día de la
semana, sacados del banco de entrenamiento) y no por los días reales de entrenamiento.

Hay dos regímenes (`REGIMEN_MERCADO`): `entrenamiento` (el mercado en el que se entrena) y `alterna` (tipo septiembre-octubre;
**solo se evalúa**, nunca se entrena: sus meses están dentro de la muestra con que se ajustó).

**1. Generar el banco.** Hay **un solo banco por régimen y período, con los 194 hubs**; cada tamaño de red (20, 50, …) lee de él
sus primeros N nodos, así que se genera una vez y no depende de `NODOS`. `main.py` lo genera solo si falta, así que no hace falta nada
previo; los bancos no van en git. Necesita la carpeta `analisis_mercado/` en el proyecto (de ahí salen los parámetros del generador). También se puede hacer aparte:

```bash
python -m mercado.generar_banco --plan                      # cuántos escenarios y GB ocupa cada banco, sin generar nada
python -m mercado.generar_banco                             # régimen entrenamiento: train, val y test
python -m mercado.generar_banco --regimen alterna           # solo val y test (la configuración alterna no se entrena)
```

| Banco | Escenarios | Semillas | Días guardados | Disco |
|---|---|---|---|---|
| `train` | 500 | 1 … 500 | 30 | ~16 GB |
| `val` | 300 | desde 100001 | 6 (la ventana de un episodio) | ~1,9 GB |
| `test` | 1000 | desde 200001 | 6 | ~6,3 GB |

Los tamaños están en `config.BANCO_ESCENARIOS`. Los escenarios se simulan **en la GPU** (`mercado/generador_gpu.py`: el generador de
`analisis_mercado/` escrito en torch, varios escenarios a la vez según la memoria libre del dispositivo); no hay procesos ni hilos de CPU. Salen
en `bancos/` (`config.BANCOS_DIR`) como `banco_<régimen>_<train|val|test>_194nodos/`. Validación y prueba son los mismos escenarios en los dos
regímenes (se comparan por pares). El generador en torch tiene los mismos parámetros y el mismo modelo que el de numpy, con otros números
aleatorios: los bancos tienen la misma distribución (las estadísticas de fidelidad coinciden dentro de ~2 %, ver `tests/test_generador_gpu.py`),
no los mismos valores, y un escenario es distinto en la CPU y en la GPU. Los bancos de la versión anterior (`version` < 4 en `meta.json`) se
rechazan al empezar: hay que borrarlos y volver a generarlos.

Cómo se genera: se escribe en `<banco>.tmp` y se renombra la carpeta cuando están todos los escenarios. Un banco existe completo o no existe:
si se interrumpe, se vuelve a lanzar el mismo comando y rehace el que quedó a medias (los terminados no se tocan). `GENERAR_BANCOS=0`
desactiva la generación en `main.py`.

Al leer, una red de N nodos toma `[:N, :N]` del banco. Si `loads` y `cuant` recortados caben en `BANCO_RAM_GB` (por defecto 4) se leen a la
RAM una vez (20 nodos: ~170 MB; 50: ~1 GB); si no (100 o más nodos), cada episodio lee del disco solo su ventana. Un banco `.npz` de exactamente N nodos
(el formato de los tests) se lee si no existe el banco de 194 nodos.

**2. Entrenar y evaluar** (los tamaños, en cadena, como siempre). Antes de borrar nada, `main.py` comprueba que esté el banco:

```bash
NODOS=20,50,100,150,194 bash correr_gpu.sh      # en el servidor (FUENTE_MERCADO=generador es el valor por defecto)
NODOS=20 python main.py                         # o directamente
```

La evaluación de `main.py` es sobre el banco de prueba del régimen de entrenamiento. Los resultados quedan en `results/<N>nodes/` y
los pesos en `checkpoints/`, como siempre.

**3. Comparar los regímenes** con el agente entrenado (mismas semillas para el DRL y las líneas base):

```bash
python comparar_regimenes.py --nodos 20,50,100,150,194
```

Evalúa el mejor update de validación (`--ultimo` evalúa el último) en tres mercados: el banco del régimen de entrenamiento, el de la
configuración alterna y los días reales (septiembre como validación, octubre como prueba), con las tablas del generador en los tres. Imprime por tamaño,
condición y período el margen medio ± error estándar de DRL, B1, B2, B3 y la cota UB-IM, y la diferencia pareada con el DRL, y los deja en
`results/<N>nodes/comparacion_regimenes.csv`. También evalúa el DRL en escenarios del propio banco de entrenamiento: si rinde mucho menos
en validación y las líneas base no, avisa que el banco es chico (ampliar `BANCO_ESCENARIOS["train"]` en `config.py`). `--condiciones`,
`--periodos`, `--m` y `--sin-cache` acotan la corrida.

**B2 y B3 con el generador.** Las dos ven lo mismo que el DRL del mercado de hoy (`baselines/estado_mercado.py`): las cargas y la
mediana de precio de todas las lanes, el índice de cada hub y el día. Con eso, al salir y cada vez que llegan a un nodo en un día de
mercado nuevo, planifican la casa del camión sobre los tableros que un **pronóstico** espera para los días siguientes
(`baselines/b2_b3_memoria.py`, `plan_episodio.py`); dentro de un día el plan no cambia. B3 resuelve la programación dinámica con los
intentos de cotización sobre todos los tableros sorteados; B2 resuelve una recursión determinista con el valor esperado de cada arco
futuro (probabilidad y precio medios, promediados sobre cuántas cargas tendrá la lane) y ejecuta solo el primer tramo. Las dos leen el
mismo pronóstico (la misma semilla por plan). El pronóstico (persistencia entre días, nivel de red, hubs de origen y destino, índice) se
estima solo del banco de entrenamiento y se guarda en `baselines/datos/pronostico_<N>nodos_tablas-generador.npz`; se reajusta solo si
cambia ese banco. No hay tablas por día de la semana: con los días reales (`FUENTE_MERCADO=datos`) B2 y B3 no corren.
Costo medido de B3 a 20 nodos en CPU, con una versión anterior que calculaba un plan por llamada (sin GPU en esa máquina): un plan tardaba unos
35 s con S = 250 y unos 195 s con S = 1000 (hasta 2,1 GiB), y un episodio pide en promedio 2,2 planes (de 1 a 3), así que 1000 episodios son
unos 2200 planes. Ahora todo el plan corre en el dispositivo (la GPU; en CPU, con la misma lógica): los planes que se piden en el mismo paso
del lote de episodios se calculan juntos (`planes_de_episodios`: el pronóstico de cada uno se sortea con `ModeloPronostico.tableros`, un
`torch.Generator` por plan, y la DP de hasta `B3_PLANES_LOTE` = 32 planes va en un barrido que solo calcula las franjas desde el día de
hoy). El plan de una fila no depende del lote en que caiga. Si el banco de escenarios cabe en la RAM y pesa menos de `BANCO_GPU_GB` (4 por
defecto), el entrenamiento lo copia a la GPU y arma ahí las ventanas de cada update. No se midió su tiempo en la GPU. Lo que B3 no
cubre: la oferta del competidor, el LTR de los otros nodos, la forma de la fila del nodo actual en los días siguientes ni el error del modelo
estimado.

`hpo_optuna.py` y `medir_rendimiento.py` siguen usando solo los días reales.

### Pruebas

El proyecto tiene pruebas automáticas en las partes críticas, para asegurar que al hacer ajustes no se rompa alguna
parte del proceso. Como precaución, antes de lanzar cada corrida de entrenamiento definitiva en GPU se ejecutaba la
suite completa, para reducir la probabilidad de encontrar errores durante el entrenamiento.

```bash
python -m pytest tests            # rápidas
python -m pytest tests --todos    # suite completa (tarda varios minutos)
```

### Opciones

**Atención:** una corrida sin `EVAL_ONLY=1` borra los resultados y checkpoints de los tamaños que va a entrenar. Copiar
antes lo que se quiera conservar.

| Variable | Efecto |
|---|---|
| `NODOS` | Tamaños de red a correr, en orden. Por defecto `20,50,100`. |
| `PRECIO` (o `--precio`) | Variante(s) de precio. Cada una usa sus carpetas `precio_<variante>/`. |
| `EVAL_ONLY=1` | Solo evalúa. |
| `SOLO_ENTRENAR=1` | Solo entrena. |
| `SOLO_BASELINES=1` | Solo calcula baselines y cota. |
| `B3_VARIANTES=0` | Salta las variantes de diagnóstico de B3 (por defecto se calculan con los baselines y salen en el grupo «Diagnóstico» del resumen): `B3-1cot` (cada cotización como la última de la visita), `B3-tablero-medio` (el futuro planeado sobre el tablero medio del pronóstico, no sobre sus sorteos) y `B3-mundo` (aceptación verdadera, referencia). Cada una tarda lo que B3. |
| `FUENTE_<N>=M` | El tamaño N parte del checkpoint de M nodos. |
| `FUENTE_MERCADO` | `generador` (por defecto) o `datos` (días reales): de dónde sale el mercado de cada episodio. |
| `REGIMEN_MERCADO` | Con `generador`: `entrenamiento` (por defecto) o `alterna` (solo para evaluar). |
| `TABLAS_MERCADO` | `datos` o `generador`: de dónde salen las tablas que conoce el agente (con `generador`, también el pronóstico de B2 y B3). Por defecto, igual que `FUENTE_MERCADO`. |
| `CREENCIA` | Qué cree el planificador de la aceptación (B2, B3 y las features P(ganar) del DRL); el mundo no cambia. Por defecto (`config.CREENCIA`) es `estimada:500`: (a0, b, γ) estimados por máxima verosimilitud con 500 cotizaciones históricas simuladas (`mercado/creencia.py`); un planificador real no conoce la aceptación exacta. `estimada:N[:semilla]`: otro N (a mayor N, más cerca del mundo). `a0,b,gamma`: valores explícitos. `mundo`: la creencia es el mundo (referencia sin error de modelo; es la de los resultados anteriores a la creencia). La misma en entrenamiento, baselines y evaluación (todos los puntos de entrada la aplican); la corrida deja `creencia.json` en su carpeta de resultados. El caché de baselines (`datos/cache_eval/`) distingue la creencia en el nombre; un checkpoint entrenado con otra creencia no vale (las features P(ganar) cambian): reentrenar. |
| `BANCOS_DIR` | Carpeta de los bancos de escenarios (por defecto `bancos/`). |
| `BANCOS_PROCESOS` | Procesos que generan el banco (por defecto, los núcleos asignados). |
| `GENERAR_BANCOS` | `0`: `main.py` no genera el banco si falta, avisa y se detiene. |
| `BANCO_RAM_GB` | GB hasta los que el recorte del banco a N nodos se lee a la RAM (por defecto 4). |
| `CACHE_PLANES_GB` | GB de RAM (por defecto 2; `0` lo apaga) para los planes de B2 y B3 ya resueltos (`baselines/plan_episodio.CachePlanes`). Un plan solo depende del tablero de hoy, la casa, el día y la creencia, así que B3, `B3-1cot`, `DRL-dest+dp`, la sombra del DRL y cada celda del barrido de `validate_pricing` lo piden idéntico y se resuelve una sola vez por proceso. El resultado no cambia; lo que cambia es el tiempo: el de una variante que corre después de B3 (`B3-1cot`, `B3-mundo` con `CREENCIA=mundo`) ya no es el de calcular sus planes. B3 y B2, que se miden primero con el caché vacío, sí lo son. |

---

## 2. Datos de entrada

Los datos de mercado fueron proporcionados por **efRouting** e incluyen, por lane y día, la tarifa en cuantiles, la
disponibilidad de cargas y el load-to-truck ratio. Cubren del 1 de junio al 31 de octubre de 2026, con 194 hubs. Están
incluidos en el repositorio, en [datos/](datos/).

| Archivo | Contenido |
|---|---|
| `datos/datos_finales_jun_oct_2026/` | Un CSV por día. Cada fila es una lane REEFER (origen → destino). |
| `datos/distance.csv` | Matriz de distancias entre hubs (millas). |
| `datos/duration.csv` | Matriz de tiempos de viaje entre hubs (horas). |
| `datos/fuel_cost_hub_jun_oct_2026.csv` | Costo de diésel por hub. |
| `datos/market_params.npz` | Parámetros del generador. Lo produce `mercado/fit_market_process.py`. |
| `hubs_id.xlsx` | Nombre, estado, región y coordenadas de cada hub. |

Columnas principales de los CSV diarios: `origin`, `destination`, `load_availability` (cargas), `distance`, `min`, `q1`,
`q2`, `q3`, `p90`, `max`, `mean` (tarifa en USD/milla) y `load_to_truck_ratio`.

### Separación temporal

| Período | Fechas | Uso |
|---|---|---|
| Excluido | 1 – 14 jun | No se usa (volumen atípico). |
| Entrenamiento | 15 jun – 31 ago (78 días) | Generador, DRL y pronóstico de B2 y B3. |
| Validación | 1 – 30 sep | Elegir checkpoint e hiperparámetros. |
| Prueba | 1 – 31 oct | Solo para reportar (salidas del 1 al 26). |

Ningún período usa datos de otro. Esta separación es la del modo `FUENTE_MERCADO=datos`; con el generador (por defecto) el
entrenamiento, la validación y la prueba salen de bancos de escenarios distintos (semillas 1..500, desde 100001 y desde 200001).

---

## 3. Resultados y scripts que los generan

> Las cifras de esta sección se obtuvieron con los días reales (`FUENTE_MERCADO=datos`), con B2 de valores promedio por día de la
> semana y B3 de tabla global: dos baselines que ya no existen (ahora son con memoria del mercado de hoy y solo corren con el
> generador). Deben rehacerse con el generador, que es ahora la fuente por defecto.

Margen medio por ciclo en USD, sobre 1000 escenarios de prueba. Una semilla de entrenamiento (42): los intervalos miden
la variación entre escenarios, no entre entrenamientos.

> **Nota sobre la reproducibilidad:** al reentrenar, incluso con la misma semilla y la misma GPU, las cifras del DRL
> pueden variar ligeramente porque el entrenamiento no es determinista bit a bit. En entrenamientos en GPU, y más con
> fp16 y compilación, es normal que la misma semilla no reproduzca los números al decimal: las diferencias de redondeo
> se acumulan a lo largo de miles de updates. En otra GPU tampoco se obtendrán exactamente las mismas cifras, pero los
> resultados deben quedar muy cerca.
>
> Para reproducir las cifras reportadas, evaluar los checkpoints entregados, sin reentrenar, en el mismo modelo de GPU
> (RTX 5090), porque los escenarios de prueba se sortean en la GPU:
>
> ```bash
> EVAL_ONLY=1 NODOS=20,50,100 PRECIO=aprendido python main.py
> ```

### 3.1 Modelo propuesto frente a los métodos de comparación

| Método | 20 nodos | 50 nodos | 100 nodos |
|---|---|---|---|
| **DRL (precio aprendido)** | **2363** | **3360** | **4267** |
| B1 · Mejor tramo inmediato | 1485 | 2008 | 2250 |
| B2 · Plan con promedios (versión anterior) | 1933 | 2809 | 3380 |
| B3 · Programación dinámica (tabla global, versión anterior) | 2484 | 3492 | 4310 |
| UB-IM · Cota superior | 3251 | 4286 | 5170 |

Diferencia pareada DRL − método, con IC 95 %:

| Comparación | 20 nodos | 50 nodos | 100 nodos |
|---|---|---|---|
| DRL − B1 | +878 [786, 969] | +1351 [1259, 1442] | +2017 [1925, 2109] |
| DRL − B2 | +430 [351, 511] | +551 [477, 626] | +887 [819, 956] |
| DRL − B3 | −121 [−180, −63] | −132 [−182, −81] | −43 [−89, +3] (no significativa) |

El DRL supera a B1 y B2 en los tres tamaños. B3 supera al DRL en 20 y 50 nodos; en 100 no hay diferencia significativa.

### 3.2 Ablación de la decisión de precio

Estudio complementario: el modelo principal (precio aprendido) frente a dos variantes del mismo DRL con una regla de
precio fija.

| Comparación | 20 nodos | 50 nodos | 100 nodos |
|---|---|---|---|
| Aprendido − mediana | +696 [625, 768] | +530 [473, 588] | +618 [566, 671] |
| Aprendido − miope | +148 [78, 217] | +215 [154, 278] | +306 [249, 364] |
| Miope − mediana | +548 [467, 628] | +315 [243, 388] | +311 [252, 372] |

Todas son significativas (p < 0.001, Wilcoxon con corrección de Holm).

### 3.3 Tiempos de cómputo (segundos)

| Proceso | 20 nodos | 50 nodos | 100 nodos |
|---|---|---|---|
| Entrenamiento, precio aprendido | 569 | 2854 | 11229 |
| Entrenamiento, precio miope | 822 | 4319 | 14951 |
| Entrenamiento, precio mediana | 377 | 1758 | 7316 |
| Tabla de B3 | 120 | 230 | 1917 |
| Cota UB-IM (1000 escenarios) | 20 | 139 | 570 |

Entrenamiento y evaluación
en una GPU NVIDIA GeForce RTX 5090.

### 3.4 Dónde está cada resultado y qué script lo genera

| Resultado | Ubicación | Script |
|---|---|---|
| Resumen, comparación, rutas y tiempos | `results/<N>nodes/precio_<brazo>/DRL_Routing_Summary_AM.xlsx` | [main.py](main.py) → [evaluation.py](evaluation.py), [excel_report.py](excel_report.py), [stats_analysis.py](stats_analysis.py) |
| Resultados por escenario | `.../escenarios_AM.csv` | [excel_report.py](excel_report.py) |
| Curvas de entrenamiento | `.../*.png`, `curvas_entrenamiento.npz`, `tiempo_entrenamiento.json` | [main.py](main.py), [am_training.py](am_training.py) |
| Validación de la decisión de precio | `.../precio_aprendido/pricing_val/` | [validate_pricing.py](validate_pricing.py) |
| Ablación del precio | `results/<N>nodes/ablacion_<N>nodos.xlsx` | `python comparar_ablacion.py` |
| Hiperparámetros | `results/20nodes/` (`optuna_*`, `best_ppo_hyperparams.json`, `confirmacion.json`) | [hpo_optuna.py](hpo_optuna.py) |
| Validación del generador (194 hubs) | `results/market_validation/validacion_metodologia/` | `python -m mercado.validar_generador_datos` |
| Comprobaciones del generador (20 nodos) | `results/market_validation/20nodos/` | `python -m mercado.validate_market_process --nodos 20` |
| Pesos entrenados | `checkpoints/precio_<brazo>/` | [main.py](main.py) |
| Pronóstico de B2 y B3 | `baselines/datos/` | se ajusta solo al primer uso ([pronostico_mercado.py](baselines/pronostico_mercado.py)) |

Los escenarios se sortean en la GPU, así que las cifras exactas dependen del modelo de GPU. Los brazos que se comparan deben evaluarse en el mismo.

---

## 4. Descripción del modelo

### 4.1 Problema

- En cada ciudad el camión elige una de dos jugadas: **cotizar** una carga hacia un destino a uno de 9 niveles de
  precio, o **moverse vacío** (a un destino a máximo 300 millas, o de regreso a casa a cualquier distancia). No puede
  esperar sin hacer ninguna.
- Si **gana**, viaja y cobra `precio × distancia − costo`. Si **pierde**, se queda, pasan 15 minutos y esa carga se
  descarta. Máximo 20 rechazos por visita.
- Moverse vacío cuesta `−costo`.
- El ciclo termina al volver a casa. Debe cerrar en 77 horas; si falla, se penaliza con 3000 USD.
- El objetivo es el margen total del ciclo.

### 4.2 Generador de mercado

Cada episodio recorre días reales y consecutivos. En cada día se sortean:

- **Cargas por lane:** binomial negativa con media igual al promedio de los 7 días anteriores, ajustado por día de la
  semana, y dispersión por grupo de volumen.
- **Load-to-truck de cada hub:** se escala según las cargas sorteadas.
- **Precios:** se remuestrean los cuantiles reales del día mediante una Dirichlet.
- **Competidor de cada carga:** según el modelo de aceptación.

Todos los métodos enfrentan las mismas cargas y los mismos competidores.

**Alcance:** la media de cargas y de precios coincide con la real (error del precio cercano a 1 %). Las cargas
generadas son más dispersas que las observadas (desviación 32 % mayor en la lane mediana) y hay más lane-días sin
cargas (39.7 % frente a 36.8 %). Los precios de cada lane se sortean por separado.

### 4.3 Aceptación de la cotización

Responde a una pregunta: **si cotizo este precio, ¿puedo ganar la carga?** Cada carga tiene un mejor
competidor, y se gana solo si el precio cotizado queda por debajo del suyo.

#### Fórmula

```
P(ganar | u) = σ(a − b · logit(u))

σ(z)     = 1 / (1 + e^(−z))
logit(u) = ln(u / (1 − u))
a        = clip(a0 + γ · ln(LTR / LTR_ref), −6, 6)
```

| Término | Qué es | Valor |
|---|---|---|
| `u` | Precio cotizado, expresado como percentil de las tarifas de esa lane y ese día. `u = 0.5` es la mediana. | 0.1, 0.2, …, 0.9 |
| `logit(u)` | El percentil llevado a toda la recta real. Vale 0 en la mediana. | — |
| `σ` | Función logística: convierte cualquier número en una probabilidad entre 0 y 1. | — |
| `a` | Qué tan favorable es el mercado en la ciudad de origen. Mayor `a`, más fácil ganar. | Se calcula |
| `b` | Sensibilidad al precio: qué tan rápido cae la probabilidad al cotizar más caro. Mayor `b`, competidores más parecidos entre sí. | 1.2 |
| `a0` | Valor de `a` en un mercado de referencia. `σ(a0)` es la probabilidad de ganar cotizando la mediana. | −1.1 (σ ≈ 0.25) |
| `γ` | Cuánto influye el load-to-truck en la probabilidad de ganar. | 0.9 |
| `LTR` | Load-to-truck ratio (cargas por camión) de la ciudad de origen en el escenario. | Cambia cada día |
| `LTR_ref` | Mediana del load-to-truck por hub y día en entrenamiento. | ≈ 25.7 |
| `clip` | Limita `a` al intervalo [−6, 6] para evitar probabilidades degeneradas ante un LTR extremo. | — |

#### Por qué se planteó así

- Es el modelo **logístico de precio-respuesta** usual en revenue management y en elección discreta (Phillips, 2005;
  Talluri y van Ryzin, 2004; McFadden, 1974; Train, 2009; Agrawal y Ferguson, 2007; Lawrence, 2002; Resende y
  Petterini, 2024).
- La probabilidad **baja al subir el precio** y nunca llega a 0 ni a 1: ningún nivel gana con seguridad.
- Usar **percentiles** y no dólares permite aplicar los mismos parámetros a lanes con tarifas muy distintas.
- El término del **load-to-truck** recoge la tensión del mercado: con más cargas por camión es más fácil ganar al mismo
  precio relativo.

#### Cómo se usa

1. **Precio en dólares.** El nivel `u` se convierte en USD/milla con los cuantiles de la lane y el día.
2. **Simulación.** Cada carga tiene un número aleatorio `U` entre 0 y 1, que fija el percentil de su mejor competidor:
   `u_comp = σ((logit(U) + a) / b)`. Se gana si `u < u_comp`. Esto reproduce exactamente la probabilidad de la fórmula.
3. **Mismas condiciones para todos.** El DRL y los métodos de comparación enfrentan el mismo competidor en cada carga.
   Cada carga tiene el suyo: perder una no revela nada sobre la siguiente.
4. **Decisión.** El DRL recibe la probabilidad y el valor esperado de cada nivel como entradas; B1 y B2 eligen el nivel
   de mayor ganancia esperada; B3 lo usa en su plan y UB-IM en su cota. Ninguno ve el precio del competidor.

#### Supuesto

**`a0`, `b` y `γ` son supuestos, no estimaciones:** no hay datos de cargas aceptadas y rechazadas para ajustarlos. La
sensibilidad se puede evaluar sin reentrenar, cambiando estos parámetros en el mundo simulado, con
`python validate_pricing.py --num-nodes N --barrido`.

### 4.4 Agente

| Componente | Descripción |
|---|---|
| Encoder | Transformer: 4 capas, 8 cabezas, dimensión 192. La atención incluye un sesgo calculado con datos de cada lane. |
| Entradas | 47 por nodo: distancia y tiempo, continuación (regreso a casa y salidas), mercado del día y valor de cotizar cada nivel. |
| Decoder | Elige el destino. |
| Cabeza de precio | Elige el nivel, condicionado al destino. |
| Crítico | Encoder propio de 2 capas; estima el valor del estado. |

El número de parámetros no depende del número de nodos. El DRL no usa la salida de ningún baseline.

### 4.5 Entrenamiento

- PPO con GAE y un término self-critical, 700 episodios por actualización en GPU.
- Actualizaciones: 2000 (20 nodos), 3000 (50) y 4000 (100).
- **Transfer learning:** 20 → 50 → 100 nodos, cada brazo desde su propio checkpoint.
- Se evalúa el checkpoint con mejor media móvil en validación (septiembre).
- Hiperparámetros: búsqueda con Optuna a 20 nodos y confirmación de 8 finalistas con 2000 actualizaciones y otra
  semilla (142). Los valores usados están en [config.py](config.py).

### 4.6 Métodos de comparación

| Método | Descripción |
|---|---|
| B1 | Elige la jugada de mayor valor inmediato esperado. |
| B2 | Replanifica en cada ciudad con los valores esperados que el pronóstico da a partir del mercado de hoy (§1) y ejecuta solo el primer tramo. |
| B3 | Política de un paso sobre la programación dinámica del plan de cada episodio, a partir del mercado de hoy (1000 tableros sorteados del pronóstico, §1). |
| UB-IM | Cota superior: conoce de antemano cargas, precios y aceptación de todo el ciclo, pero no la oferta del competidor.  |

B1 y B2 fijan el precio que maximiza la ganancia esperada del tramo; B3 usa el de su plan. B2 y B3 solo corren con el generador
(`FUENTE_MERCADO=generador`, por defecto): con los días reales no hay banco del que estimar el pronóstico.

**Estadística:** diferencia pareada por escenario, IC 95 % por bootstrap y Wilcoxon de una cola con corrección de Holm.

---

## 5. Código

```
datos/ ─► mercado/ (generador) ─► routing_env.py ─► am_training.py ─► checkpoints/
                                        │
                                        └─► evaluation.py (DRL, B1–B3, UB-IM) ─► results/
```

| Archivo | Función |
|---|---|
| [main.py](main.py) | Punto de entrada. |
| [config.py](config.py) | Constantes e hiperparámetros. |
| [problem_data.py](problem_data.py) | Lectura de datos y recompensa. |
| [mercado/fit_market_process.py](mercado/fit_market_process.py) | Estimación del generador. |
| [mercado/market_process.py](mercado/market_process.py) | Generación de escenarios. |
| [mercado/validar_generador_datos.py](mercado/validar_generador_datos.py) | Validación del generador contra datos reales. |
| [mercado/validate_market_process.py](mercado/validate_market_process.py) | Comprobaciones del generador. |
| [routing_env.py](routing_env.py) | Entorno vectorizado. |
| [pricing.py](pricing.py) | Niveles de precio y aceptación. |
| [reglas_precio.py](reglas_precio.py) | Reglas de precio de la ablación. |
| [model/](model/) | `agent.py`, `encoder.py`, `decoder.py`, `critic_head.py`, `debug_utils.py`. |
| [am_training.py](am_training.py) | Entrenamiento PPO y validación. |
| [greedy_rollout.py](greedy_rollout.py) | Entradas del modelo y recorrido greedy. |
| [rollout_grafo.py](rollout_grafo.py) | Aceleración del entrenamiento en GPU (CUDA graphs). |
| [transfer_learning.py](transfer_learning.py) | Transferencia de pesos entre tamaños. |
| [hpo_optuna.py](hpo_optuna.py) | Búsqueda de hiperparámetros. |
| [baselines/](baselines/) | B1 (`politicas.py`), B2 y B3 (`b2_b3_memoria.py`, `plan_episodio.py`, `pronostico_mercado.py`) y cota (`ub_im.py`). |
| [evaluation.py](evaluation.py) | Evaluación y resumen. |
| [excel_report.py](excel_report.py) | Excel y CSV de resultados. |
| [stats_analysis.py](stats_analysis.py) | Estadística pareada. |
| [comparar_ablacion.py](comparar_ablacion.py) | Comparación de los tres brazos. |
| [mercado/generar_banco.py](mercado/generar_banco.py), [mercado/fuente_generador.py](mercado/fuente_generador.py), [mercado/tablas_generador.py](mercado/tablas_generador.py) | Bancos de escenarios del generador: generarlos, leerlos como fuente de los episodios y construir con ellos las tablas del agente. |
| [comparar_regimenes.py](comparar_regimenes.py) | Un mismo agente y las líneas base en el mercado de entrenamiento, el alterno y días reales. |
| [validate_pricing.py](validate_pricing.py) | Validación del precio. Con `--barrido`, sensibilidad a la aceptación. |
| [correr_gpu.sh](correr_gpu.sh), [correr_hpo.sh](correr_hpo.sh), [preparar_servidor.sh](preparar_servidor.sh) | Ejecución en servidor. |
| [medir_rendimiento.py](medir_rendimiento.py) | Tiempo y memoria de GPU por actualización. |
| [tests/](tests/) | Pruebas. |

### Ejecución en GPU

Los escenarios, el entorno, el entrenamiento, la evaluación, los baselines y la cota corren como tensores en la GPU. El
entrenamiento usa precisión mixta (fp16), `torch.compile` y CUDA graphs. En CPU el código corre con tamaños reducidos y
sirve solo para pruebas.
