# Corridas sim2: plan de 8 fases (150 y 200 hubs)

Esta rama tiene todo lo necesario para correr un plan de experimentos de **8 fases**. En cada fase se entrena un agente de inteligencia artificial (aprendizaje por refuerzo) que decide a dónde ir y qué precio cotizar, y después se compara con un método clásico de referencia (programación dinámica).

El código y los parámetros **ya están listos y no se tocan**. Quien corre esto solo tiene que: clonar, preparar, lanzar y entregar los paquetes de resultados.

**Contenido**

1. [Las 8 fases](#1-las-8-fases)
2. [Reglas](#2-reglas)
3. [Requisitos](#3-requisitos)
4. [Paso a paso](#4-paso-a-paso)
5. [Ver cómo va la corrida](#5-ver-cómo-va-la-corrida)
6. [Qué hay que entregar](#6-qué-hay-que-entregar)
7. [Si algo falla o se corta](#7-si-algo-falla-o-se-corta)
8. [Qué hay en el repositorio](#8-qué-hay-en-el-repositorio)

---

## 1. Las 8 fases

Las 8 fases se lanzan **con un solo comando** y el plan las corre una tras otra, en orden. Cada fase primero entrena y después evalúa.

| Fase | Qué se prueba | Qué entrena | Qué evalúa |
|---|---|---|---|
| 1 | Memoria fuerte del mercado (K = 3), regímenes de 5 días (P = 0.8), semillas 42 y 7 | 150 y 200 hubs | 150 y 200 hubs |
| 2 | Memoria media (K = 1.5), P = 0.8, semillas 42 y 7 | 150 y 200 hubs | 150 y 200 hubs |
| 3 | Regímenes largos, de 10 días (P = 0.9), K = 3 y 1.5, semillas 42 y 7 | 20, 50, 100, 150 y 200 hubs | 100, 150 y 200 hubs |
| 4 | Regímenes cortos, de 2 días (P = 0.5), K = 3 y 1.5, semillas 42 y 7 | 20, 50, 100, 150 y 200 hubs | 100, 150 y 200 hubs |
| 5 | Sin memoria (K = 0), control, semillas 42 y 7 | 20, 50, 100 y 150 hubs | 50, 100 y 150 hubs |
| 6 | K = 3, P = 0.8, tres semillas más (1, 2 y 3) | 20, 50, 100, 150 y 200 hubs | 100, 150 y 200 hubs |
| 7 | K = 1.5, P = 0.8, tres semillas más (1, 2 y 3) | 20, 50, 100, 150 y 200 hubs | 100, 150 y 200 hubs |
| 8 | Regímenes de unos 3 días (P = 0.65), K = 3 y 1.5, semillas 42 y 7 | 20, 50, 100, 150 y 200 hubs | 100, 150 y 200 hubs |

**Cómo leer la tabla**

- **Hub:** una ciudad de la red. A más hubs, red más grande y corrida más lenta.
- **K:** cuánta memoria tiene el mercado. 0 es ninguna, 1.5 es media y 3 es fuerte.
- **P:** cuánto dura cada "régimen" del mercado (bajo, normal o alto). Mientras más alto, más dura: 0.5 son 2 días, 0.65 unos 3, 0.8 son 5 y 0.9 son 10.
- **Semilla:** la repetición del entrenamiento con otro número aleatorio. Se repite para comprobar que el resultado no es casualidad.
- **Entrenar de 20 a 200 hubs:** se entrena primero con 20 hubs, y cada tamaño siguiente (50, 100, 150, 200) parte de lo que aprendió el anterior. Se llama "cadena".
- **Fases 1 y 2:** no empiezan desde 20 hubs. Parten de 4 modelos ya entrenados con 100 hubs que vienen incluidos en esta rama.

Cada fase tiene entre 2 y 4 cadenas independientes. Las evaluaciones son lentas.

**Cuánto tarda.** Es mucho: el plan completo son del orden de cientos de horas de GPU. Orden de magnitud medido en una RTX 5090: unas 10 horas por cadena a 150 hubs y un día o más a 200 hubs (esta última cifra es poco fiable). Con una GPU A100 no está medido. Por eso conviene usar todas las GPU que se puedan (ver 4.5).

## 2. Reglas

- **No cambiar nada**: ni `paquete_sim2/sim2.env`, ni variables de entrenamiento, ni código, ni el número de escenarios. Todas las corridas tienen que ser comparables entre sí.
- Si algo falla, **no se corrige el código**: se guardan los logs (ver [sección 7](#7-si-algo-falla-o-se-corta)).
- Lanzar el plan **una sola vez** a la vez. Dos planes sobre la misma carpeta se pisan los archivos.
- No borrar `hecho/`, `hecho_empaque/` ni `corridas/` entre fases: ahí se guarda lo que ya terminó.

## 3. Requisitos

| Qué | Qué se necesita | Notas |
|---|---|---|
| Sistema | Linux con `bash`, `git`, `tar` y `sha256sum` | |
| Python | 3.10 a 3.12 | |
| GPU | NVIDIA de 24 GB o más | |
| Memoria RAM | 32 GB por cada cadena en marcha | Medido: unos 17 a 19 GB a 150 hubs y unos 26 GB a 200 hubs |
| Disco | unos 10 GB para la fase 1 y unos 130 GB para las 8 fases | Cada corrida guarda una copia del código (1.6 GB) |
| Internet | para clonar el repositorio y para `pip install` | Si los nodos de cómputo no tienen, preparar el entorno donde sí haya |

## 4. Paso a paso

Resumen: **(1)** clonar, **(2)** crear el entorno de Python, **(3)** preparar, **(4)** hacer una prueba corta, **(5)** lanzar las 8 fases.

### 4.1 Clonar el repositorio

```bash
git clone -b sim2 https://github.com/aptafur230701/Tesis_Angie_Perez.git
cd Tesis_Angie_Perez
```

### 4.2 Crear el entorno de Python

Crear y activar un entorno de Python (3.10 a 3.12). Después:

```bash
# 1) torch con CUDA, la versión que corresponda al driver de la máquina (https://pytorch.org/get-started/locally/).
# 2) el resto de librerías, con estas versiones exactas:
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 matplotlib==3.10.9 openpyxl==3.1.5 optuna==4.9.0 pytest==9.2.0

# 3) comprobar que torch ve la GPU (debe imprimir True):
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Los scripts llaman al intérprete como `python`. Si en la máquina solo existe `python3`, definir `export PYTHON=python3` antes de seguir, y repetirlo en cada terminal nueva.

### 4.3 Preparar las carpetas de trabajo

```bash
bash paquete_sim2/preparar.sh
```

Crea, **al lado** del repositorio clonado, la carpeta `sim2_trabajo/` (se puede elegir otra con `TRABAJO=/otra/ruta bash paquete_sim2/preparar.sh`):

```
sim2_trabajo/
  repo_sim2/       el código listo para entrenar
  repo_sim2_200/   lo mismo, con la red ampliada a 200 hubs
  paquete_sim2/    los scripts del plan: desde aquí se lanza todo
```

Además comprueba que el código sea el correcto y que los 4 modelos de 100 hubs no estén dañados. Está bien si cada sección termina en `[ok]` y no aparece ninguna línea `[FALLO]`. Si aparece, guardar el mensaje completo. Si `sim2_trabajo/repo_sim2` ya existe, el script se detiene a propósito para no pisar resultados.

Desde aquí, todo se hace dentro de la carpeta de trabajo:

```bash
cd ../sim2_trabajo/paquete_sim2        # (o $TRABAJO/paquete_sim2)
export REPO=$(cd ../repo_sim2 && pwd) REPO200=$(cd ../repo_sim2_200 && pwd)
```

### 4.4 Prueba corta de instalación (de 10 a 25 minutos)

Sirve para descubrir problemas del entorno **antes** de gastar horas de GPU. Se recomienda hacerla.

```bash
GPUS="0" FASES=p bash plan_corridas.sh
tail plan.log
```

Está bien si `plan.log` termina con `FASE p terminada` y no hay ninguna línea `FALLO`. (Referencia: 8.7 minutos en una RTX 5090.)

**Después hay que borrar lo que dejó la prueba**, sin tocar los 4 modelos de 100 hubs que están en `corridas/`:

```bash
rm -rf corridas/N20_* corridas/N50_* hecho plan.log eval_reg2.jsonl eval_dpreg2.jsonl margenes_*.npz dpreg_*.npy entrena_*.log eval_reg_*.log eval_dpreg_*.log
ls corridas      # deben quedar solo 4 carpetas: N100_K1.5_p0.8_s42, N100_K1.5_p0.8_s7, N100_K3_p0.8_s42, N100_K3_p0.8_s7
```

### 4.5 Lanzar las 8 fases

**Dónde lanzarlo.** En un nodo con GPU (no en el nodo de acceso), dentro de una sesión o un trabajo que dure lo máximo que permita la máquina. Las 8 fases son muchas horas: si la sesión o el trabajo se acaba, se corta lo que esté entrenando (ver [sección 7](#7-si-algo-falla-o-se-corta)).

Con **un solo comando** (desde `sim2_trabajo/paquete_sim2`, con `REPO` y `REPO200` definidos como en 4.3; en una terminal nueva hay que volver a definirlos, y `PYTHON` también si hizo falta):

```bash
GPUS="0" bash lanzar_plan.sh
```

Ese comando lanza todo y **se queda mostrando cómo va la corrida** (ver la sección 5). Deja corriendo, en segundo plano, tres cosas:

- **El plan**: las fases 1 a 8, en orden.
- **Un vigilante de paquetes**: cada vez que termina una fase, arma el paquete de resultados de esa fase (ver [sección 6](#6-qué-hay-que-entregar)).
- **Un vigilante de progreso**: además de la pantalla, escribe el mismo resumen en `progreso.txt` cada 10 minutos.

**Ctrl-C solo cierra la pantalla de progreso: el plan sigue corriendo.** Lo mismo si se cierra la terminal. Para volver a ver el progreso: `bash progreso.sh vivo`.

Es seguro volver a lanzarlo con el mismo comando después de un corte: si el plan ya está corriendo, se niega a lanzar otro, y no duplica los vigilantes. Si se lanza desde un trabajo por lotes o sin terminal, la pantalla no se refresca: va agregando una foto del estado cada 10 minutos a la salida.

**Con varias GPU**, el plan corre una cadena por GPU a la vez y todo termina antes. Por ejemplo, con 4 GPU:

```bash
HILOS=4 GPUS="0 1 2 3" bash lanzar_plan.sh
```

- `GPUS` son los números de GPU **tal como los muestra `nvidia-smi` dentro del trabajo**.
- Más de 4 GPU no ayudan, porque ninguna fase tiene más de 4 cadenas.
- `HILOS` reparte los núcleos de CPU entre las cadenas para que no compitan por los mismos. Con una sola GPU no hace falta. Solo cambia la velocidad, no los parámetros del experimento.

**Para correr solo algunas fases**, por ejemplo la 1: `FASES="1" GPUS="0" bash lanzar_plan.sh`.

## 5. Ver cómo va la corrida

Al lanzar con `lanzar_plan.sh` (paso 4.5), la pantalla ya muestra el progreso y se va refrescando sola cada 30 segundos. No hay nada más que hacer. Si se cerró la pantalla (Ctrl-C o se cortó la conexión), el plan sigue corriendo y estos comandos, desde `sim2_trabajo/paquete_sim2`, muestran el estado otra vez:

```bash
bash progreso.sh vivo     # la misma pantalla en vivo
bash progreso.sh          # el estado una sola vez
cat progreso.txt          # el último resumen guardado (cada 10 minutos)
```

Muestra, en lenguaje claro:

- **El plan:** si está en marcha, detenido o terminado.
- **Las 8 fases:** cuáles terminaron, cuál está en curso y cuáles faltan.
- **La fase en curso, en detalle:** cada cadena (K y semilla), con los tamaños ya terminados, el que se está entrenando ahora y los pendientes. Del que está entrenando muestra el avance (por ejemplo "update 1234 de 5000, 24 %"), los segundos por update, una estimación del tiempo que falta, cuánto lleva y el margen de validación más reciente.
- **Las evaluaciones** de la fase y cómo van.
- **Los fallos** registrados, si los hay, y el último evento del plan.

Si dice `DETENIDO`, el plan no está corriendo y no ha terminado: volver a lanzar el mismo comando de 4.5. Al terminar el plan, la pantalla espera a que se arme el último paquete y se cierra sola.

## 6. Qué hay que entregar

Cuando termina cada fase, el vigilante arma **un solo archivo** en la carpeta `sim2_trabajo/paquete_sim2`:

```
paquete_fase<n>_<fecha>.tar
  resultados_<fecha>.tar.gz     resultados, bitácoras, tiempos y curvas de entrenamiento
  checkpoints_<fecha>.tar       modelos entrenados hasta ese momento (solo en el paquete de la fase 2 y en el de la fase 8)
  resumen_plan.txt              qué fases terminaron, cuáles fallaron y cuánto tardó cada una
```

Los modelos entrenados (checkpoints) pesan bastante, así que solo van en dos paquetes: el de la **fase 2** y el de la **fase 8** (el final del plan). Los paquetes de las demás fases llevan solo los resultados y el resumen.

**Ese archivo es lo que hay que entregar al terminar cada fase**, sin abrirlo ni modificarlo. Se envía fase por fase, a medida que cada una termina, sin esperar al final del plan. Si es muy grande para enviarlo por mensaje o correo, se puede compartir por un enlace de Drive u otro medio.

- Cada paquete incluye también lo de las fases anteriores: basta con entregar el más reciente.
- Si el plan termina sin que se empaque la fase 8 (por ejemplo, si se corrió solo una parte), el vigilante arma `paquete_final_<fecha>.tar`, que sí lleva los checkpoints.
- No hay que hacer tablas, gráficas ni cuentas: se entregan los archivos tal cual.
- Si un empaque falla, queda avisado en `empacar_por_fase.log` y con una marca `hecho_empaque/fase_<n>.fallo`, y el plan sigue. Esa fase se empaca a mano con `bash empacar_resultados.sh checkpoints`.

## 7. Si algo falla o se corta

- **Una corrida falla.** `plan.log` deja una línea `FALLO` con el nombre del log (por ejemplo `entrena_N150_K3_p0.8_s42.log`). Esa cadena se detiene y el plan sigue con el resto. Los logs ya van dentro del paquete de esa fase; no hay que editar nada.
- **Falla por memoria (`OutOfMemoryError` o `Killed`).** Anotar además el resultado de `free -m` y de `nvidia-smi`. No cambiar parámetros.
- **Se acaba el tiempo del trabajo, o hay que parar el plan.** Volver a lanzar **el mismo comando**. Lo que ya terminó no se repite (cada paso terminado deja una marca en `hecho/`). **Un entrenamiento cortado a la mitad empieza otra vez desde cero**: no retoma. Por eso conviene pedir el mayor tiempo posible por trabajo.
- **Siempre en la misma carpeta de trabajo.** Las marcas de `hecho/` viven en ella, y cada tamaño de una cadena parte del modelo del tamaño anterior, que está en esa misma carpeta.

## 8. Qué hay en el repositorio

| Ruta | Qué es |
|---|---|
| `paquete_sim2/` | Los scripts del plan: `preparar.sh` (paso 4.3), `lanzar_plan.sh` (lanza todo con un comando), `progreso.sh` (muestra cómo va), `empacar_por_fase.sh` (arma los paquetes), `plan_corridas.sh` (el plan de las 8 fases), `sim2.env` (parámetros, no se tocan) y el resto de scripts que usa el plan |
| `paquete_sim2/corridas/` | Los 4 modelos de 100 hubs de los que parten las fases 1 y 2, con sus huellas de verificación en `checkpoints_100hubs.sha256` |
| `am_training.py`, `config.py`, `main.py`, `model/`, `mercado/`, `baselines/`, `datos/` | El código del agente, del simulador y de los métodos de comparación, y los datos de entrada |
| `requirements.txt` | Versiones de las librerías |
