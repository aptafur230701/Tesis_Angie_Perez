# Corridas sim2: entrenamiento y evaluación a 150 y 200 hubs (plan de 8 fases)

Esta rama contiene todo lo necesario para correr el plan de experimentos de la tesis (ruteo y cotización conjunta con DRL para un camión reefer). El código y los parámetros **ya están listos y no se tocan**: solo hay que clonar, preparar, lanzar el plan y devolver los resultados.

**Contenido**

1. [Qué se corre](#1-qué-se-corre)
2. [Reglas](#2-reglas)
3. [Requisitos](#3-requisitos)
4. [Paso a paso](#4-paso-a-paso)
5. [Vigilar la corrida](#5-vigilar-la-corrida)
6. [Qué enviar de vuelta](#6-qué-enviar-de-vuelta)
7. [Si algo falla o se corta](#7-si-algo-falla-o-se-corta)
8. [Las 8 fases](#8-las-8-fases)
9. [Contenido del repositorio](#9-contenido-del-repositorio)

---

## 1. Qué se corre

Un agente (Attention Model entrenado con PPO) decide en cada ciudad a dónde ir y qué precio cotizar. Se entrena por **cadenas de tamaño creciente** (20, 50, 100, 150 y 200 hubs), donde cada tamaño parte del checkpoint del anterior, y después se evalúa contra la programación dinámica (DP) en los mismos escenarios de prueba.

El plan tiene **8 fases**, cada una con sus entrenamientos y sus evaluaciones. Las fases 1 y 2 parten de checkpoints de 100 hubs que ya vienen en esta rama; las fases 3 a 8 parten de 20 hubs. Se lanzan todas con un solo comando y se ejecutan en orden.

## 2. Reglas

- **No cambiar nada**: ni `paquete_sim2/sim2.env`, ni variables de entorno de entrenamiento, ni código, ni el número de escenarios. Todas las corridas tienen que ser comparables entre sí.
- Si algo falla, **no se corrige el código**: se avisa y se envía el log (ver [sección 7](#7-si-algo-falla-o-se-corta)).
- Lanzar el plan **una sola vez** a la vez. Dos copias del plan sobre la misma carpeta se pisan los logs y las corridas.
- No borrar `hecho/` ni `corridas/` entre fases: ahí se guarda lo ya terminado.

## 3. Requisitos

| Qué | Mínimo | Notas |
|---|---|---|
| Sistema | Linux con `bash`, `git`, `tar`, `sha256sum` | |
| Python | 3.10 a 3.12 | |
| GPU | NVIDIA de 24 GB o más | A 200 hubs, con la configuración del plan, se midió un pico de 9.8 GB de GPU en 40 actualizaciones; 24 GB es el mínimo recomendado |
| RAM | 32 GB por cadena en marcha | Medido: unos 17 a 19 GB a 150 hubs y unos 26 GB a 200 hubs, por cada cadena |
| Disco | unos 10 GB para la fase 1; unos 130 GB para las 8 fases | Cada corrida guarda una copia del repositorio (1.6 GB) |
| Internet | para clonar y para `pip install` | Si los nodos de cómputo no tienen, preparar el entorno donde sí haya |

## 4. Paso a paso

### 4.1 Clonar y crear el entorno de Python

```bash
git clone -b sim2 https://github.com/aptafur230701/Tesis_Angie_Perez.git
cd Tesis_Angie_Perez
```

Crear y activar un entorno de Python (3.10 a 3.12), y después:

```bash
# 1) torch con CUDA, la versión que corresponda al driver (https://pytorch.org/get-started/locally/).
#    En requirements.txt está fijado torch==2.12.0; las corridas anteriores se hicieron con 2.11.0 y 2.14.1.
# 2) el resto, con las versiones exactas:
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 matplotlib==3.10.9 openpyxl==3.1.5 optuna==4.9.0 pytest==9.2.0

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # debe decir True
```

Todos los scripts llaman al intérprete como `python`. Si en el clúster solo existe `python3`, definir antes de todo lo demás `export PYTHON=python3` (lo leen `preparar.sh`, `correr.sh` y `correr_gpu.sh`). Hay que dejarlo definido en cada terminal y dentro de cada trabajo de Slurm.

### 4.2 Preparar las carpetas de trabajo

```bash
bash paquete_sim2/preparar.sh
```

Crea, **al lado** del clon, la carpeta `sim2_trabajo/` (o la que indiques con `TRABAJO=/otra/ruta bash paquete_sim2/preparar.sh`), con:

```
sim2_trabajo/
  repo_sim2/       código listo para entrenar (hasta 150 hubs)
  repo_sim2_200/   la misma copia con la red de 200 hubs
  paquete_sim2/    los scripts del plan; desde aquí se lanza todo
```

También verifica que el código sea el correcto y que los 4 checkpoints de 100 hubs coincidan con sus huellas. Debe terminar con `[ok]` en cada sección y sin ninguna línea `[FALLO]`. Si falla, enviar el mensaje completo. Si ya existe `sim2_trabajo/repo_sim2`, se niega a continuar para no pisar resultados.

Desde aquí, todo se hace en la carpeta de trabajo:

```bash
cd ../sim2_trabajo/paquete_sim2        # (o $TRABAJO/paquete_sim2)
export REPO=$(cd ../repo_sim2 && pwd) REPO200=$(cd ../repo_sim2_200 && pwd)
```

### 4.3 Prueba de instalación (de 10 a 25 minutos)

```bash
GPUS="0" FASES=p bash plan_corridas.sh
tail plan.log
```

Entrena unas pocas actualizaciones a 20 y 50 hubs y evalúa a 20. Está bien si `plan.log` termina con `FASE p terminada` y **no** hay líneas `FALLO`. (Referencia: 8.7 minutos en una RTX 5090.)

**Después hay que borrar lo de la prueba**, sin tocar los checkpoints de 100 hubs que están en `corridas/`:

```bash
rm -rf corridas/N20_* corridas/N50_* hecho plan.log eval_reg2.jsonl eval_dpreg2.jsonl margenes_*.npz dpreg_*.npy entrena_*.log eval_reg_*.log eval_dpreg_*.log
ls corridas      # deben quedar solo 4 carpetas: N100_K1.5_p0.8_s42, N100_K1.5_p0.8_s7, N100_K3_p0.8_s42, N100_K3_p0.8_s7
```

### 4.4 Lanzar el plan completo (las 8 fases)

Con una GPU:

```bash
GPUS="0" nohup bash plan_corridas.sh > /dev/null 2>&1 &
```

`GPUS` son los índices de GPU **tal como los ve `nvidia-smi` dentro del trabajo**. Con varias GPU, por ejemplo `GPUS="0 1 2 3"`, el plan corre una cadena de entrenamiento por GPU a la vez y las fases terminan antes. Cada fase tiene entre 2 y 4 cadenas independientes, así que más de 4 GPU no ayudan.

Para correr solo algunas fases, por ejemplo la 1: `FASES="1" GPUS="0" nohup bash plan_corridas.sh > /dev/null 2>&1 &`. Por defecto corre todas, de la 1 a la 8, en orden.

**Si el clúster usa Slurm** (plantilla; ajustar partición, tiempo y activación del entorno):

```bash
#!/bin/bash
#SBATCH --job-name=sim2
#SBATCH --partition=<partición con GPU de alta memoria>
#SBATCH --gres=gpu:1                # o gpu:N si se usan N cadenas a la vez
#SBATCH --cpus-per-task=16          # 4 por GPU usada, como mínimo
#SBATCH --mem=64G                   # unos 40 GB por cada GPU usada, como mínimo
#SBATCH --time=<el máximo permitido>
#SBATCH --output=sim2_%j.out
<activar el entorno de Python>
export REPO=<sim2_trabajo>/repo_sim2 REPO200=<sim2_trabajo>/repo_sim2_200
cd <sim2_trabajo>/paquete_sim2
GPUS="0" bash plan_corridas.sh
```

Los hilos de CPU de cada entrenamiento se toman de `--cpus-per-task` (o de la cuota del contenedor). Si se usan varias GPU en un mismo trabajo, las cadenas comparten esos hilos: para que no se sobresuscriban, repartirlos con `HILOS`, por ejemplo con 4 GPU y `--cpus-per-task=16`, `HILOS=4 GPUS="0 1 2 3" bash plan_corridas.sh`. Los hilos solo afectan a la velocidad, no a los parámetros del experimento.

Es normal que el plan completo necesite varios trabajos seguidos: ver [sección 7](#7-si-algo-falla-o-se-corta).

## 5. Vigilar la corrida

Todo es de solo lectura. Desde `sim2_trabajo/paquete_sim2`:

```bash
grep -E "inicio|listo|FASE|FALLO" plan.log                       # qué empezó, qué terminó, qué falló
f=$(ls -t entrena_N*.log | head -n 1); echo "$f"                 # log del entrenamiento más reciente
grep -E "update +[0-9]+/" "$f" | tail -n 1 | cut -c1-110         # en qué actualización va
grep "tiempos/update" "$f" | tail -n 1 | cut -c1-170            # segundos por actualización
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
free -m | awk 'NR==2{print "RAM usada:", $3, "MB"}'
```

El número total de actualizaciones por tamaño es 2000 (20 hubs), 3000 (50), 4000 (100), 4500 (150) y 5000 (200). Como orden de magnitud, medido en una RTX 5090: unos 8 s por actualización a 150 hubs (unas 10 horas por cadena) y unos 18 s a 200 hubs (un día o más por cadena; esta cifra es poco fiable). Las medidas del tutor en una GPU de 8 GB: 20 hubs, media hora; 50 hubs, de 5 a 6.5 horas; 100 hubs, de 19 a 24 horas. En una A100 no está medido. El plan completo son del orden de cientos de horas de GPU, así que conviene usar todas las GPU que se puedan.

Un entrenamiento termina bien cuando `plan.log` registra `entrena N=... : listo`.

## 6. Qué enviar de vuelta

Al terminar **cada fase** (el aviso es la línea `FASE n terminada` en `plan.log`):

```bash
bash empacar_resultados.sh
```

Genera `resultados_<fecha>.tar.gz` (liviano). **Enviarlo por correo a Angie**, junto con la salida de:

```bash
grep -E "inicio|listo|FASE|FALLO" plan.log
```

Con eso se ve qué fases se completaron, cuáles fallaron y cuánto tardó cada una.

Después de la **fase 2** y al terminar **todo el plan**, además:

```bash
bash empacar_resultados.sh checkpoints
```

Genera también `checkpoints_<fecha>.tar` (pesado): **compartirlo por Drive**.

No hay que hacer tablas, gráficas ni consolidar nada: se envían los archivos crudos.

## 7. Si algo falla o se corta

- **Una corrida falla.** `plan.log` deja una línea `FALLO` con el nombre del log (por ejemplo `entrena_N150_K3_p0.8_s42.log`). Esa cadena se detiene y el plan sigue con el resto. **Enviar ese log completo**; no editar nada.
- **Un entrenamiento o evaluación falla por memoria (`OutOfMemoryError`, `Killed`).** Enviar el log y el resultado de `free -m` y `nvidia-smi`. No cambiar parámetros.
- **Se acaba el tiempo del trabajo, o hay que parar el plan.** Volver a lanzar **el mismo comando**. Lo ya terminado no se repite (cada paso terminado deja una marca en `hecho/`). **Un entrenamiento cortado a la mitad se reinicia desde su inicio**: no retoma desde un punto intermedio. Por eso conviene pedir el mayor tiempo posible por trabajo.
- **Antes de relanzar**, comprobar que el plan anterior no sigue en marcha: `ps aux | grep plan_corridas | grep -v grep`.
- **Los marcadores de `hecho/` viven en la carpeta de trabajo.** Una cadena completa tiene que correr dentro de la misma carpeta (su entrenamiento de cada tamaño parte del checkpoint del tamaño anterior).

## 8. Las 8 fases

| Fase | Qué corre | Entrena | Evalúa |
|---|---|---|---|
| 1 | K = 3, régimen de 120 h (P = 0.8), semillas 42 y 7 | 150 y 200 hubs, desde los checkpoints de 100 hubs | 150, 200 |
| 2 | K = 1.5, P = 0.8, semillas 42 y 7 | 150 y 200 hubs, desde los checkpoints de 100 hubs | 150, 200 |
| 3 | P = 0.9 (240 h), K = 3 y 1.5, semillas 42 y 7 | cadena completa, 20 a 200 hubs | 100, 150, 200 |
| 4 | P = 0.5 (48 h), K = 3 y 1.5, semillas 42 y 7 | cadena completa | 100, 150, 200 |
| 5 | K = 0 (sin memoria, control), semillas 42 y 7 | cadena 20 a 150 hubs | 50, 100, 150 |
| 6 | K = 3, P = 0.8, semillas 1, 2 y 3 | cadena completa | 100, 150, 200 |
| 7 | K = 1.5, P = 0.8, semillas 1, 2 y 3 | cadena completa | 100, 150, 200 |
| 8 | P = 0.65 (69 h), K = 3 y 1.5, semillas 42 y 7 | cadena completa | 100, 150, 200 |

K es la fuerza de la memoria del mercado y P su persistencia diaria. En cada evaluación, el agente se compara con la DP de promedios (1000 escenarios) y con la DP con régimen estimado (300 escenarios, con la tabla del día y con un día de atraso). Las evaluaciones con la DP con régimen calculan una tabla por escenario (unos 60 s a 100 hubs) y son largas; usan CPU, con un solo hilo por tabla.

Cada corrida de entrenamiento queda en `corridas/N<hubs>_K<K>_p<P>_s<semilla>/`.

## 9. Contenido del repositorio

| Ruta | Qué es |
|---|---|
| `paquete_sim2/` | Scripts del plan: `plan_corridas.sh` (el plan), `correr.sh` (una corrida suelta), `empacar_resultados.sh`, `eval_reg2.py` y `eval_dpreg2.py` (evaluaciones), `hacer_200.py` (red de 200 hubs), `kpi_sim.py` (indicadores), `sim2.env` (parámetros), `preparar.sh` y `LEEME.md` (descripción original del paquete y de los parámetros) |
| `paquete_sim2/corridas/` | Los 4 checkpoints de 100 hubs de los que parten las fases 1 y 2, con sus huellas en `checkpoints_100hubs.sha256` |
| `am_training.py`, `config.py`, `main.py`, `model/`, `mercado/`, `baselines/`, `datos/` | Código del agente, del simulador y de los baselines, y los datos de entrada |
| `requirements.txt` | Versiones de las dependencias |
