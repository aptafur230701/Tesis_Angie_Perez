#!/usr/bin/env bash
# correr_gpu.sh — corrida de entrenamiento + evaluación en UNA GPU grande. Por defecto SOLO 50 nodos. La cadena de
# transfer es 20 → 50 → 100 → 150 → 194 (transfer_learning.NODE_SEQUENCE): cada tamaño parte del checkpoint del anterior,
# copiado en checkpoints/ o entrenado antes en la misma corrida (FUENTE_<N>=M cambia la fuente).
#
#   nohup bash correr_gpu.sh > /dev/null 2>&1 &   # 50 nodos; por SSH: sigue aunque se corte la conexión
#   NODOS=20,50,100,150,194 nohup bash correr_gpu.sh > /dev/null 2>&1 &   # cadena completa desde cero en la misma GPU
#   NODOS=100,150 nohup bash correr_gpu.sh > /dev/null 2>&1 &   # tramo 100 → 150 en la misma GPU
#   bash correr_gpu.sh                            # en primer plano (o dentro de tmux)
#   sbatch correr_gpu.sh                          # si el servidor usa SLURM (las líneas #SBATCH las ignora bash)
#   NODOS=100 bash correr_gpu.sh                  # solo 100 (necesita checkpoints/am_checkpoint_50nodes.pt)
#   NODOS=150 FUENTE_150=50 bash correr_gpu.sh    # solo 150 desde el checkpoint de 50 (100 en otra GPU a la vez)
#   NODOS=20 PRECIO=mediana bash correr_gpu.sh         # ablación del precio: un brazo (ver main.py)
#   NODOS=20 PRECIO=miope,aprendido bash correr_gpu.sh # dos brazos, uno por GPU
#   NODOS=50,100 PRECIO=mediana,miope,aprendido bash correr_gpu.sh   # cadena de la ablación: cada brazo parte de su
#                                                 # propio checkpoint en checkpoints/precio_<regla>/
#
# Repartido entre máquinas (ver main.py):
#   NODOS=20,50,100 PRECIO=mediana SOLO_ENTRENAR=1 nohup bash correr_gpu.sh > /dev/null 2>&1 &   # una por brazo
#   NODOS=20,50,100 SOLO_BASELINES=1 nohup bash correr_gpu.sh > /dev/null 2>&1 &                 # la que evaluará
#   NODOS=20,50,100 PRECIO=mediana,miope,aprendido EVAL_ONLY=1 bash correr_gpu.sh                # en la de baselines
#
# Mercado: por defecto el generador (FUENTE_MERCADO=generador; hace falta el banco de 194 nodos en bancos/, que sirve a todos los tamaños; main.py lo genera solo). Para los días
# reales: FUENTE_MERCADO=datos bash correr_gpu.sh
#
# La corrida la definen main.py y config.py: esto solo fija el entorno del proceso.
#
#SBATCH --job-name=drl-ruteo-precio
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/dev/null

set -euo pipefail

# Raíz del proyecto (con sbatch el guion corre desde una copia en otra carpeta: se usa la carpeta desde donde se lanzó).
RAIZ="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$RAIZ"

export NODOS="${NODOS:-50}"
# Mercado de los episodios: por defecto el generador (bancos en bancos/, ver mercado/generar_banco.py), para el DRL y los baselines
# (B3 con memoria). FUENTE_MERCADO=datos vuelve a los días reales. main.py comprueba los bancos antes de borrar o entrenar nada.
export FUENTE_MERCADO="${FUENTE_MERCADO:-generador}"
export REGIMEN_MERCADO="${REGIMEN_MERCADO:-entrenamiento}"
export PYTHONUNBUFFERED=1            # la salida se ve en vivo
export PYTHONIOENCODING=utf-8        # tildes en la salida aunque la consola no sea UTF-8
# Caché en disco de torch.compile: una relanzada no vuelve a compilar desde cero (~2 min de inductor).
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$RAIZ/.cache/torchinductor}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1

# Hilos de CPU = los núcleos que la máquina ASIGNÓ, no los que se ven. En un contenedor se ven todos los hilos del servidor
# aunque la cuota (cgroup) sea mucho menor: torch, numpy e inductor abrirían hilos de más y la sobresuscripción frena lo poco que corre en la CPU (compilación, sorteos, pandas/Excel). Orden: SLURM, cuota del
# cgroup (v2: cpu.max; v1: cfs_quota/cfs_period), nproc. Se puede fijar a mano con HILOS=N.
hilos_asignados() {
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then echo "$SLURM_CPUS_PER_TASK"; return; fi
    local q p
    if [[ -r /sys/fs/cgroup/cpu.max ]]; then
        read -r q p < /sys/fs/cgroup/cpu.max
        # Redondeo hacia abajo (cuota de 4.5 núcleos → 4 hilos): con hilos de más se sobresuscribe; mínimo 1.
        if [[ "$q" != "max" && "$p" -gt 0 ]]; then echo $(( q / p > 0 ? q / p : 1 )); return; fi
    elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
        q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        if [[ "$q" -gt 0 && "$p" -gt 0 ]]; then echo $(( q / p > 0 ? q / p : 1 )); return; fi
    fi
    nproc
}
HILOS="${HILOS:-$(hilos_asignados)}"
export OMP_NUM_THREADS="$HILOS" MKL_NUM_THREADS="$HILOS" OPENBLAS_NUM_THREADS="$HILOS" NUMEXPR_MAX_THREADS="$HILOS"
export TORCHINDUCTOR_COMPILE_THREADS="$HILOS"

PYTHON="${PYTHON:-python}"
{
    echo "== $(date) | $(hostname) | raíz $RAIZ | NODOS=$NODOS | FUENTE_MERCADO=$FUENTE_MERCADO | hilos de CPU: $HILOS (visibles: $(nproc --all))"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi no disponible"
    # La GPU tiene que estar en las arquitecturas del torch instalado (RTX 4090 = sm_89, A100 = sm_80).
    "$PYTHON" -c "
import torch, sys
print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU visible:', torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit('ERROR: torch no ve la GPU (¿torch sin CUDA? instala el de pytorch.org para el driver de la máquina)')
cap = 'sm_%d%d' % torch.cuda.get_device_capability(0)
if cap not in torch.cuda.get_arch_list():
    print('AVISO:', cap, 'no está en', torch.cuda.get_arch_list(), '(se compilaría PTX al vuelo: más lento)')
"
}

# La fuente del transfer de cada tamaño (transfer_learning.tamano_fuente) tiene que estar en checkpoints/, salvo que se
# entrene antes en esta misma corrida. Las corridas que no entrenan (baselines, solo evaluación) no la necesitan.
if [[ -z "${PRECIO:-}" && "${SOLO_BASELINES:-0}" != "1" && "${EVAL_ONLY:-0}" != "1" ]]; then
    "$PYTHON" -c "
import os, sys
from transfer_learning import NODE_SEQUENCE, tamano_fuente
nodos = [int(n) for n in os.environ['NODOS'].split(',') if n.strip()]
for i, n in enumerate(nodos):
    fuente = tamano_fuente(n) if n in NODE_SEQUENCE else None
    if fuente is None:
        continue
    ruta = f'checkpoints/am_checkpoint_{fuente}nodes.pt'
    if fuente not in nodos[:i] and not os.path.exists(ruta):
        sys.exit(f'ERROR: falta {ruta} (fuente del transfer de {n} nodos)')
    print(f'Transfer de {n} nodos desde: {fuente} nodos')
"
fi

codigo=0
"$PYTHON" main.py || codigo=$?
if [[ "$codigo" != "0" ]]; then
    echo "ERROR: la corrida terminó con errores (código $codigo); busca las líneas ERROR en la salida."
fi
if [[ "${SOLO_BASELINES:-0}" == "1" ]]; then
    echo "No destruyas esta máquina antes de evaluar (datos/cache_eval/ no sirve en otra). Para guardar: baselines/datos/ubdp_tabla_*.npz"
elif [[ -n "${PRECIO:-}" ]]; then
    echo "Para guardar: results/<N>nodes/, checkpoints/precio_*/ y baselines/datos/ubdp_tabla_*.npz"
else
    echo "Para guardar: results/<N>nodes/, checkpoints/am_checkpoint_<N>nodes*.pt y baselines/datos/ubdp_tabla_*.npz"
fi
exit "$codigo"
