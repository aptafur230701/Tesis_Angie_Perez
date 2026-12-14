#!/usr/bin/env bash
# correr_hpo.sh — búsqueda de hiperparámetros (hpo_optuna.py) en un servidor con una o varias GPUs: un trabajador por GPU.
# Los argumentos se pasan tal cual a hpo_optuna.py.
#
#   bash correr_hpo.sh --n-trials 8 --confirmar 0                  # prueba (esos trials cuentan en el estudio)
#   nohup bash correr_hpo.sh --n-trials 48 --confirmar 7 --horas 6 > /dev/null 2>&1 &   # sigue aunque se corte SSH
#
# Para guardar antes de destruir la instancia:  results/20nodes/
#
# El estudio es resumible: al relanzar sigue donde iba. La búsqueda la define hpo_optuna.py; esto solo fija el entorno.

set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RAIZ"

export PYTHONUNBUFFERED=1            # la salida se ve en vivo
# Mercado de los trials: por defecto el generador (hacen falta los bancos de 20 nodos en bancos/); FUENTE_MERCADO=datos, días reales.
export FUENTE_MERCADO="${FUENTE_MERCADO:-generador}"
export REGIMEN_MERCADO="${REGIMEN_MERCADO:-entrenamiento}"
export PYTHONIOENCODING=utf-8        # tildes en la salida aunque la consola no sea UTF-8
PYTHON="${PYTHON:-python}"

# Hilos de CPU = los núcleos que la máquina ASIGNÓ (cuota del cgroup), no los que se ven (ver correr_gpu.sh).
hilos_asignados() {
    local q p
    if [[ -r /sys/fs/cgroup/cpu.max ]]; then
        read -r q p < /sys/fs/cgroup/cpu.max
        if [[ "$q" != "max" && "$p" -gt 0 ]]; then echo $(( q / p > 0 ? q / p : 1 )); return; fi
    elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
        q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        if [[ "$q" -gt 0 && "$p" -gt 0 ]]; then echo $(( q / p > 0 ? q / p : 1 )); return; fi
    fi
    nproc
}
HILOS="${HILOS:-$(hilos_asignados)}"
GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [[ "$GPUS" -lt 1 ]]; then echo "ERROR: nvidia-smi no ve ninguna GPU"; exit 1; fi
# Los hilos se reparten entre los trabajadores (uno por GPU), que corren a la vez.
POR_GPU=$(( HILOS / GPUS > 0 ? HILOS / GPUS : 1 ))
export OMP_NUM_THREADS="$POR_GPU" MKL_NUM_THREADS="$POR_GPU" OPENBLAS_NUM_THREADS="$POR_GPU" NUMEXPR_MAX_THREADS="$POR_GPU"
export TORCHINDUCTOR_COMPILE_THREADS="$POR_GPU"

mkdir -p results/20nodes

{
    echo "== $(date) | $(hostname) | GPUs: $GPUS | hilos de CPU: $HILOS (visibles: $(nproc --all)), $POR_GPU por GPU"
    echo "== commit $(git rev-parse --short HEAD 2>/dev/null || echo '?') | FUENTE_MERCADO=$FUENTE_MERCADO | argumentos: $*"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    free -g | head -2 || true
    "$PYTHON" -c "
import torch, sys
print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPUs visibles:', torch.cuda.device_count())
if not torch.cuda.is_available():
    sys.exit('ERROR: torch no ve la GPU (¿torch sin CUDA? usa una imagen de PyTorch con CUDA)')
"
    "$PYTHON" hpo_optuna.py "$@"
}
