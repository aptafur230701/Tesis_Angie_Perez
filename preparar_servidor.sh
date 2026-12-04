#!/usr/bin/env bash
# preparar_servidor.sh — una vez por instancia, antes de correr_hpo.sh: instala las dependencias SIN tocar el torch de la
# imagen (elige una con PyTorch y una CUDA que el controlador admita) y comprueba que torch vea las GPUs.
#
#   bash preparar_servidor.sh

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"

grep -v -E '^(torch|#)' requirements.txt > /tmp/requisitos_sin_torch.txt
"$PYTHON" -m pip install -r /tmp/requisitos_sin_torch.txt

"$PYTHON" -c "
import sys, torch
print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPUs:', torch.cuda.device_count())
if not torch.cuda.is_available():
    sys.exit('ERROR: torch no ve la GPU. Usa una imagen con CUDA <= la \"Max CUDA\" de la maquina, o:\n'
             '  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130')
import hpo_optuna   # comprueba que el codigo y las dependencias importan
print('Listo. Sigue: nohup bash correr_hpo.sh --n-trials 8 --confirmar 0 > /dev/null 2>&1 &')
"
