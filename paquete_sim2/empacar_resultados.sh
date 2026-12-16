#!/usr/bin/env bash
# Empaca lo que hay que enviar de vuelta. Se corre al terminar cada fase del plan (o cuando se pida un avance).
#
#   bash empacar_resultados.sh              -> resultados_<fecha>.tar.gz        (liviano: se envia por correo)
#   bash empacar_resultados.sh checkpoints  -> ademas checkpoints_<fecha>.tar   (pesado: se comparte por Drive)
#
# No hay que hacer tablas ni graficas: con estos archivos se consolida todo aca.
set -uo pipefail
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$AQUI"
F=$(date +%F_%H%M); T="entrega_$F"; mkdir -p "$T/corridas"
# 1. resultados: una linea por comparacion, margenes por escenario y margenes de la DP con regimen
cp -f eval_reg2.jsonl eval_dpreg2.jsonl kpi_sim.jsonl margenes_*.npz dpreg_*.npy "$T/" 2>/dev/null
# 2. bitacoras
cp -f plan.log entrena_*.log eval_reg_*.log eval_dpreg_*.log "$T/" 2>/dev/null
ls hecho > "$T/hecho.txt" 2>/dev/null
# 3. por corrida: tiempo y curvas de entrenamiento
for d in corridas/*/; do
  n=$(basename "$d"); mkdir -p "$T/corridas/$n"
  find "$d/results" -maxdepth 2 \( -name "tiempo_entrenamiento.json" -o -name "curvas_entrenamiento.npz" -o -name "ERROR_ENTRENAMIENTO.txt" \) -exec cp {} "$T/corridas/$n/" \; 2>/dev/null
done
# 4. la maquina y el codigo con que se corrio
{ date; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>&1; python -c "import torch; print('torch', torch.__version__)" 2>&1
  echo "sim2.env:"; cat sim2.env; sha256sum sim2.patch correr.sh eval_reg2.py eval_dpreg2.py kpi_sim.py hacer_200.py plan_corridas.sh 2>&1; } > "$T/maquina.txt"
tar czf "resultados_$F.tar.gz" "$T" && rm -rf "$T"
echo "listo: $AQUI/resultados_$F.tar.gz ($(du -h "resultados_$F.tar.gz" | cut -f1))"
if [ "${1:-}" = checkpoints ]; then
  find corridas -name "am_checkpoint_*nodes.pt" -o -name "am_checkpoint_*nodes_best.pt" | grep -v "/precio_" | tar cf "checkpoints_$F.tar" -T -
  echo "listo: $AQUI/checkpoints_$F.tar ($(du -h "checkpoints_$F.tar" | cut -f1))"
fi
