#!/usr/bin/env bash
# Corridas del simulador corregido (sim2). Ver LEEME.md. Para el plan completo usar plan_corridas.sh.
#
#   REPO=/ruta/repo_sim2 [REGIMEN_P=0.8] bash correr.sh entrena N K SEMILLA GPU [FUENTE]
#   REPO=/ruta/repo_sim2 [REGIMEN_P=0.8] bash correr.sh evalua  N K M GPU "SEMILLAS"
#   REPO=/ruta/repo_sim2 bash correr.sh indicadores N GPU
#
#   N          numero de hubs (20, 50, 100, 150, 200). Para 200 se usa REPO200: la copia ampliada con hacer_200.py
#   K          fuerza de los regimenes del mercado: 0 (mercado de la tesis), 1.5 (persistencia medida en los datos), 3
#   REGIMEN_P  persistencia diaria del regimen: 0.5, 0.65, 0.8 (por defecto) o 0.9 = regimenes de 48, 69, 120 o 240 h
#   FUENTE     tamano del que parte el transfer (por defecto la cadena: 50<-20, 100<-50, 150<-100, 200<-150)
#   M          escenarios de la comparacion contra la DP con regimen (0 = no hacerla)
#
# Cada corrida de entrenamiento vive en su propia copia del repo: corridas/N<N>_K<K>_p<P>_s<SEMILLA>/
set -euo pipefail
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${REPO:?define REPO con la ruta del repo ya parchado (ver LEEME.md)}"
if [ "${2:-}" = 200 ]; then : "${REPO200:?para 200 hubs define REPO200 (copia del repo ampliada con hacer_200.py)}"; REPO="$REPO200"; fi
set -a; . "$AQUI/sim2.env"; set +a
P="${REGIMEN_P:-0.8}"
export SIM_REPO="$REPO" SIM_TAG="sim2p$P" REGIMEN_P="$P"
CORR="$AQUI/corridas"; mkdir -p "$CORR"
PY="${PYTHON:-python}"

fuente_de() { case $1 in 50) echo 20;; 100) echo 50;; 150) echo 100;; 194|200) echo 150;; *) echo 0;; esac; }
semilla_mercado() { case $1 in 42) echo 20260;; 7) echo 7007;; *) echo $((20260 + $1));; esac; }

case "${1:-}" in
entrena)
  N=$2; K=$3; S=$4; GPU=$5; F=${6:-$(fuente_de "$N")}
  d="$CORR/N${N}_K${K}_p${P}_s$S"
  [ -d "$d" ] || cp -a "$REPO" "$d"
  mkdir -p "$d/checkpoints"
  extra=()
  if [ "$F" != 0 ]; then
    [ -f "$d/checkpoints/am_checkpoint_${F}nodes.pt" ] || cp "$CORR/N${F}_K${K}_p${P}_s$S/checkpoints/am_checkpoint_${F}nodes.pt" "$d/checkpoints/" \
      || { echo "falta el checkpoint de $F hubs (K=$K, P=$P, semilla $S): entrenalo antes o copialo a $d/checkpoints/"; exit 1; }
    extra+=("FUENTE_$N=$F")
  fi
  # Ahorro de memoria (mismo gradiente; probado a 100 hubs en 8 GB). Con SIN_AHORRO=1 corre el camino original de la tesis.
  if [ "$N" -ge 50 ] && [ "${SIN_AHORRO:-0}" != 1 ]; then
    extra+=(ROLLOUT_GRAFO=0 "ROLLOUT_TANDAS=${TANDAS:-8}" "PPO_MICRO=${MICRO:-4}" "CRITICO_DIV=${MICRO:-4}" COMPILAR_PPO=0 TRANS_CPU=1)
  fi
  cd "$d"
  env CUDA_VISIBLE_DEVICES="$GPU" SEED="$S" MARKET_SEED_TRAIN="$(semilla_mercado "$S")" REGIMEN_K="$K" SOLO_ENTRENAR=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${extra[@]}" NODOS="$N" bash correr_gpu.sh \
      > "$AQUI/entrena_N${N}_K${K}_p${P}_s$S.log" 2>&1
  echo "listo: $d/checkpoints/am_checkpoint_${N}nodes_best.pt"
  ;;
evalua)
  N=$2; K=$3; M=$4; GPU=$5; args=()
  for S in $6; do
    c="$CORR/N${N}_K${K}_p${P}_s$S/checkpoints/am_checkpoint_${N}nodes_best.pt"
    if [ -f "$c" ]; then args+=("drl_s$S=$c"); else echo "aviso: no esta $c"; fi
  done
  cd "$AQUI"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" eval_reg2.py "$N" "$K" "${args[@]}" 2>&1 | tee "eval_reg_N${N}_K${K}_p$P.log"
  if [ "$K" != 0 ] && [ "$M" -gt 0 ]; then
    for LAG in ${ATRASOS:-0 1}; do
      CUDA_VISIBLE_DEVICES="$GPU" DPREG_LAG=$LAG "$PY" eval_dpreg2.py "$N" "$K" "$M" "${args[@]}" 2>&1 | tee "eval_dpreg_N${N}_K${K}_p${P}_lag$LAG.log"
    done
  fi
  ;;
indicadores)
  cd "$AQUI"
  CUDA_VISIBLE_DEVICES="$3" "$PY" kpi_sim.py "$REPO" "$2" "${S_DP:-150}" "${M_KPI:-300}" "sim2-N$2" 2>&1 | tail -1
  ;;
*) sed -n 2,14p "$0";;
esac
