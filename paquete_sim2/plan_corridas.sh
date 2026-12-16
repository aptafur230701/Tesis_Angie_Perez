#!/usr/bin/env bash
# Plan completo de corridas, por fases y en orden de prioridad. Se puede cortar y volver a lanzar: lo terminado no se repite.
#
#   REPO=/ruta/repo_sim2 REPO200=/ruta/repo_sim2_200 GPUS="0 1" nohup bash plan_corridas.sh > /dev/null 2>&1 &
#
#   GPUS     indices de las GPU a usar (una cadena de entrenamiento por GPU a la vez). Por defecto "0".
#   FASES    fases a correr, en orden. Por defecto todas: "1 2 3 4 5 6 7 8". FASES=p es una prueba corta de instalacion.
#   M150, M200, M100   escenarios contra la DP con regimen por tamano (por defecto 300, 300 y 300).
#
# El avance queda en plan.log. Al terminar cada fase: bash empacar_resultados.sh y enviar el archivo.
set -uo pipefail
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$AQUI"
: "${REPO:?define REPO}"; : "${REPO200:?define REPO200}"
read -r -a G <<< "${GPUS:-0}"
L="$AQUI/plan.log"; mkdir -p hecho
nota() { echo "$(date '+%F %T') $*" >> "$L"; }

cadena() {  # GPU K P SEMILLA TAMANOS...   entrena en orden; se detiene en el primer fallo
  local gpu=$1 K=$2 P=$3 S=$4; shift 4
  for N in "$@"; do
    local m="hecho/entrena_N${N}_K${K}_p${P}_s$S"
    [ -f "$m" ] && continue
    nota "entrena N=$N K=$K P=$P semilla=$S GPU=$gpu: inicio"
    if REGIMEN_P=$P bash correr.sh entrena "$N" "$K" "$S" "$gpu" >> "$L" 2>&1; then
      touch "$m"; nota "entrena N=$N K=$K P=$P semilla=$S: listo"
    else
      nota "FALLO entrena N=$N K=$K P=$P semilla=$S (ver entrena_N${N}_K${K}_p${P}_s$S.log)"; return 1
    fi
  done
}

evalua() {  # GPU N K P "SEMILLAS"
  local gpu=$1 N=$2 K=$3 P=$4 S=$5 M
  case $N in 200) M=${M200:-300};; 150) M=${M150:-300};; *) M=${M100:-300};; esac
  local m="hecho/evalua_N${N}_K${K}_p${P}_$(echo $S | tr ' ' '-')"
  [ -f "$m" ] && return 0
  nota "evalua N=$N K=$K P=$P semillas=[$S] M=$M GPU=$gpu: inicio"
  if REGIMEN_P=$P bash correr.sh evalua "$N" "$K" "$M" "$gpu" "$S" >> "$L" 2>&1; then touch "$m"; nota "evalua N=$N K=$K P=$P: listo"
  else nota "FALLO evalua N=$N K=$K P=$P (ver eval_*_N${N}_K${K}_p${P}*.log)"; fi
}

en_paralelo() {  # lineas "funcion args..." por la entrada estandar; reparte entre las GPU, una tarea por GPU a la vez
  local i=0 linea; local -a colas
  while IFS= read -r linea; do [ -z "$linea" ] && continue; colas[$((i % ${#G[@]}))]+="$linea"$'\n'; i=$((i + 1)); done
  for j in "${!G[@]}"; do
    ( while IFS= read -r linea; do [ -z "$linea" ] && continue; set -- $linea; f=$1; shift; "$f" "${G[$j]}" "$@"; done <<< "${colas[$j]:-}" ) &
  done
  wait
}

fase() {  # NUMERO "descripcion" TAMANOS_ENTRENA TAMANOS_EVALUA "K..." P "SEMILLAS"
  local n=$1 desc=$2 ent=$3 eva=$4 Ks=$5 P=$6 Ss=$7
  nota "===== FASE $n: $desc ====="
  for K in $Ks; do for S in $Ss; do echo "cadena $K $P $S $ent"; done; done | en_paralelo
  local i=0
  for K in $Ks; do for N in $eva; do
    ( evalua "${G[$((i % ${#G[@]}))]}" "$N" "$K" "$P" "$Ss" ) &
    i=$((i + 1)); [ $((i % ${#G[@]})) = 0 ] && wait
  done; done
  wait
  nota "===== FASE $n terminada: corre 'bash empacar_resultados.sh' y envia el archivo ====="
}

for f in ${FASES:-1 2 3 4 5 6 7 8}; do
  case $f in
    p) export UPDATES_OVERRIDE="20:30,50:4" EVAL_M=100 M100=5   # prueba de instalacion: unos 15 minutos
       fase p "prueba corta de instalacion (20 y 50 hubs, pocas actualizaciones)" "20 50" "20" "3" 0.8 "42 7";;
    1) fase 1 "K=3, regimen de 120 h, 150 y 200 hubs (parte de los checkpoints de 100 hubs)" "150 200" "150 200" "3"     0.8 "42 7";;
    2) fase 2 "K=1.5, regimen de 120 h, 150 y 200 hubs (parte de los checkpoints de 100 hubs)" "150 200" "150 200" "1.5" 0.8 "42 7";;
    3) fase 3 "regimen de 240 h (P=0.9), cadena completa desde 20 hubs" "20 50 100 150 200" "100 150 200" "3 1.5" 0.9 "42 7";;
    4) fase 4 "regimen de 48 h (P=0.5), cadena completa desde 20 hubs"  "20 50 100 150 200" "100 150 200" "3 1.5" 0.5 "42 7";;
    5) fase 5 "control sin memoria (K=0), cadena desde 20 hasta 150 hubs" "20 50 100 150" "50 100 150" "0" 0.8 "42 7";;
    6) fase 6 "tres semillas mas con K=3 y regimen de 120 h, cadena completa" "20 50 100 150 200" "100 150 200" "3" 0.8 "1 2 3";;
    7) fase 7 "tres semillas mas con K=1.5 y regimen de 120 h, cadena completa" "20 50 100 150 200" "100 150 200" "1.5" 0.8 "1 2 3";;
    8) fase 8 "regimen de 69 h (P=0.65), cadena completa desde 20 hubs" "20 50 100 150 200" "100 150 200" "3 1.5" 0.65 "42 7";;
  esac
done
nota "plan terminado"
