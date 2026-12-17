#!/usr/bin/env bash
# Muestra en lenguaje claro como va el plan: que fase corre, que cadenas hay en esa fase, cuales tamanos ya terminaron,
# cual se esta entrenando (con su porcentaje, segundos por actualizacion y tiempo restante estimado) y que falta.
# Solo LEE: no toca el plan ni sus archivos.
#
#   bash progreso.sh            muestra el estado ahora
#   bash progreso.sh vigilar    lo reescribe en progreso.txt cada 10 minutos (INTERVALO_PROGRESO=segundos) hasta que el plan termina
#
# Se lanza junto con el plan con: bash lanzar_plan.sh   (ver README). Para verlo: cat progreso.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
L=plan.log

# numero | tamanos que entrena | valores de K | P | semillas | tamanos que evalua | descripcion   (igual que plan_corridas.sh)
FASES=(
  "1|150 200|3|0.8|42 7|150 200|memoria fuerte (K=3), regimenes de 5 dias (P=0.8), desde los modelos de 100 hubs"
  "2|150 200|1.5|0.8|42 7|150 200|memoria media (K=1.5), regimenes de 5 dias (P=0.8), desde los modelos de 100 hubs"
  "3|20 50 100 150 200|3 1.5|0.9|42 7|100 150 200|regimenes largos de 10 dias (P=0.9), cadena completa"
  "4|20 50 100 150 200|3 1.5|0.5|42 7|100 150 200|regimenes cortos de 2 dias (P=0.5), cadena completa"
  "5|20 50 100 150|0|0.8|42 7|50 100 150|control sin memoria (K=0), cadena hasta 150 hubs"
  "6|20 50 100 150 200|3|0.8|1 2 3|100 150 200|K=3, P=0.8, tres semillas mas (1, 2 y 3), cadena completa"
  "7|20 50 100 150 200|1.5|0.8|1 2 3|100 150 200|K=1.5, P=0.8, tres semillas mas (1, 2 y 3), cadena completa"
  "8|20 50 100 150 200|3 1.5|0.65|42 7|100 150 200|regimenes de unos 3 dias (P=0.65), cadena completa"
)

epoch() { date -d "$1" +%s 2>/dev/null || echo 0; }
dur() {  # segundos -> texto
  local s=${1%.*}; [ -z "$s" ] && s=0; [ "$s" -lt 0 ] && s=0
  if [ "$s" -ge 3600 ]; then printf '%d h %02d min' $((s / 3600)) $(((s % 3600) / 60))
  elif [ "$s" -ge 60 ]; then printf '%d min' $((s / 60)); else printf '%d s' "$s"; fi
}
activo() {  # hay un proceso cuya linea de comandos empieza con "$1" (por ejemplo "bash plan_corridas.sh")
  if command -v pgrep > /dev/null 2>&1; then pgrep -f "^$1" > /dev/null 2>&1; return; fi
  local f c
  for f in /proc/[0-9]*/cmdline; do
    c=$(tr '\0' ' ' < "$f" 2>/dev/null) || continue
    case "$c" in "$1"*) return 0;; esac
  done
  return 1
}
en_marcha() { activo "bash plan_corridas.sh"; }
ahora() { date +%s; }

paso_entrena() {  # N K P SEMILLA -> una linea que empieza por: terminado | pendiente | FALLO | en curso | interrumpido
  local N=$1 K=$2 P=$3 S=$4 m="hecho/entrena_N$1_K$2_p$3_s$4" clave ult ini fin gpu f x total pct seg val falta t0 extra
  clave="entrena N=$N K=$K P=$P semilla=$S"
  ult=$(grep -E "$clave( |:)" "$L" 2>/dev/null | tail -n 1)
  ini=$(grep -E "$clave .*inicio" "$L" 2>/dev/null | tail -n 1)
  gpu=$(echo "$ini" | sed -n 's/.*GPU=\([0-9]*\).*/\1/p')
  f="entrena_N${N}_K${K}_p${P}_s${S}.log"
  if [ -f "$m" ]; then
    fin=$(grep -E "$clave: listo" "$L" 2>/dev/null | tail -n 1)
    if [ -n "$ini" ] && [ -n "$fin" ]; then
      t0=$(( $(epoch "${fin:0:19}") - $(epoch "${ini:0:19}") ))
      echo "terminado (tardo $(dur "$t0"))"
    else echo "terminado"; fi
    return
  fi
  case "$ult" in
    "") echo "pendiente";;
    *FALLO*) echo "FALLO (ver $f)";;
    *listo*) echo "terminado";;
    *)
      t0=$(epoch "${ini:0:19}"); extra="lleva $(dur $(( $(ahora) - t0 )))"; [ -n "$gpu" ] && extra="GPU $gpu, $extra"
      if ! en_marcha; then echo "interrumpido (el plan no esta en marcha; $extra)"; return; fi
      x=$(grep -E "update +[0-9]+/[0-9]+" "$f" 2>/dev/null | tail -n 1 | sed -n 's/.*update *\([0-9]\+\)\/\([0-9]\+\).*/\1 \2/p')
      if [ -z "$x" ]; then echo "en curso, arrancando (preparando el entrenamiento; $extra)"; return; fi
      set -- $x; pct=$(( 100 * $1 / $2 ))
      seg=$(grep "tiempos/update" "$f" 2>/dev/null | tail -n 1 | sed -n 's/.*total \([0-9.]\+\)s.*/\1/p')
      val=$(grep -o "val margen=[-0-9]*" "$f" 2>/dev/null | tail -n 1 | sed 's/val margen=//')
      falta=""; [ -n "$seg" ] && falta=" | faltan unas $(dur "$(awk -v r=$(( $2 - $1 )) -v s="$seg" 'BEGIN{printf "%d", r*s}')") (a $seg s por update)"
      echo "en curso: update $1 de $2 ($pct %)$falta | $extra${val:+ | margen de validacion $val USD}";;
  esac
}

paso_evalua() {  # N K P "SEMILLAS" -> terminada | pendiente | FALLO | en curso | interrumpida
  local N=$1 K=$2 P=$3 S=$4 m ln resto f ini t0
  m="hecho/evalua_N${N}_K${K}_p${P}_$(echo $S | tr ' ' '-')"
  [ -f "$m" ] && { echo "terminada"; return; }
  ln=$(grep -nE "evalua N=$N K=$K P=$P semillas=\[$S\] " "$L" 2>/dev/null | tail -n 1 | cut -d: -f1)
  [ -z "$ln" ] && { echo "pendiente"; return; }
  resto=$(tail -n +$((ln + 1)) "$L" | grep -E "evalua N=$N K=$K P=$P( |:)" | head -n 1)
  case "$resto" in
    *FALLO*) echo "FALLO (ver eval_*_N${N}_K${K}_p${P}*.log)";;
    *listo*) echo "terminada";;
    *)
      ini=$(sed -n "${ln}p" "$L"); t0=$(epoch "${ini:0:19}")
      if ! en_marcha; then echo "interrumpida (el plan no esta en marcha)"; return; fi
      f=$(ls -t "eval_reg_N${N}_K${K}_p${P}.log" eval_dpreg_N${N}_K${K}_p${P}_lag*.log 2>/dev/null | head -n 1)
      echo "en curso: lleva $(dur $(( $(ahora) - t0 )))${f:+ | ultima linea del log: $(grep -v '^[[:space:]]*$' "$f" | tail -n 1 | cut -c1-70 | sed 's/^ *//')}";;
  esac
}

render() {
  local linea n ent Ks P Ss eva desc estado terminadas=0 actual="" K S N r ter cur pen fal hecho_n total_n
  echo "PROGRESO DEL PLAN DE 8 FASES   ($(date '+%F %T'))"
  echo
  if en_marcha; then estado="EN MARCHA"
  elif grep -q "plan terminado" "$L" 2>/dev/null; then estado="TERMINADO"
  else estado="DETENIDO: no hay ningun plan corriendo (si no ha terminado, volver a lanzar el mismo comando)"; fi
  echo "Plan: $estado"
  [ -f "$L" ] || { echo "Todavia no hay plan.log: el plan no ha arrancado."; return; }
  echo
  echo "Fases:"
  for linea in "${FASES[@]}"; do
    IFS='|' read -r n ent Ks P Ss eva desc <<< "$linea"
    if grep -q "FASE $n terminada" "$L"; then r="terminada"; terminadas=$((terminadas + 1))
    elif grep -q "===== FASE $n:" "$L"; then r="EN CURSO"; [ -z "$actual" ] && actual=$linea
    else r="pendiente"; fi
    printf '  Fase %s  %-10s %s\n' "$n" "$r" "$desc"
  done
  echo "  -> $terminadas de 8 fases terminadas"
  if [ -z "$actual" ]; then
    echo; [ "$terminadas" -eq 8 ] && echo "Las 8 fases terminaron." || echo "Todavia no empieza ninguna fase (o el plan esta arrancando)."
  else
    IFS='|' read -r n ent Ks P Ss eva desc <<< "$actual"
    echo; echo "================ FASE $n EN DETALLE ================"
    echo "$desc"
    echo
    echo "ENTRENAMIENTOS (cada cadena entrena sus tamanos en orden; cada tamano parte del anterior)"
    for K in $Ks; do for S in $Ss; do
      ter=""; cur=""; pen=""; fal=""; hecho_n=0; total_n=0
      for N in $ent; do
        r=$(paso_entrena "$N" "$K" "$P" "$S"); total_n=$((total_n + 1))
        case "$r" in
          terminado*) ter="$ter $N"; hecho_n=$((hecho_n + 1));;
          pendiente*) pen="$pen $N";;
          FALLO*)     fal="$fal  $N hubs: $r";;
          *)          cur="$cur     ahora, $N hubs: $r"$'\n';;
        esac
      done
      echo
      echo "  Cadena K=$K, semilla $S   ($hecho_n de $total_n tamanos terminados)"
      [ -n "$ter" ] && echo "     terminados: ${ter# } hubs"
      [ -n "$cur" ] && printf '%s' "$cur"
      [ -n "$fal" ] && echo "     FALLO:$fal"
      [ -n "$pen" ] && echo "     pendientes: ${pen# } hubs"
    done; done
    echo
    echo "EVALUACIONES (empiezan cuando terminan los entrenamientos de la fase)"
    for K in $Ks; do for N in $eva; do
      printf '  K=%s, %3s hubs: %s\n' "$K" "$N" "$(paso_evalua "$N" "$K" "$P" "$Ss")"
    done; done
  fi
  echo
  if grep -q "FALLO" "$L"; then echo "FALLOS REGISTRADOS (los logs van dentro del paquete de resultados):"; grep "FALLO" "$L" | tail -n 5 | sed 's/^/  /'; echo; fi
  echo "Ultimo evento del plan:"; tail -n 1 "$L" | sed 's/^/  /'
}

vista() {  # vista en vivo: en una terminal se refresca la pantalla; en un archivo (por ejemplo la salida de un trabajo) se agrega una foto cada 10 min
  local terminal=0; { [ -t 1 ] || [ "${VISTA_TERMINAL:-0}" = 1 ]; } && terminal=1
  while true; do
    if [ "$terminal" = 1 ]; then printf '\033[H\033[2J'; fi
    render
    if ! en_marcha; then
      echo
      if activo "bash empacar_por_fase.sh"; then echo "Esperando a que se arme el ultimo paquete de resultados..."; while activo "bash empacar_por_fase.sh"; do sleep 5; done; fi
      echo "El plan ya no esta en marcha: se cierra esta vista."; break
    fi
    echo
    if [ "$terminal" = 1 ]; then echo "(se actualiza cada ${INTERVALO_VER:-30} s. Ctrl-C cierra SOLO esta vista: el plan sigue corriendo. Para volver a verla: bash progreso.sh vivo)"; sleep "${INTERVALO_VER:-30}"
    else echo "------------------------------------------------------------"; sleep "${INTERVALO_PROGRESO:-600}"; fi
  done
}

case "${1:-}" in
  vivo) vista;;
  vigilar)
    while true; do
      render > progreso.txt.tmp 2>&1 && mv -f progreso.txt.tmp progreso.txt
      if ! en_marcha && grep -q "plan terminado" "$L" 2>/dev/null; then break; fi
      sleep "${INTERVALO_PROGRESO:-600}"
    done;;
  *) render;;
esac
