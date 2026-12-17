#!/usr/bin/env bash
# Vigila plan.log y, al terminar cada fase del plan, arma UN solo paquete con todo lo que hay que enviar. No toca nada del plan.
#
#   nohup bash empacar_por_fase.sh > empacar_por_fase.log 2>&1 &      (desde esta carpeta, junto al plan)
#
# Al terminar cada fase corre empacar_resultados.sh y junta lo que genera en un unico archivo:
#
#   paquete_fase<n>_<fecha>.tar
#       resultados_<fecha>.tar.gz     resultados, bitacoras, tiempos y curvas (acumulado: incluye las fases anteriores)
#       checkpoints_<fecha>.tar       checkpoints entrenados hasta ese momento (acumulado). SOLO en la fase 2 y en la 8 (o el final)
#       resumen_plan.txt              grep -E "inicio|listo|FASE|FALLO" plan.log: que fases terminaron, cuales fallaron y cuanto tardo cada una
#
# Los checkpoints son pesados: se incluyen solo cuando el plan lo pide (despues de la fase 2 y al terminar todo), para no acumular disco.
# Si el plan termina sin que la fase 8 haya llegado a empacarse (por ejemplo se corrio solo una parte con FASES=...), arma
# paquete_final_<fecha>.tar, con checkpoints. Cada empaque queda marcado en hecho_empaque/: si se corta y se vuelve a lanzar, no repite los ya hechos.
# Se detiene solo cuando ve "plan terminado" en plan.log. Si el plan se corta y se relanza, relanzar tambien este script.
# Si un empaque falla, deja hecho_empaque/fase_<n>.fallo y el mensaje en la salida; no reintenta (empacar a mano: bash empacar_resultados.sh checkpoints).
# Enviar el paquete sigue siendo manual (el correo y Drive no se automatizan).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p hecho_empaque

empaca() {  # nombre_de_la_marca etiqueta_del_paquete con_checkpoints(si|no)
  local marca=$1 etiqueta=$2 con=$3 ref F R C="" P
  ref="hecho_empaque/.ref_$marca"; touch "$ref"
  if [ "$con" = si ]; then bash empacar_resultados.sh checkpoints; else bash empacar_resultados.sh; fi
  [ $? -eq 0 ] || { echo "$(date '+%F %T') FALLO: empacar_resultados.sh termino con error"; touch "hecho_empaque/$marca.fallo"; return 1; }
  R=$(find . -maxdepth 1 -name 'resultados_*.tar.gz' -newer "$ref" | sort | tail -n 1)
  [ "$con" = si ] && C=$(find . -maxdepth 1 -name 'checkpoints_*.tar' -newer "$ref" | sort | tail -n 1)
  if [ -z "$R" ] || { [ "$con" = si ] && [ -z "$C" ]; }; then echo "$(date '+%F %T') FALLO: no aparecen los archivos nuevos de empacar_resultados.sh"; touch "hecho_empaque/$marca.fallo"; return 1; fi
  grep -E "inicio|listo|FASE|FALLO" plan.log > resumen_plan.txt 2>/dev/null
  F=$(date +%F_%H%M); P="paquete_${etiqueta}_$F.tar"
  if tar cf "$P" "$R" ${C:+"$C"} resumen_plan.txt && tar tf "$P" > /dev/null; then
    rm -f "$R" ${C:+"$C"} resumen_plan.txt
    touch "hecho_empaque/$marca"
    echo "$(date '+%F %T') listo: $PWD/$P ($(du -h "$P" | cut -f1))"
  else
    rm -f "$P"; echo "$(date '+%F %T') FALLO: no se pudo armar $P; quedan $R $C sueltos"; touch "hecho_empaque/$marca.fallo"; return 1
  fi
}

while true; do
  for n in 1 2 3 4 5 6 7 8; do
    [ -f "hecho_empaque/fase_$n" ] && continue
    [ -f "hecho_empaque/fase_$n.fallo" ] && continue
    if grep -q "FASE $n terminada" plan.log 2>/dev/null; then
      echo "$(date '+%F %T') fase $n terminada: empacando"
      if [ "$n" = 2 ] || [ "$n" = 8 ]; then empaca "fase_$n" "fase$n" si; else empaca "fase_$n" "fase$n" no; fi
    fi
  done
  if grep -q "plan terminado" plan.log 2>/dev/null; then
    if [ ! -f hecho_empaque/fase_8 ] && [ ! -f hecho_empaque/final ] && [ ! -f hecho_empaque/final.fallo ]; then
      echo "$(date '+%F %T') plan terminado: empacando"
      empaca final final si
    fi
    break
  fi
  sleep "${INTERVALO:-300}"
done
echo "$(date '+%F %T') listo: no queda nada por empacar"
