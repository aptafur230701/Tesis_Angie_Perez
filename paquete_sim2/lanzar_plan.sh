#!/usr/bin/env bash
# Lanza TODO con un solo comando, desde esta carpeta:
#   1. el plan de las 8 fases (plan_corridas.sh)
#   2. el vigilante que arma un paquete de resultados al terminar cada fase (empacar_por_fase.sh)
#   3. el vigilante que escribe el progreso en progreso.txt cada 10 minutos (progreso.sh)
#
#   export REPO=... REPO200=...                      (ver README, paso 4.3)
#   GPUS="0" bash lanzar_plan.sh                     (o GPUS="0 1 2 3" HILOS=4 bash lanzar_plan.sh; FASES="1" para una sola fase)
#
# Despues de lanzar, se queda mostrando el progreso en vivo (Ctrl-C cierra solo la vista; SIN_VISTA=1 para no mostrarla).
# Es seguro volver a lanzarlo con el mismo comando despues de un corte: no duplica lo que ya esta corriendo y el plan no repite
# lo terminado. Para volver a ver el estado:  bash progreso.sh vivo   (o:  cat progreso.txt)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${REPO:?define REPO (ver README, paso 4.3)}"; : "${REPO200:?define REPO200 (ver README, paso 4.3)}"

activo() {  # hay un proceso cuya linea de comandos empieza con "$1" (por ejemplo "bash plan_corridas.sh")
  if command -v pgrep > /dev/null 2>&1; then pgrep -f "^$1" > /dev/null 2>&1; return; fi
  local f c
  for f in /proc/[0-9]*/cmdline; do
    c=$(tr '\0' ' ' < "$f" 2>/dev/null) || continue
    case "$c" in "$1"*) return 0;; esac
  done
  return 1
}

if activo "bash plan_corridas.sh"; then
  echo "YA HAY UN PLAN EN MARCHA: no se lanza otro (dos planes sobre la misma carpeta se pisan los archivos)."
  echo "Para ver como va:  bash progreso.sh"; exit 1
fi

lanza() {  # lanza en segundo plano y aparte de la terminal: cerrar la vista con Ctrl-C no detiene nada
  if command -v setsid > /dev/null 2>&1; then setsid nohup "$@"; else nohup "$@"; fi
}
lanza bash plan_corridas.sh > /dev/null 2>&1 &
echo "plan lanzado"
if activo "bash empacar_por_fase.sh"; then echo "el vigilante de paquetes ya estaba corriendo"
else lanza bash empacar_por_fase.sh > empacar_por_fase.log 2>&1 & echo "vigilante de paquetes lanzado"; fi
if activo "bash progreso.sh"; then echo "el vigilante de progreso ya estaba corriendo"
else lanza bash progreso.sh vigilar > /dev/null 2>&1 & echo "vigilante de progreso lanzado"; fi
sleep 3
if [ "${SIN_VISTA:-0}" = 1 ]; then echo "Listo. Para ver el progreso:  bash progreso.sh vivo   (o: cat progreso.txt)"; exit 0; fi
echo "Mostrando el progreso. Ctrl-C cierra SOLO esta vista: el plan sigue corriendo."; sleep 2
exec bash progreso.sh vivo
