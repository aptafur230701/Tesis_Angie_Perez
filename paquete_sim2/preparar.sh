#!/usr/bin/env bash
# Prepara, en la GPU alquilada, todo lo necesario para correr el plan de sim2 a partir de este clon (rama sim2).
#
#   git clone -b sim2 https://github.com/aptafur230701/Tesis_Angie_Perez.git
#   bash Tesis_Angie_Perez/paquete_sim2/preparar.sh
#
# Crea FUERA del clon, en la carpeta hermana "sim2_trabajo" (o en TRABAJO=/otra/ruta):
#   repo_sim2/      codigo de fb5884d con sim2.patch aplicado (sin .git y sin paquete_sim2)
#   repo_sim2_200/  copia de la anterior con la red de 200 hubs (hacer_200.py)
#   paquete_sim2/   scripts del tutor, sin modificar: desde esa carpeta se lanza todo lo demas. Ya trae en corridas/ los
#                   checkpoints de 100 hubs del tutor (los que antes iban por Drive), con sus huellas sha256
#
# El paquete NO puede vivir dentro del repo: correr.sh copia el repo completo en cada corrida y las copias se guardan en
# paquete_sim2/corridas/, asi que cada copia se intentaria copiar a si misma.
#
# No instala nada, no toca torch, no escribe fuera de TRABAJO y no corre ningun entrenamiento.
# Variables opcionales: TRABAJO (carpeta de trabajo), PYTHON (interprete, por defecto "python").
set -euo pipefail
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLON="$(dirname "$AQUI")"
TRABAJO="${TRABAJO:-$(dirname "$CLON")/sim2_trabajo}"
PY="${PYTHON:-python}"
ok()    { echo "[ok]    $*"; }
aviso() { echo "[aviso] $*"; }
fallo() { echo "[FALLO] $*" >&2; exit 1; }

echo "== 1. Comprobando que este clon es fb5884d + sim2.patch y nada mas =="
git -C "$CLON" rev-parse --is-inside-work-tree >/dev/null 2>&1 || fallo "$CLON no es un clon de git (clonalo con: git clone -b sim2 <url>)"
[ -z "$(git -C "$CLON" status --porcelain)" ] || fallo "el clon tiene cambios sin commitear; no se puede garantizar que sea el commit del tutor"
git -C "$CLON" merge-base --is-ancestor fb5884d HEAD 2>/dev/null || fallo "fb5884d no esta en la historia de esta rama"
cambiados=$(git -C "$CLON" diff --name-only fb5884d HEAD -- . ':!paquete_sim2' ':!README.md' ':!.gitignore' ':!preparar_servidor.sh' | wc -l)
if [ "${VERIFICAR_PARCHE:-1}" = 0 ]; then
  # Rama con cambios propios sobre sim2 (p. ej. sim3): el codigo se corre tal cual esta en el commit, sin exigir que sea
  # fb5884d + sim2.patch. Se avisa de lo que difiere para que quede en el log de la corrida.
  aviso "VERIFICAR_PARCHE=0: no se exige que el codigo sea fb5884d + sim2.patch. Archivos distintos de fb5884d ($cambiados):"
  git -C "$CLON" diff --name-only fb5884d HEAD -- . ':!paquete_sim2' ':!README.md' ':!.gitignore' ':!preparar_servidor.sh' | sed 's/^/           /'
  ok "commit $(git -C "$CLON" log -1 --format=%h): se usa tal cual"
else
  [ "$cambiados" -eq 8 ] || fallo "se esperaban 8 archivos distintos de fb5884d y hay $cambiados"
  diff <(git -C "$CLON" diff fb5884d HEAD -- . ':!paquete_sim2' ':!README.md' ':!.gitignore' ':!preparar_servidor.sh' | grep -v '^index ') <(grep -v '^index ' "$AQUI/sim2.patch") >/dev/null \
    || fallo "el codigo de la rama NO coincide con sim2.patch"
  ok "commit $(git -C "$CLON" log -1 --format=%h) = fb5884d + sim2.patch (8 archivos, identico al parche)"
fi

echo "== 2. Carpeta de trabajo: $TRABAJO =="
[ ! -e "$TRABAJO/repo_sim2" ] || fallo "ya existe $TRABAJO/repo_sim2. Para rehacerlo borra $TRABAJO a mano (cuidado: ahi quedan los resultados)"
"$PY" -c "import numpy, pandas" 2>/dev/null || fallo "'$PY' no tiene numpy y pandas (los necesita hacer_200.py): activa el entorno de Python del proyecto"
mkdir -p "$TRABAJO/repo_sim2"
git -C "$CLON" archive HEAD | tar -x -C "$TRABAJO/repo_sim2"
rm -rf "$TRABAJO/repo_sim2/paquete_sim2"
[ -e "$TRABAJO/paquete_sim2" ] || cp -a "$AQUI" "$TRABAJO/paquete_sim2"
ok "repo_sim2 (codigo parchado) y paquete_sim2 (scripts del tutor) creados"

echo "== 3. Red de 200 hubs (hacer_200.py sobre una copia) =="
cp -a "$TRABAJO/repo_sim2" "$TRABAJO/repo_sim2_200"
"$PY" "$TRABAJO/paquete_sim2/hacer_200.py" "$TRABAJO/repo_sim2_200"
hubs() { "$PY" -c "import pandas as pd,sys; print(pd.read_csv(sys.argv[1], index_col=0).shape[0])" "$1/datos/distance.csv"; }
h1=$(hubs "$TRABAJO/repo_sim2"); h2=$(hubs "$TRABAJO/repo_sim2_200")
[ "$h1" = 194 ] && [ "$h2" = 200 ] || fallo "se esperaban 194 y 200 hubs y hay $h1 y $h2"
grep -q "SIM_DURACION_H" "$TRABAJO/repo_sim2/config.py" && grep -q "SIM_DURACION_H" "$TRABAJO/repo_sim2_200/config.py" || fallo "el parche no esta en config.py"
ok "repo_sim2 tiene $h1 hubs y repo_sim2_200 tiene $h2; el parche esta aplicado en ambos"

echo "== 4. Checkpoints de 100 hubs del tutor =="
[ -f "$TRABAJO/paquete_sim2/checkpoints_100hubs.sha256" ] || fallo "falta checkpoints_100hubs.sha256 en el paquete"
(cd "$TRABAJO/paquete_sim2" && sha256sum -c --quiet checkpoints_100hubs.sha256) || fallo "los checkpoints de 100 hubs no coinciden con sus huellas"
ok "4 checkpoints de 100 hubs en $TRABAJO/paquete_sim2/corridas/ (K=3 y K=1.5, semillas 42 y 7), huellas verificadas"

echo "== 5. Entorno (solo informa, no instala nada) =="
"$PY" --version
"$PY" - <<'EOF'
import importlib
for m in ("torch", "numpy", "pandas", "scipy", "matplotlib", "openpyxl", "optuna", "pytest"):
    try:
        v = importlib.import_module(m).__version__
        print(f"[ok]    {m} {v}")
    except Exception:
        print(f"[aviso] falta {m}")
try:
    import torch
    print("[ok]    CUDA disponible:", torch.cuda.is_available())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"[ok]    GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
        if p.total_memory / 2**30 < 23:
            print("[aviso] menos de 24 GB: se recomienda una GPU de 24 GB o mas para 200 hubs")
except Exception:
    pass
EOF
libre=$(df -Pk "$TRABAJO" | awk 'NR==2 {printf "%d", $4 / 1048576}')
ok "disco libre en $TRABAJO: ${libre} GB"
[ "$libre" -ge 200 ] || aviso "menos de 200 GB libres: el plan completo ocupa unos 130 a 170 GB"
echo "   Si falta algo, instala SIN torch (el requirements fija torch==2.12.0 y en GPU va el torch con CUDA del servidor):"
echo "   pip install \$(grep -v -E '^(#|torch)' $TRABAJO/repo_sim2/requirements.txt | tr '\n' ' ')"

cat <<EOF

== Listo: codigo parchado, red de 200 hubs y checkpoints de 100 hubs, todo en su sitio ==
Todo lo siguiente se lanza desde la carpeta de trabajo:
  cd $TRABAJO/paquete_sim2
  export REPO=$TRABAJO/repo_sim2 REPO200=$TRABAJO/repo_sim2_200

Indicadores a 150 y 200 hubs (unas 3 horas; el resultado queda en kpi_sim.jsonl):
  nohup bash -c 'bash correr.sh indicadores 150 0; bash correr.sh indicadores 200 0' > indicadores.out 2>&1 &

Plan, fases 1 y 2 (con una sola GPU las cadenas van una tras otra):
  GPUS="0" FASES="1 2" nohup bash plan_corridas.sh > /dev/null 2>&1 &
  grep -E "FASE|FALLO" plan.log ; tail -n 15 plan.log

Prueba de instalacion, opcional (unos 25 minutos): GPUS="0" FASES=p bash plan_corridas.sh
  Para borrar sus restos NO borres corridas/ entero, porque ahi estan los checkpoints de 100 hubs:
  rm -rf corridas/N20_* corridas/N50_* hecho plan.log *.jsonl *.npz *.npy *.log
EOF
