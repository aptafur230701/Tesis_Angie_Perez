#!/usr/bin/env bash
# preparar_servidor.sh — deja una instancia alquilada (vast.ai u otra) lista para correr el plan de sim2 desde este clon.
#
#   git clone -b sim2 https://github.com/aptafur230701/Tesis_Angie_Perez.git
#   cd Tesis_Angie_Perez
#   bash preparar_servidor.sh                 # prepara y comprueba; al final imprime el comando de lanzamiento
#   PRUEBA=1 bash preparar_servidor.sh        # ademas, la prueba corta de instalacion (unos 10 a 25 min) y borra sus restos
#   LANZAR=1 bash preparar_servidor.sh        # ademas, lanza el plan (FASES, por defecto la 1) en segundo plano
#
# Pasos, en este orden (se detiene en el primer [FALLO]):
#   1. Instala las dependencias SIN tocar el torch de la imagen (el requirements fija torch==2.12.0; en GPU va el torch con
#      CUDA que traiga la imagen).
#   2. Comprueba las GPU: que torch las vea, que su torch tenga kernels para la arquitectura (RTX 5090 = sm_120) y que una
#      multiplicacion pequena corra en cada GPU en float32, fp16 y bf16.
#   3. Corre paquete_sim2/preparar.sh: verifica el codigo contra sim2.patch y crea ../sim2_trabajo (repo_sim2, repo_sim2_200
#      con la red de 200 hubs, y paquete_sim2 con los checkpoints de 100 hubs verificados por sha256).
#   4. Comprueba que el codigo de repo_sim2 importa y guarda el entorno de la corrida en ../sim2_trabajo/entorno_corrida.env.
#   5. Con PRUEBA=1, la prueba corta del README (4.4). 6. Con LANZAR=1, lanza el plan.
#
# PRECISION (importante): el plan original entrena en fp16 con GradScaler. En la V100 de la corrida anterior dos cadenas
# murieron con "probability tensor contains either inf, nan or element < 0" en el muestreo del rollout (la causa no se
# pudo confirmar: no quedaron los logs). El limite de fp16 es 65504 en cualquier GPU, asi que una GPU nueva no lo evita.
# bf16 tiene el rango de float32 y no desborda, pero con 8x menos mantisa: cambia la numerica del entrenamiento. Por eso es
# una variable y queda escrita en cada entrena_*.log ("Precision mixta : ..."):
#   PRECISION=bf16   (por defecto) PRECISION_MIXTA_DTYPE=bf16; sin GradScaler. Solo Ampere o posterior (la 5090 lo es).
#   PRECISION=fp16   lo del plan original.
#   PRECISION=fp32   PRECISION_MIXTA=0: sin precision mixta. Lo mas robusto, pero mas lento (sin medir).
# La evaluacion contra la DP corre siempre en float32 (config.py). Una vez elegida, NO la cambies a mitad del plan.
#
# Otras variables opcionales: PYTHON (por defecto "python"), TRABAJO (carpeta de trabajo; por defecto ../sim2_trabajo),
#   FASES (por defecto "1"), GPUS (por defecto "0 1", o "0" si solo hay una; la fase 1 tiene 2 cadenas), HILOS (nucleos de CPU
#   por cadena; por defecto los nucleos asignados / numero de GPU).
# Si se corta la conexion o hay que relanzar, usa el MISMO comando que imprime el final (carga entorno_corrida.env): asi la
# precision y el reparto de hilos no cambian entre lanzamientos.

set -euo pipefail

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$AQUI"
PYTHON="${PYTHON:-python}"
TRABAJO="${TRABAJO:-$(dirname "$AQUI")/sim2_trabajo}"
PRECISION="${PRECISION:-bf16}"
FASES="${FASES:-1}"
export PYTHON TRABAJO PYTHONDONTWRITEBYTECODE=1    # sin __pycache__: preparar.sh exige el clon sin cambios

ok()    { echo "[ok]    $*"; }
aviso() { echo "[aviso] $*"; }
fallo() { echo "[FALLO] $*" >&2; exit 1; }

case "$PRECISION" in
  bf16) PRECISION_ENV="PRECISION_MIXTA_DTYPE=bf16";;
  fp16) PRECISION_ENV="PRECISION_MIXTA_DTYPE=fp16";;
  fp32) PRECISION_ENV="PRECISION_MIXTA=0";;
  *) fallo "PRECISION=$PRECISION: usa bf16, fp16 o fp32";;
esac

echo "== 1. Dependencias (sin torch) =="
REQ="$(mktemp)"
grep -v -E '^(torch|#)' requirements.txt > "$REQ"
"$PYTHON" -m pip install -r "$REQ"
rm -f "$REQ"
"$PYTHON" -c "import torch" 2>/dev/null \
  || fallo "'$PYTHON' no tiene torch. Usa una imagen con PyTorch y una CUDA <= la \"Max CUDA\" de la maquina, o:
         $PYTHON -m pip install torch --index-url https://download.pytorch.org/whl/cu130    (o cu128)"
ok "dependencias instaladas"

echo "== 2. GPU =="
NG=$("$PYTHON" -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
[ "$NG" -ge 1 ] || fallo "torch no ve ninguna GPU. Usa una imagen con CUDA <= la \"Max CUDA\" de la maquina (nvidia-smi la muestra)"
if [ -z "${GPUS:-}" ]; then if [ "$NG" -ge 2 ]; then GPUS="0 1"; else GPUS="0"; fi; fi
read -r -a LISTA_GPUS <<< "$GPUS"
"$PYTHON" - "$GPUS" "$PRECISION" <<'PY'
import sys
import torch

gpus = [int(x) for x in sys.argv[1].split()]
precision = sys.argv[2]
print(f"[ok]    torch {torch.__version__} | CUDA {torch.version.cuda} | GPU visibles: {torch.cuda.device_count()}")
arquitecturas = torch.cuda.get_arch_list()
for g in gpus:
    if g >= torch.cuda.device_count():
        sys.exit(f"[FALLO] la GPU {g} no existe (torch ve {torch.cuda.device_count()})")
    p = torch.cuda.get_device_properties(g)
    cap = torch.cuda.get_device_capability(g)
    gb = p.total_memory / 2**30
    print(f"[ok]    GPU {g}: {p.name}, {gb:.0f} GB, capacidad {cap[0]}.{cap[1]}")
    if gb < 23:
        print("[aviso] menos de 24 GB: el README pide 24 GB o mas")
    sm = "sm_%d%d" % cap
    if sm not in arquitecturas:
        print(f"[aviso] {sm} no esta en las arquitecturas de este torch {arquitecturas}: compilaria PTX al vuelo (mas lento) "
              "o fallaria; si falla, instala un torch con CUDA 12.8 o mas")
    if precision == "bf16" and cap[0] < 8:
        sys.exit(f"[FALLO] PRECISION=bf16 pero la GPU {g} no es Ampere o posterior: usa PRECISION=fp16")
    tipos = [torch.float32, torch.float16] + ([torch.bfloat16] if cap[0] >= 8 else [])
    x = torch.randn(512, 512, device=f"cuda:{g}")
    for t in tipos:
        try:
            y = (x.to(t) @ x.to(t)).float()
            torch.cuda.synchronize(g)
            if not bool(torch.isfinite(y).all()):
                raise RuntimeError("resultado no finito")
        except Exception as e:
            sys.exit(f"[FALLO] GPU {g}: la multiplicacion en {t} fallo: {e}")
    print(f"[ok]    GPU {g}: multiplicaciones en {', '.join(str(t).replace('torch.', '') for t in tipos)} correctas")
PY
ok "GPUS=\"$GPUS\" (la maquina tiene $NG); PRECISION=$PRECISION ($PRECISION_ENV)"

echo "== 3. paquete_sim2/preparar.sh =="
bash paquete_sim2/preparar.sh

echo "== 4. Codigo de repo_sim2 y entorno de la corrida =="
(cd "$TRABAJO/repo_sim2" && "$PYTHON" -c "import config, am_training, model.decoder" > /dev/null) \
  || fallo "el codigo de $TRABAJO/repo_sim2 no importa con las dependencias instaladas (mira el error de arriba)"
ok "repo_sim2 importa (config, am_training, model.decoder)"

nucleos() {  # nucleos de CPU asignados: SLURM, cuota del cgroup (v2 y v1), nproc (igual que correr_gpu.sh)
  local q p
  if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then echo "$SLURM_CPUS_PER_TASK"; return; fi
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    read -r q p < /sys/fs/cgroup/cpu.max
    if [[ "$q" != "max" && "$p" -gt 0 ]]; then echo $(( q / p > 0 ? q / p : 1 )); return; fi
  elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    if [[ "$q" -gt 0 && "$p" -gt 0 ]]; then echo $(( q / p > 0 ? q / p : 1 )); return; fi
  fi
  nproc
}
NUCLEOS=$(nucleos)
HILOS="${HILOS:-$(( NUCLEOS / ${#LISTA_GPUS[@]} > 0 ? NUCLEOS / ${#LISTA_GPUS[@]} : 1 ))}"
ENTORNO="$TRABAJO/entorno_corrida.env"
cat > "$ENTORNO" <<EOF
REPO=$TRABAJO/repo_sim2
REPO200=$TRABAJO/repo_sim2_200
PYTHON=$PYTHON
GPUS="$GPUS"
FASES="$FASES"
HILOS=$HILOS
$PRECISION_ENV
EOF
ok "entorno guardado en $ENTORNO: $NUCLEOS nucleos asignados, HILOS=$HILOS por cadena, $PRECISION_ENV"
LANZA="cd $TRABAJO/paquete_sim2 && set -a && . ../entorno_corrida.env && set +a && bash lanzar_plan.sh"

if [ "${PRUEBA:-0}" = 1 ]; then
  echo "== 5. Prueba corta de instalacion (README 4.4; con GPUS=\"0\") =="
  (
    cd "$TRABAJO/paquete_sim2"; set -a; . ../entorno_corrida.env; set +a
    GPUS="0" FASES=p bash plan_corridas.sh || true
    tail -n 8 plan.log
    grep -q "FASE p terminada" plan.log || { echo "[FALLO] plan.log no termina con 'FASE p terminada': no borro nada, revisa plan.log y entrena_*.log" >&2; exit 1; }
    ! grep -q "FALLO" plan.log || { echo "[FALLO] plan.log tiene lineas FALLO: no borro nada, revisa plan.log y entrena_*.log" >&2; exit 1; }
    # restos de la prueba, SIN tocar los 4 checkpoints de 100 hubs que estan en corridas/
    rm -rf corridas/N20_* corridas/N50_* hecho plan.log eval_reg2.jsonl eval_dpreg2.jsonl margenes_*.npz dpreg_*.npy entrena_*.log eval_reg_*.log eval_dpreg_*.log
    [ "$(ls corridas | wc -l)" = 4 ] || { echo "[FALLO] en corridas/ deben quedar 4 carpetas y hay: $(ls corridas | tr '\n' ' ')" >&2; exit 1; }
  ) || fallo "la prueba corta no paso"
  ok "prueba corta terminada y sus restos borrados (corridas/ conserva los 4 checkpoints de 100 hubs)"
fi

cat <<EOF

== Listo ==
Precision: $PRECISION. FASES="$FASES", GPUS="$GPUS", HILOS=$HILOS. Carpeta de trabajo: $TRABAJO
Lanzar (y relanzar tras un corte, es el mismo comando):
  $LANZA
Ver como va (desde $TRABAJO/paquete_sim2):  bash progreso.sh vivo      o      cat progreso.txt
En la primera hora mira entrena_N150_*.log: la KL y el val deben ser numeros finitos, y la linea "Precision mixta" debe
decir $PRECISION. Si una cadena muere, NO destruyas la instancia sin antes bajar los logs: bash empacar_resultados.sh
(los paquetes incluyen plan.log, entrena_*.log y ERROR_ENTRENAMIENTO.txt).
EOF

if [ "${LANZAR:-0}" = 1 ]; then
  echo "== 6. Lanzando =="
  (cd "$TRABAJO/paquete_sim2" && set -a && . ../entorno_corrida.env && set +a && SIN_VISTA=1 bash lanzar_plan.sh)
fi
