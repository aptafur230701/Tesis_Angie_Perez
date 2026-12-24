#!/usr/bin/env bash
# preparar_servidor.sh — deja una instancia alquilada (vast.ai u otra) lista para correr el plan de sim2 desde este clon.
#
#   git clone -b sim2 https://github.com/aptafur230701/Tesis_Angie_Perez.git
#   cd Tesis_Angie_Perez
#   bash preparar_servidor.sh                 # prepara y comprueba; al final imprime el comando de lanzamiento
#   PRUEBA=1 bash preparar_servidor.sh        # ademas, la prueba corta de instalacion (unos 10 a 25 min) y borra sus restos
#   LANZAR=1 bash preparar_servidor.sh        # ademas, lanza el plan en segundo plano
#
# Pasos de "preparar" (se detiene en el primer [FALLO]):
#   1. Instala las dependencias SIN tocar el torch de la imagen (el requirements fija torch==2.12.0; en GPU va el torch con
#      CUDA que traiga la imagen).
#   2. Comprueba las GPU: que torch las vea, que su torch tenga kernels para la arquitectura (RTX 5090 = sm_120) y que una
#      multiplicacion pequena corra en cada GPU en float32, fp16 y bf16.
#   3. Corre paquete_sim2/preparar.sh: verifica el codigo contra sim2.patch y crea ../sim2_trabajo (repo_sim2, repo_sim2_200
#      con la red de 200 hubs, y paquete_sim2 con los checkpoints de 100 hubs verificados por sha256).
#   4. Comprueba que el codigo de repo_sim2 importa y guarda el entorno de la corrida en ../sim2_trabajo/entorno_corrida.env.
#   5. Con PRUEBA=1, la prueba corta del README (4.4). 6. Con LANZAR=1, lanza el plan.
#
# DOS MODOS DE REPARTO
#   A) Una maquina con todas las cadenas de la fase (lo del README):  FASES="1" GPUS="0 1" bash preparar_servidor.sh
#      Las 2 cadenas de la fase 1 (semillas 42 y 7) corren a la vez, una por GPU, y el plan evalua y empaca solo.
#   B) Dos maquinas de 1 GPU, una semilla en cada una (SEMILLA=42 en una y SEMILLA=7 en la otra). Solo fase 1 (K=3, P=0.8):
#        maquina de la semilla 42:  SEMILLA=42 bash preparar_servidor.sh        maquina de la semilla 7:  SEMILLA=7 bash ...
#        cada una entrena su cadena 150 -> 200 hubs con el comando que imprime el final (modo "cadena").
#        Al terminar, la de la semilla 7 corre   bash preparar_servidor.sh exportar    (deja semilla7_para_evaluar.tar, ~60 MB),
#        se copia ese archivo a la de la semilla 42 (scp o "vastai copy"), y esta corre
#                                                bash preparar_servidor.sh evaluar RUTA/semilla7_para_evaluar.tar
#        que evalua 150 y 200 hubs con las dos semillas y arma los paquetes (igual que el plan).
#      La evaluacion necesita los checkpoints de las DOS semillas en una misma maquina: por eso la copia.
#
# PRECISION (importante): el plan original entrena en fp16 con GradScaler. En la V100 de la corrida anterior dos cadenas
# murieron con "probability tensor contains either inf, nan or element < 0" en el muestreo del rollout (la causa no se
# pudo confirmar: no quedaron los logs). El limite de fp16 es 65504 en cualquier GPU, asi que una GPU nueva no lo evita.
# bf16 tiene el rango de float32 y no desborda, pero con 8x menos mantisa: cambia la numerica del entrenamiento. Por eso es
# una variable y queda escrita en cada entrena_*.log ("Precision mixta : ..."):
#   PRECISION=bf16   (por defecto) PRECISION_MIXTA_DTYPE=bf16; sin GradScaler. Solo Ampere o posterior (la 5090 lo es).
#   PRECISION=fp16   lo del plan original.
#   PRECISION=fp32   PRECISION_MIXTA=0: sin precision mixta. Lo mas robusto, pero mas lento (sin medir).
# La evaluacion contra la DP corre siempre en float32 (config.py). Una vez elegida, NO la cambies a mitad del plan, y usa
# la MISMA en las dos maquinas del modo B.
#
# Otras variables opcionales: PYTHON (por defecto "python"), TRABAJO (carpeta de trabajo; por defecto ../sim2_trabajo),
#   FASES (por defecto "1"), GPUS (por defecto "0 1", o "0" si solo hay una o si se usa SEMILLA), HILOS (nucleos de CPU por
#   cadena; por defecto los nucleos asignados / numero de GPU).
# Si se corta la conexion o hay que relanzar, usa el MISMO comando que imprime el final (carga entorno_corrida.env): asi la
# precision y el reparto de hilos no cambian entre lanzamientos. Lo ya terminado no se repite (marcas en hecho/).

set -euo pipefail

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$AQUI"
MODO="${1:-preparar}"
PYTHON="${PYTHON:-python}"
TRABAJO="${TRABAJO:-$(dirname "$AQUI")/sim2_trabajo}"
PRECISION="${PRECISION:-bf16}"
FASES="${FASES:-1}"
SEMILLA="${SEMILLA:-}"
export PYTHON TRABAJO PYTHONDONTWRITEBYTECODE=1    # sin __pycache__: preparar.sh exige el clon sin cambios

ok()    { echo "[ok]    $*"; }
aviso() { echo "[aviso] $*"; }
fallo() { echo "[FALLO] $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------------------
# Modos del reparto B (una semilla por maquina). Fase 1 = K=3, regimen P=0.8, tamanos 150 y 200 hubs.
# ---------------------------------------------------------------------------------------------------------------------
cargar_entorno() {
  [ -f "$TRABAJO/entorno_corrida.env" ] || fallo "no existe $TRABAJO/entorno_corrida.env: corre antes 'bash preparar_servidor.sh'"
  set -a; . "$TRABAJO/entorno_corrida.env"; set +a
  cd "$TRABAJO/paquete_sim2"; mkdir -p hecho
}
nota() { echo "$(date '+%F %T') $*" >> plan.log; }

modo_cadena() {   # entrena 150 y luego 200 hubs de la semilla SEMILLA, igual que cadena() de plan_corridas.sh
  cargar_entorno
  [ -n "${SEMILLA:-}" ] || fallo "falta SEMILLA (42 o 7)"
  local gpu="${GPUS%% *}" N m
  nota "===== FASE 1 (solo la semilla $SEMILLA): K=3, regimen de 120 h, 150 y 200 hubs (parte de los checkpoints de 100 hubs) ====="
  for N in 150 200; do
    m="hecho/entrena_N${N}_K3_p0.8_s$SEMILLA"
    [ -f "$m" ] && continue
    # Si el entrenamiento muere, el mismo comando sigue desde el ultimo guardado (am_checkpoint_<N>nodes_resume.pt,
    # cada RESUME_CADA updates; los numeros aleatorios se re-siembran). Se reintenta hasta REINTENTOS veces (3 por
    # defecto) y solo si hay ese archivo: sin el, reintentar empezaria de cero y repetiria el mismo fallo.
    local intento=1 reintentos="${REINTENTOS:-3}" resume="corridas/N${N}_K3_p0.8_s$SEMILLA/checkpoints/am_checkpoint_${N}nodes_resume.pt"
    while :; do
      nota "entrena N=$N K=3 P=0.8 semilla=$SEMILLA GPU=$gpu: inicio (intento $intento de $reintentos)"
      if REGIMEN_P=0.8 bash correr.sh entrena "$N" 3 "$SEMILLA" "$gpu" >> plan.log 2>&1; then
        touch "$m"; nota "entrena N=$N K=3 P=0.8 semilla=$SEMILLA: listo"
        break
      fi
      nota "FALLO entrena N=$N K=3 P=0.8 semilla=$SEMILLA (ver entrena_N${N}_K3_p0.8_s$SEMILLA.log)"
      if [ "$intento" -lt "$reintentos" ] && [ -f "$resume" ]; then
        nota "hay guardado para reanudar ($resume): se reintenta"
        cp "entrena_N${N}_K3_p0.8_s$SEMILLA.log" "entrena_N${N}_K3_p0.8_s${SEMILLA}_intento$intento.log" 2>/dev/null || true   # correr.sh pisa el log
        intento=$((intento + 1))
      else
        fallo "fallo el entrenamiento de N=$N, semilla $SEMILLA (intento $intento de $reintentos, ${resume##*/}: $([ -f "$resume" ] && echo "existe" || echo "no existe")): mira entrena_N${N}_K3_p0.8_s$SEMILLA.log y corridas/N${N}_K3_p0.8_s$SEMILLA/results/${N}nodes/ERROR_ENTRENAMIENTO.txt"
      fi
    done
  done
  nota "cadena de la semilla $SEMILLA terminada (falta evaluar con las dos semillas juntas)"
  echo "Cadena de la semilla $SEMILLA terminada. Siguiente: bash preparar_servidor.sh exportar"
}

modo_exportar() {   # junta lo que la maquina que evalua necesita de la semilla SEMILLA
  cargar_entorno
  [ -n "${SEMILLA:-}" ] || fallo "falta SEMILLA (42 o 7)"
  local N d f lista=() salida="semilla${SEMILLA}_para_evaluar.tar"
  for N in 150 200; do
    d="corridas/N${N}_K3_p0.8_s$SEMILLA"
    for f in "$d/checkpoints/am_checkpoint_${N}nodes.pt" "$d/checkpoints/am_checkpoint_${N}nodes_best.pt" "entrena_N${N}_K3_p0.8_s$SEMILLA.log"; do
      if [ -f "$f" ]; then lista+=("$f"); fi
    done
    if [ -d "$d/results" ]; then
      while IFS= read -r f; do lista+=("$f"); done < <(find "$d/results" -maxdepth 2 \
        \( -name tiempo_entrenamiento.json -o -name curvas_entrenamiento.npz -o -name ERROR_ENTRENAMIENTO.txt \))
    fi
    [ -f "$d/checkpoints/am_checkpoint_${N}nodes_best.pt" ] || aviso "falta el checkpoint _best de $N hubs (semilla $SEMILLA): la cadena no llego a ese tamano"
  done
  cp plan.log "plan_semilla$SEMILLA.log"; lista+=("plan_semilla$SEMILLA.log")
  tar cf "$salida" "${lista[@]}" && tar tf "$salida" > /dev/null
  ok "$PWD/$salida ($(du -h "$salida" | cut -f1)): copialo a la maquina de la otra semilla y alli corre: bash preparar_servidor.sh evaluar RUTA/$salida"
}

modo_evaluar() {   # evalua 150 y 200 hubs con las semillas 42 y 7 juntas y arma los paquetes, como el plan
  cargar_entorno
  local tar_otra="${1:-}" S N f faltan=() m M gpu="${GPUS%% *}" hubo_fallo=0
  if [ -n "$tar_otra" ]; then
    [ -f "$tar_otra" ] || fallo "no existe $tar_otra"
    tar xf "$tar_otra" -C "$TRABAJO/paquete_sim2" || fallo "no se pudo extraer $tar_otra"
    for f in plan_semilla*.log; do
      [ -f "$f" ] || continue
      if [ ! -f "hecho/importado_$f" ]; then { echo "--- importado de $f ---"; cat "$f"; } >> plan.log; touch "hecho/importado_$f"; fi
    done
    ok "extraido $tar_otra en $TRABAJO/paquete_sim2"
  fi
  for S in 42 7; do for N in 150 200; do
    f="corridas/N${N}_K3_p0.8_s$S/checkpoints/am_checkpoint_${N}nodes_best.pt"
    if [ ! -f "$f" ]; then faltan+=("$f"); fi
  done; done
  [ "${#faltan[@]}" -eq 0 ] || fallo "faltan checkpoints para evaluar las dos semillas juntas (sin ellos correr.sh evalua evaluaria solo una):
  $(printf '%s\n  ' "${faltan[@]}")"
  for N in 150 200; do
    if [ "$N" = 200 ]; then M="${M200:-300}"; else M="${M150:-300}"; fi
    m="hecho/evalua_N${N}_K3_p0.8_42-7"
    [ -f "$m" ] && continue
    nota "evalua N=$N K=3 P=0.8 semillas=[42 7] M=$M GPU=$gpu: inicio"
    if REGIMEN_P=0.8 bash correr.sh evalua "$N" 3 "$M" "$gpu" "42 7" >> plan.log 2>&1; then
      touch "$m"; nota "evalua N=$N K=3 P=0.8: listo"
    else
      nota "FALLO evalua N=$N K=3 P=0.8 (ver eval_*_N${N}_K3_p0.8*.log)"; hubo_fallo=1
    fi
  done
  [ "$hubo_fallo" = 0 ] || fallo "fallo alguna evaluacion: mira plan.log y eval_*_N*_K3_p0.8*.log; relanza este mismo comando (lo terminado no se repite)"
  if ! grep -q "FASE 1 terminada" plan.log; then
    nota "===== FASE 1 terminada: corre 'bash empacar_resultados.sh' y envia el archivo ====="
    nota "plan terminado"
  fi
  echo "Empacando (los mismos paquetes que arma el plan)..."
  INTERVALO=1 bash empacar_por_fase.sh
  ls -1 paquete_*.tar 2>/dev/null | sed 's/^/  entregar: /'
}

case "$MODO" in
  preparar) ;;
  cadena)   modo_cadena;  exit 0;;
  exportar) modo_exportar; exit 0;;
  evaluar)  modo_evaluar "${2:-}"; exit 0;;
  *) fallo "modo '$MODO' desconocido: usa preparar (por defecto), cadena, exportar o evaluar";;
esac

# ---------------------------------------------------------------------------------------------------------------------
# Modo "preparar"
# ---------------------------------------------------------------------------------------------------------------------
case "$PRECISION" in
  bf16) PRECISION_ENV="PRECISION_MIXTA_DTYPE=bf16";;
  fp16) PRECISION_ENV="PRECISION_MIXTA_DTYPE=fp16";;
  fp32) PRECISION_ENV="PRECISION_MIXTA=0";;
  *) fallo "PRECISION=$PRECISION: usa bf16, fp16 o fp32";;
esac
if [ -n "$SEMILLA" ]; then
  case "$SEMILLA" in 42|7) ;; *) fallo "SEMILLA=$SEMILLA: la fase 1 usa las semillas 42 y 7";; esac
fi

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
if [ -z "${GPUS:-}" ]; then if [ "$NG" -ge 2 ] && [ -z "$SEMILLA" ]; then GPUS="0 1"; else GPUS="0"; fi; fi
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
# sim3 cambia el codigo de sim2 a proposito: no se exige fb5884d + sim2.patch. VERIFICAR_PARCHE=1 lo exige.
VERIFICAR_PARCHE="${VERIFICAR_PARCHE:-0}" bash paquete_sim2/preparar.sh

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
{
  echo "REPO=$TRABAJO/repo_sim2"
  echo "REPO200=$TRABAJO/repo_sim2_200"
  echo "PYTHON=$PYTHON"
  echo "GPUS=\"$GPUS\""
  echo "FASES=\"$FASES\""
  echo "HILOS=$HILOS"
  echo "$PRECISION_ENV"
  # Fase 1 = solo 150 y 200 hubs: ahi la compilacion del rollout falla SIEMPRE (Triton, online_softmax_reduce; en las V100
  # 33 de 33 corridas con N >= 100) y cae al rollout sin compilar. Se apaga desde el inicio: mismo calculo, sin gastar el
  # intento ni llenar el log. En fases con 50 hubs o menos si compila, por eso solo se apaga con FASES=1.
  if [ "$FASES" = "1" ]; then echo "COMPILAR_ROLLOUT=0"; fi
  if [ -n "$SEMILLA" ]; then echo "SEMILLA=$SEMILLA"; fi
} > "$ENTORNO"
ok "entorno guardado en $ENTORNO: $NUCLEOS nucleos asignados, HILOS=$HILOS por cadena, $PRECISION_ENV"
if [ -n "$SEMILLA" ]; then
  LANZA="cd $AQUI && nohup bash preparar_servidor.sh cadena > $TRABAJO/paquete_sim2/cadena_s$SEMILLA.out 2>&1 &"
else
  LANZA="cd $TRABAJO/paquete_sim2 && set -a && . ../entorno_corrida.env && set +a && bash lanzar_plan.sh"
fi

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

if [ -n "$SEMILLA" ]; then
cat <<EOF

== Listo (reparto B: semilla $SEMILLA de la fase 1) ==
Precision: $PRECISION. GPUS="$GPUS", HILOS=$HILOS. Carpeta de trabajo: $TRABAJO
Lanzar la cadena 150 -> 200 hubs (y relanzar tras un corte, es el mismo comando):
  $LANZA
Ver como va:  tail -f $TRABAJO/paquete_sim2/plan.log     y     tail -n 5 $TRABAJO/paquete_sim2/entrena_N150_K3_p0.8_s$SEMILLA.log
Al terminar las dos maquinas:
  1) en la de la semilla 7:   cd $AQUI && SEMILLA=7 bash preparar_servidor.sh exportar    (deja semilla7_para_evaluar.tar)
  2) copiar ese .tar a la maquina de la semilla 42 (scp o "vastai copy"; pesa unos 60 MB)
  3) en la de la semilla 42:  cd $AQUI && bash preparar_servidor.sh evaluar RUTA/semilla7_para_evaluar.tar
     (evalua 150 y 200 hubs con las dos semillas y arma paquete_fase1_*.tar y paquete_final_*.tar con los checkpoints)
Si una cadena muere, NO destruyas la instancia sin bajar antes plan.log, entrena_*.log y ERROR_ENTRENAMIENTO.txt (el modo
exportar los incluye). La linea "Precision mixta" de entrena_*.log debe decir $PRECISION.
EOF
else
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
fi

if [ "${LANZAR:-0}" = 1 ]; then
  echo "== 6. Lanzando =="
  if [ -n "$SEMILLA" ]; then
    nohup bash "$AQUI/preparar_servidor.sh" cadena > "$TRABAJO/paquete_sim2/cadena_s$SEMILLA.out" 2>&1 &
    echo "cadena de la semilla $SEMILLA lanzada (pid $!)"
  else
    (cd "$TRABAJO/paquete_sim2" && set -a && . ../entorno_corrida.env && set +a && SIN_VISTA=1 bash lanzar_plan.sh)
  fi
fi
