"""
config.py
=========
All global constants, toggles, and hyperparameter defaults for the AM-PPO pipeline.
This file is imported by all modules, so it should not contain any heavy dependencies.

"""

import os
import random

import numpy as np
import torch

# ── Device ───────────────────────────────────────────────────
GPU_PREFERIDA = ""   # Subcadena del nombre de la GPU a preferir (p.ej. "3070 Ti");
                      # vacío = usar la GPU por defecto (cuda:0) de la máquina.


def _elegir_device() -> torch.device:
    """Si GPU_PREFERIDA está vacío, usa la GPU por defecto (cuda:0). Si se especifica,
    busca una GPU cuyo nombre la contenga (por nombre, no por índice: el orden de CUDA
    puede diferir del de nvidia-smi). Se fija además como dispositivo por defecto, para que
    torch.cuda.manual_seed y current_device() apunten a la misma GPU."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if not GPU_PREFERIDA:
        torch.cuda.set_device(0)
        return torch.device("cuda:0")
    for i in range(torch.cuda.device_count()):
        if GPU_PREFERIDA in torch.cuda.get_device_name(i):
            torch.cuda.set_device(i)
            return torch.device(f"cuda:{i}")
    import warnings
    warnings.warn(f"GPU '{GPU_PREFERIDA}' no visible (CUDA_VISIBLE_DEVICES="
                  f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); usando {torch.cuda.get_device_name(0)}.")
    return torch.device("cuda:0")


DEVICE = _elegir_device()
EN_GPU = DEVICE.type == "cuda"   # los tamaños de corrida salen de aquí (ver "Tamaños de corrida" más abajo)


def gpus_fisicas() -> list:
    """Índices físicos (cadenas para CUDA_VISIBLE_DEVICES) de las GPUs visibles, o [None] sin GPU. Los usan los
    orquestadores que reparten subprocesos entre GPUs (main.py, hpo_optuna.py)."""
    if not EN_GPU:
        return [None]
    n = torch.cuda.device_count()
    visibles = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [v.strip() for v in visibles.split(",")][:n] if visibles else [str(i) for i in range(n)]

# Precisión mixta en el entrenamiento (solo GPU): la red corre en 16 bits dentro del rollout y del update PPO; los pesos,
# el optimizador, las pérdidas, el softmax y las features siguen en float32. Con d_h = 192 y minibatches de 512 × N
# nodos el update PPO está limitado por cómputo y los tensor cores en 16 bits dan varias veces más que float32. La
# validación del entrenamiento y la evaluación final van siempre en float32. PRECISION_MIXTA=0 la apaga.
PRECISION_MIXTA = EN_GPU and os.environ.get("PRECISION_MIXTA", "1") == "1"
# dtype de 16 bits (variable de entorno PRECISION_MIXTA_DTYPE): "fp16" (default, en toda GPU) o "bf16" (solo Ampere o
# posteriores). fp16 por defecto: bf16 tiene 8× menos precisión de mantisa, y la verificación del rollout grabado
# (rollout_grafo.episodios_distintos: log π con tolerancia 2e-2, ≤ 5 % de episodios distintos por casi-empates del
# argmax) está calibrada para fp16; si no pasara, el rollout caería al respaldo sin grabar, varias veces más lento. El
# GradScaler no sincroniza con los optimizadores fused (escalan dentro del kernel).
PRECISION_MIXTA_DTYPE = os.environ.get("PRECISION_MIXTA_DTYPE", "fp16").lower()
if PRECISION_MIXTA_DTYPE not in ("fp16", "bf16"):
    raise ValueError(f"PRECISION_MIXTA_DTYPE={PRECISION_MIXTA_DTYPE!r}: usa fp16 o bf16")

# torch.compile del forward + pérdidas de cada minibatch del update PPO (solo GPU; am_training._perdidas_ppo). Con la
# precisión mixta el update quedó limitado por el tráfico de memoria de las operaciones elemento a elemento (LayerNorm,
# conversiones de dtype, residuales, softmax con el sesgo de aristas), no por las matmul: compilar las fusiona en el
# forward y en el backward. Solo los minibatches completos (PPO_BATCH_SIZE) van compilados (forma fija, sin
# recompilar); el último de cada época, más chico, va sin compilar. El rollout y la validación no se compilan (el número
# de filas activas cambia en cada paso). COMPILAR_PPO=0 lo apaga; si la compilación falla, sigue sin compilar y avisa.
COMPILAR_PPO = EN_GPU and os.environ.get("COMPILAR_PPO", "1") == "1"

# Modo de torch.compile del update PPO y del tronco de la red en el rollout. "reduce-overhead" = inductor + CUDA graphs: la
# secuencia de kernels se graba una vez y después se relanza entera con una sola llamada, sin pagar desde Python el
# lanzamiento de cada kernel. El modelo es chico para la GPU y sin esto buena parte de cada paso se va en esperar a que
# la CPU lance los kernels del forward + backward. "default" = solo fusión de kernels, sin CUDA graphs.
# Las grabaciones viven en un pool de memoria propio: sus salidas se sobrescriben en la llamada siguiente, así que el
# código copia lo que guarda (am_training).
MODO_COMPILAR = os.environ.get("MODO_COMPILAR", "reduce-overhead")

# torch.compile del rollout de entrenamiento (solo GPU; am_training._AceleradorRollout):
#   · las features del agente y env.step, con forma fija (todas las filas del entorno) y sin CUDA graphs (sus salidas se
#     guardan entre pasos): cada uno queda en un solo grafo fusionado (~150 kernels chicos cada uno sin compilar);
#   · el tronco de la red (encoder y contexto del actor, glimpse y logits del destino) con MODO_COMPILAR, sobre las
#     filas activas rellenadas hasta un múltiplo de CUBETA_ROLLOUT (pocas formas distintas ⇒ pocas grabaciones). El
#     crítico corre después del rollout (am_training._valores).
# El muestreo y la cabeza de precio van sin compilar (consumen el RNG del mismo modo con y sin compilación); la
# validación y la evaluación también. COMPILAR_ROLLOUT=0 lo apaga; si falla, avisa y sigue sin compilar.
COMPILAR_ROLLOUT = EN_GPU and os.environ.get("COMPILAR_ROLLOUT", "1") == "1"
CUBETA_ROLLOUT = 128

# Rollout de entrenamiento con el PASO ENTERO grabado en CUDA graphs (solo GPU; rollout_grafo.RolloutGrafo): compactación
# de las filas activas, features, red, muestreo, cabeza de precio, env.step y escritura de las transiciones quedan en una
# sola grabación por cubeta de CUBETA_ROLLOUT filas, y cada paso es un replay más la lectura de cuántas filas siguen
# activas, en vez de sincronizar y lanzar ~150 kernels desde Python en cada paso (la mitad de los pasos son de la cola,
# con menos de 128 filas activas). Con COMPILAR_ROLLOUT las piezas además van fusionadas por inductor. Muestrea con
# Gumbel-max (la distribución de Categorical, con otra secuencia del RNG). Al grabar verifica, con ruido 0, que el grabado
# reproduce el paso sin grabar episodio por episodio (tolera hasta rollout_grafo.VERIF_MAX_FRAC_EPISODIOS = 5 % de
# episodios distintos por casi-empates del argmax en fp16); si eso o la captura fallan, avisa, libera su memoria y prueba
# sin compilar y después el rollout sin grabar. Apagado por defecto (en régimen no ahorra tiempo y cuesta ~40 s de
# compilación por corrida); ROLLOUT_GRAFO=1 lo enciende. Apagado, el muestreo usa Categorical en vez de Gumbel-max.
ROLLOUT_GRAFO = EN_GPU and os.environ.get("ROLLOUT_GRAFO", "0") == "1"

# ── Problem identity ──────────────────────────────────────────
MPG             = 6.5
MARGINAL_COST_SIN_DIESEL = 1.73

# ── Environment constraints ───────────────────────────────────
DURATION_LIMIT      = 70.0
DURATION_TOLERANCE  = 0.10
MAX_DURATION        = DURATION_LIMIT * (1 + DURATION_TOLERANCE)

# ── Reward shaping ────────────────────────────────────────────
REWARD_SCALE_FACTOR    = 100.0
RETURN_SUCCESS_BONUS   =  500.0 / REWARD_SCALE_FACTOR
TIME_VIOLATION_PENALTY =  -3000.0 / REWARD_SCALE_FACTOR
PENALIZACION_USD      = TIME_VIOLATION_PENALTY * REWARD_SCALE_FACTOR   # USD de un ciclo que falla (la penalización sin escalar)
USE_REWARD_SHAPING     = False   # True: el retorno exitoso suma RETURN_SUCCESS_BONUS + bonos por arcos antes del
                                 # retorno (step_count) y time_util (shaping que no es margen). False: terminal_reward = 0 en el
                                 # retorno exitoso, así que el reward del episodio es margen / REWARD_SCALE_FACTOR.
                                 # TIME_VIOLATION_PENALTY se aplica en ambos casos. Ablacionable.

# ── AM Model architecture ─────────────────────────────────────
AM_D_H      = 192  # Dimensión de embeddings del Transformer.
AM_N_HEADS  = 8    # Número de cabezas de atención en el Transformer (192/8=24, exacto)
AM_N_LAYERS = 4    # Número de capas del encoder Transformer.
AM_D_FF     = 768  # Dimensión de la capa feed-forward. Mantiene la proporción 4×AM_D_H.
CRITIC_N_LAYERS = 2  # Capas del encoder PROPIO del crítico (model/critic_head.py; el resto, como el actor). La mitad que el
                     # actor: el encoder es lo que más cuesta en cada update y el crítico solo tiene que estimar un escalar.
# LayerNorm por cabeza sobre Q y K antes del producto, en la atención del encoder (actor y crítico) y en el glimpse. Sin
# ella W_q y W_k crecen sin límite y Q·Kᵀ puede pasar el máximo de fp16 y dejar el modelo en NaN. Cambia la
# arquitectura: un checkpoint solo se carga con el mismo valor con que se entrenó (AM_NORMA_QK).
AM_NORMA_QK = os.environ.get("AM_NORMA_QK", "1") == "1"
AM_PRE_NORM = True  # Pre-norm (True) vs post-norm (False) en TransformerEncoderLayer.
                    # Ablacionable.
AM_DROPOUT  = 0.0   # Dropout en las sublayers del encoder (nunca en el path de logits del
                    # decoder). Ablacionable: probar 0.05 / 0.1 con cuidado — en PPO el
                    # dropout puede corromper el ratio de importancia si old/new log_probs
                    # se calculan con distinto modo train/eval.

# ── PPO hyperparameters ───────────────────────────────────────
# Tamaños de corrida: se eligen solos según el dispositivo. En GPU son los de la tesis; en CPU (el
# computador personal) son pruebas chicas del mismo código, idealmente a 10 nodos, que no sirven como resultado.
# Episodios por update y minibatch en GPU (700 y 512): fijos en hpo_optuna.py: el LR, las entropías
# y el clip se ajustan para ellos. Todos los episodios corren en paralelo en la GPU (un solo rollout
# batcheado). El número de updates por tamaño (get_n_updates) no depende del dispositivo.
PPO_N_EPISODES_PER_UPDATE = 700 if EN_GPU else 256
PPO_N_EPOCHS              = 4      # Épocas de entrenamiento PPO por rollout
PPO_BATCH_SIZE            = 512 if EN_GPU else 256    # transiciones por minibatch de PPO
# True: el último minibatch de cada época se completa con transiciones del comienzo de la misma permutación, así todos
# tienen la forma fija que va compilada (sin él, el último corre sin compilar). Mismo número de pasos del optimizador;
# esas transiciones cuentan dos veces en la época. Apagado por defecto; para comparar los dos modos:
# python medir_rendimiento.py --nodos 20,100 --updates 20 --comparar-relleno
PPO_RELLENAR_MINIBATCH    = os.environ.get("PPO_RELLENAR_MINIBATCH", "0") == "1"
# Los hiperparámetros marcados "HPO" salen de hpo_optuna.py (20 nodos: 48 trials de 750 updates con la semilla 42 y
# confirmación de 8 finalistas a 2000 updates con la 142). Se usan en todos los tamaños.
PPO_LR                    = float(os.environ.get("PPO_LR", "0.000279015"))  # Learning rate para el actor. HPO.
PPO_LR_CRITICO_MULT       = 4.55446   # HPO. LR del MLP final del crítico y de la cabeza de continuación Δ = este múltiplo de
                                    # PPO_LR (el encoder del crítico va a PPO_LR): se ajustan por regresión y toleran
                                    # pasos más largos que el actor.
PPO_GAMMA                 = 1.0    # Factor de descuento. 1.0: horizonte finito, sin descuento
                                    # (el margen del episodio es la suma de las lanes).
PPO_GAE_LAMBDA            = 0.917634   # Factor de GAE. HPO.
PPO_CLIP_EPS              = 0.294107   # Clip PPO para limitar cambios de política. HPO.
PPO_ENTROPY_COEF_START    = float(os.environ.get("PPO_ENTROPY_COEF_START", "0.013954"))  # coeficiente de entropía al
                                   # inicio del entrenamiento. HPO; la variable de entorno lo pisa.
PPO_ENTROPY_COEF_END      = float(os.environ.get("PPO_ENTROPY_COEF_END", "0.0117046"))  # coeficiente de entropía al final
                                   # del entrenamiento (decay lineal). HPO; la variable de entorno lo pisa.
PPO_GRAD_CLIP             = 0.8164399100201447    # Clipping de gradiente para PPO
PPO_WEIGHT_DECAY          = 1.8010135852882087e-05  # Weight decay (AdamW) del actor. Regularizador PRIMARIO
                                    # PPO-safe: no corrompe el ratio de importancia como el
                                    # dropout en el path de logits.

# ── Pricing ───────────────────────────────────────────────────
PRICING_VAL_SEED = 20261022   # semilla del muestreo de la validación del pricing (validate_pricing.py)

# ── Ruteo y pricing conjunto ──
# En cada nodo la política elige (destino, nivel de precio). Los niveles son percentiles fijos, comunes a todas
# las lanes, que se convierten en USD/milla con los cuantiles de cada lane y día (pricing.precios_niveles).
U_NIVELES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # p10 … p90: ningún nivel gana con seguridad (no hay
                                                            # "cotizar al mínimo del mercado")
# Aceptación de la cotización: logística de dos parámetros en el espacio de log-odds del percentil u de la lane-día,
#   P(ganar | u) = σ(a − b · logit(u)),   a = clip(a0 + γ · ln(LTR / LTR_REF), A_MIN, A_MAX)
# Son SUPUESTOS del modelo, no estimaciones: no hay datos de aceptación y rechazo con los que ajustarlos. La
# sensibilidad de las conclusiones a ellos se mide con el barrido de validate_pricing.py.
ACEPTACION_A0 = -1.1       # ubicación con LTR = LTR_REF (mercado de referencia): σ(a0) es P(ganar) cotizando la mediana publicada
ACEPTACION_B = 1.2         # pendiente en log-odds; mayor b = brokers más homogéneos (la P cae más rápido con u). Debe ser > 0
ACEPTACION_GAMMA = 0.9     # efecto de la tensión del mercado: con más LTR (más cargas por camión) es más fácil ganar a igual u. ≥ 0
ACEPTACION_A_MIN = -6.0    # cotas de a (evitan P degeneradas con un LTR extremo)
ACEPTACION_A_MAX = 6.0


def validar_aceptacion(b: float, gamma: float, a_min: float, a_max: float) -> None:
    """Rechaza parámetros de aceptación inválidos: b > 0, γ ≥ 0 y A_MIN < A_MAX. Se llama al importar la config."""
    if not b > 0:
        raise ValueError(f"ACEPTACION_B debe ser > 0 (es {b})")
    if not gamma >= 0:
        raise ValueError(f"ACEPTACION_GAMMA debe ser >= 0 (es {gamma})")
    if not a_min < a_max:
        raise ValueError(f"ACEPTACION_A_MIN debe ser < ACEPTACION_A_MAX (son {a_min} y {a_max})")


validar_aceptacion(ACEPTACION_B, ACEPTACION_GAMMA, ACEPTACION_A_MIN, ACEPTACION_A_MAX)
# Creencia del planificador sobre la aceptación. El MUNDO (a0, b, γ de arriba) es el que sortea si se gana; B2, B3, la regla miope y las
# features P(ganar) del DRL planifican con la CREENCIA, que es la misma para todos y una ESTIMACIÓN con datos (mercado/creencia.py): un
# planificador real no conoce la aceptación exacta. "estimada:N[:semilla]" = máxima verosimilitud con N cotizaciones históricas simuladas
# (a mayor N, más cerca del mundo); "a0,b,gamma" = valores explícitos; "mundo" = creencia = mundo (la referencia sin error de modelo).
# Una sola por corrida, en entrenamiento y en evaluación (variable de entorno CREENCIA).
CREENCIA = os.environ.get("CREENCIA") or "estimada:500"
# LTR_REF no es constante: es la mediana del LTR por hub y día en los días de train (los 194 hubs, así no depende
# de num_nodes) y la calcula MarketProcess al iniciar (≈ 25.7 con los días de entrenamiento).
COTIZACION_HORAS = 0.25          # horas que se pierden por cada cotización rechazada (= una franja de la DP)
MAX_COTIZANDO_NODO_HORAS = 5.0   # horas máximas cotizando en una visita a un nodo (≈ medio día): pasado ese tiempo el camión
                                 # tiene que reposicionarse (no existe la acción de esperar). Si en ese tiempo no hubo
                                 # carga, el reloj ya avanzó y el próximo nodo puede estar en otro día de mercado.
                                 # Supuesto de diseño: no sale de los datos
COTIZACIONES_MAX_POR_NODO = int(round(MAX_COTIZANDO_NODO_HORAS / COTIZACION_HORAS))   # = 20 rechazos por visita (derivado,
                                 # no se cambia aparte). Se pueden gastar varios en la misma lane: cada carga de la lane
                                 # es una cotización distinta, con su propio competidor
# Movimientos sin carga (routing_env.py): en cualquier nodo, casa incluida antes de salir, el camión puede
#   · moverse VACÍO a un nodo a ≤ REPOSICION_MAX_MILLAS (reposicionamiento, paga el costo completo por milla);
#   · y desde un nodo intermedio, volver a casa VACÍO a cualquier distancia.
# No hay acción de esperar.
REPOSICION_MAX_MILLAS = 300.0
REGLA_PRECIO_BASELINES = "miope" # regla fija de precio de B1-B3 ("mediana" | "miope")
# Entropía de la cabeza de precio (aparte de la del destino). Máximo = log(10) ≈ 2.3 con 9 niveles + VACÍO.
# Los ajusta hpo_optuna.py junto con los demás hiperparámetros de PPO.
PPO_ENTROPY_COEF_PRECIO_START = float(os.environ.get("PPO_ENTROPY_COEF_PRECIO_START", "0.0712957"))   # HPO
PPO_ENTROPY_COEF_PRECIO_END   = float(os.environ.get("PPO_ENTROPY_COEF_PRECIO_END", "0.030753"))      # HPO
# True (REGISTRO_EXPLORACION=1): cada update mide la exploración y la corrida deja registro_exploracion.csv
# (registro_exploracion.py). No cambia el entrenamiento.
REGISTRO_EXPLORACION = os.environ.get("REGISTRO_EXPLORACION", "0") == "1"

# ── Self-critical baseline (híbrido sobre actor-critic) ────────────
USE_SELF_CRITICAL            = True   # término self-critical sobre el argmax greedy
SELF_CRITICAL_COEF           = 0.171836     # peso del término self-critical en el loss total. HPO.
SELF_CRITICAL_WARMUP_UPDATES = 50      # no aplicar self-critical hasta este update
                                        # (deja que el crítico se estabilice primero)

# ── Puntero atrapado y actor sin aprendizaje ──────────────────
# El puntero es 10·tanh(s). Si TODOS los destinos válidos de una decisión quedan saturados del mismo lado, sus logits se
# igualan (política uniforme) y el gradiente de la política es 0: con precio fijo el actor no se recupera. La
# penalización actúa solo en ese estado.
PUNTERO_UMBRAL_ATASCO = 3.0      # |s| desde el que un destino cuenta como saturado
PUNTERO_COEF_ATASCO   = 0.01     # peso en la pérdida del actor de (|s| − umbral)² en las decisiones atrapadas
# Detector de fallo (no es un criterio de parada): con esta cantidad de updates SEGUIDOS en los que la KL del PPO es 0 o
# no es finita, los pesos del actor no están cambiando y el entrenamiento se corta con error.
VIGIA_ACTOR_UPDATES = 20
VIGIA_KL_MIN        = 1e-6       # un entrenamiento sano está entre 0.005 y 0.05; el actor muerto, en 2e-8

# ── Selección del mejor checkpoint (am_training.py) ───────────
# "max": guarda el update con el mayor score puntual de validación.
# "moving_avg": guarda los pesos del update CENTRAL de la ventana de CKPT_WINDOW validaciones
# consecutivas cuya media de score es la mejor hasta ahora (menos ruido, menos selección por azar).
CKPT_SELECTION = "moving_avg"   # "moving_avg" | "max"
CKPT_WINDOW    = 3

# ── Learning rate con decaimiento coseno ──────────────────────
USE_LR_COSINE  = True   # True: el LR de actor y critic baja con coseno desde su valor inicial hasta
                        # LR_FINAL_FRAC de ese valor al terminar n_updates (un scheduler.step() por update).
LR_FINAL_FRAC  = 0.10

# ── Atención con aristas (model/encoder.py) ───────────────────
USE_EDGE_ATTENTION = True   # True: cada score de atención entre los tokens j y l del encoder (actor y crítico) suma un
                            # sesgo por cabeza y por capa calculado con las features de la lane j→l (tiempo, si desde l
                            # se alcanza a volver a casa, cargas y margen de hoy, margen esperado por día de la semana,
                            # si l es casa): la atención puede razonar cadenas j→l→casa (Kwon et al., 2021, MatNet).
                            # La última capa del MLP del sesgo empieza en cero: al inicio el sesgo es nulo.

# ── Features de continuación por nodo ────────────────────────
USE_CONTINUATION_FEATURES = True   # True: 17 features extra por nodo j (N_NODE_FEATURES = 47 con el índice de mercado) con
                                   # la información de qué pasa después de j: tiempo y holgura de regreso a casa,
                                   # estadísticas por día de la semana de las lanes que salen de j (market_process.
                                   # EstadisticasLane) y esas mismas lanes en el tablero de hoy (ver model/encoder.py).
                                   # False: las 6 features base.

# ── Señales de HOY fuera del nodo actual ─────────────────────────────────────
SENALES_RED = os.environ.get("SENALES_RED", "1") == "1"   # False (SENALES_RED=0): el agente (actor y crítico) no ve nada
                                   # de HOY fuera de su nodo: en los otros nodos quedan en cero el tablero de hoy
                                   # [14-17], el régimen [19-20], el índice de mercado y las cargas y el margen de sus
                                   # lanes en las aristas; el régimen de toda la red [18], en todos. Lo del nodo actual
                                   # y las estadísticas históricas se ven igual, y la red tiene el mismo tamaño.

# ── Entradas de regreso a casa por destino (model/encoder.py) ────────────────
FEATURES_REGRESO = os.environ.get("FEATURES_REGRESO", "1") == "1"   # True (por defecto): dos entradas más por
                                   # nodo j: cuántas cotizaciones de la lane j→casa caben en la holgura (de a
                                   # COTIZACION_HORAS) y la probabilidad de conseguir carga de vuelta con ellas.
                                   # Cambia el ancho de la entrada: los checkpoints sin ellas no cargan (y al revés);
                                   # para cargar los anteriores, FEATURES_REGRESO=0.

# ── Split temporal: entrenamiento / validación / prueba ──────
#   excluido       jun 1 – jun 14 2026 (14 días): días atípicos (≈ 3× más cargas); no se usan para nada.
#   entrenamiento  jun 15 – ago 31 2026 (78 días): ajuste del proceso de mercado (fit_market_process), entrenamiento
#                  del DRL y tablas de los baselines (B2, B3). Todo lo que se aprende sale de aquí.
#   validación     sep 1 – sep 30 (30 días): solo para elegir (checkpoint, hiperparámetros de hpo_optuna).
#   prueba         oct 1 – oct 31 (31 días): solo para reportar (los escenarios de evaluación de main.py).
# Los días se numeran desde jun 1 (día 0). TRAIN_START es el primer día de entrenamiento y TRAIN_DAYS el último + 1
# (sep 1): el entrenamiento son los días [TRAIN_START, TRAIN_DAYS).
# Ninguna cantidad de un período usa días de otro: la media de cargas m (promedio de los 7 días anteriores) y el día
# más cercano con cargas de una lane (precios y LTR faltantes) se calculan dentro de cada período (`periodos`).
TRAIN_START = 14
TRAIN_DAYS = 92
VAL_DAYS   = 30
TEST_START = TRAIN_DAYS + VAL_DAYS     # primer día de prueba (oct 1)


def periodos(num_dias_total: int) -> dict:
    """{"excluido", "train", "val", "test"} → (día inicial, día final exclusivo) de cada período, recortado a
    `num_dias_total`."""
    cortes = [0, TRAIN_START, TRAIN_DAYS, TEST_START, num_dias_total]
    cortes = [min(c, num_dias_total) for c in cortes]
    return {nombre: (cortes[i], cortes[i + 1]) for i, nombre in enumerate(("excluido", "train", "val", "test"))}

# ── Market signal normalisation clamps ───────────────────────
LTR_CLIP           = 200.0   # techo seguro para el load_to_truck_ratio diario del hub
LOADS_EXPECTED_CLIP = 100.0  # p95 de E[loads] por lane (train, excl. diagonal) es ~66; 100 es techo seguro

# ── Reproducibility ───────────────────────────────────────────
SEED = int(os.environ.get("SEED", "42"))   # torch/numpy del entrenamiento


def set_seeds(seed: int) -> None:
    """Semilla de random/numpy/torch (CPU y CUDA si hay GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# ── Generador de realizaciones diarias (market_process) ──────
# El índice de mercado por nodo se documenta en fit_market_process.py. Ningún índice de día va escrito a mano: el número de
# días sale de los CSV diarios de datos/datos_finales_jun_oct_2026 y las fechas salen de sus nombres
# de archivo (FECHA_INICIO = la primera fecha de esa carpeta, jun 1 2026).
FECHA_INICIO         = "2026-06-01"   # primer día de datos/datos_finales_jun_oct_2026 (lunes)
MARKET_R_MAX        = 1000.0         # tope de la dispersión r de la binomial negativa
MARKET_N_GRUPOS      = 5            # grupos de volumen h (grupos de igual tamaño según la m promedio de cada lane) para estimar r_h
MARKET_VENTANA_M     = 7              # días ANTERIORES (sin el propio día) de la media móvil de m (Paso 4b)
MARKET_PARAMS_PATH   = "datos/market_params.npz"   # relativo a la raíz del proyecto
VENTANA_LENTO_DIAS   = 21             # ventana (impar, centrada) del promedio que separa el estado lento del rápido del
                                      # índice de mercado; los días con la ventana completa son los "días de escenario"
HORAS_DIA_MERCADO    = 14.0           # un día de mercado = 14 h (igual que el entorno)
MARKET_DIAS_EPISODIO = int(MAX_DURATION // HORAS_DIA_MERCADO) + 1   # días de mercado que puede tocar un episodio
                                      # (el de salida y los que caben en MAX_DURATION: 6 con 77 h)

MARKET_SEED_TRAIN    = int(os.environ.get("MARKET_SEED_TRAIN", 20260))   # semilla de los escenarios de entrenamiento
                                                                          # (variable de entorno para variarla por corrida)
MARKET_SEED_EVAL     = 777001  # semilla de los escenarios de evaluación (distinta de entrenamiento y validación)
MARKET_M_EVAL_WORLDS = 1000 if EN_GPU else 100   # M: nº de escenarios de evaluación simulados, con
                                # día de salida en el período de PRUEBA (octubre). Con MARKET_SEED_EVAL fija, todas
                                # las corridas y baselines ven los MISMOS escenarios.

# ── Fuente del mercado de los episodios ──────────────────────
# "generador" (por defecto): cada episodio toma un escenario de un banco generado con mercado/generar_banco.py (carga, cuantiles, LTR,
# índice y día de la semana del escenario; mercado/fuente_generador.py). Entrenamiento, validación, prueba, DRL y baselines (B2 y B3,
# ambos con memoria del mercado) leen del mismo generador.
# "datos": los episodios salen del proceso ajustado a los días reales (market_process.episodios). Solo con FUENTE_MERCADO=datos.
# REGIMEN_MERCADO (solo con "generador"): "entrenamiento" es el mercado en el que se entrena y se evalúa en condiciones
# normales; "alterna" es el tipo septiembre-octubre y SOLO sirve para evaluar una política ya entrenada.
# Los bancos están en BANCOS_DIR (relativo a la raíz del proyecto): carpetas banco_<regimen>_<train|val|test>_194nodos/ (una por
# régimen y período, con la red completa; cada tamaño lee de ellas sus primeros N nodos).
FUENTE_MERCADO  = os.environ.get("FUENTE_MERCADO", "generador")            # "generador" | "datos"
REGIMEN_MERCADO = os.environ.get("REGIMEN_MERCADO", "entrenamiento")       # "entrenamiento" | "alterna"
BANCOS_DIR      = os.environ.get("BANCOS_DIR", "bancos")

# Tablas que el agente "sabe" del mercado (estadísticas por día de la semana y lane, disponibilidad esperada, P95 del
# reward, desviación del índice). B2 y B3 no las usan: planean con el pronóstico del mercado del día.
# "" las hace seguir a FUENTE_MERCADO: con "datos" salen de los días
# reales de entrenamiento (como siempre); con "generador", de DÍAS DE REFERENCIA del banco de entrenamiento (mercado/tablas_generador.py).
# TABLAS_MERCADO="generador" con FUENTE_MERCADO="datos" evalúa en días reales un agente entrenado con el generador: sus entradas tienen
# que ser las del entrenamiento (la normalización del índice, el P95 del reward, las estadísticas por lane).
TABLAS_MERCADO          = os.environ.get("TABLAS_MERCADO", "")          # "" | "datos" | "generador"
MARKET_REF_DIAS_POR_DOW = 200      # días de referencia por día de la semana (sorteados del banco de entrenamiento); con "datos" hay ~13
MARKET_REF_SEED         = 20261202  # semilla de ese sorteo

# ── Validación durante el entrenamiento (escenarios simulados) ───
# Escenarios fijos con día de salida en el período de VALIDACIÓN (septiembre) y semilla propia (distinta de
# entrenamiento y de MARKET_SEED_EVAL). Se evalúa el greedy del agente en ellos; el mejor update por margen se guarda
# aparte. hpo_optuna.py elige los hiperparámetros con estos mismos escenarios.
MARKET_SEED_VAL = 777002
VAL_CHECKS      = 60      # nº aproximado de chequeos de validación por entrenamiento


# Bancos de escenarios de la fuente "generador" (mercado/generar_banco.py). Hay UN banco por régimen y período, siempre con los 194
# hubs; cada tamaño de red (20, 50, ...) lee de él los primeros N nodos, así que no depende del tamaño. Cada escenario ocupa 31,7 MB
# en entrenamiento (30 días) y 6,3 MB en validación y prueba (solo la ventana de 6 días de un episodio): 500 + 300 + 1000 escenarios
# son ~24 GB. Semillas: entrenamiento 1..K, validación desde 100001, prueba desde 200001 (las mismas en los dos regímenes).
#  · entrenamiento: cada episodio sortea un escenario del banco y un día de salida; con K = 500, a 20 nodos cada (escenario, día,
#    nodo de salida) se repite ~5 veces y a 194 nodos ~1,4 (episodios totales de get_n_updates).
#  · validación: un escenario por episodio, sin repetir. 300 para que el ruido del margen medio no mande sobre las diferencias entre
#    checkpoints (60 chequeos por entrenamiento).
#  · prueba: un escenario por episodio, sin repetir. 1000 porque es lo que se reporta: con 250 el IC 95 % de DRL − B3 mide ±117 USD,
#    con 1000 ±58. Se puede evaluar con los primeros M (MARKET_M_EVAL_WORLDS): las semillas son anidadas.
BANCO_ESCENARIOS = {"train": 500, "val": 300, "test": 1000}
BANCO_GPU_GB = float(os.environ.get("BANCO_GPU_GB", 4))   # si el banco entero está en la RAM y pesa menos que esto, además se copia a la GPU (las ventanas de cada update se arman allí)
BANCO_RAM_GB = float(os.environ.get("BANCO_RAM_GB", 4))   # si loads y cuant recortados a N nodos caben en estos GB, se leen a la RAM


def get_train_scenarios(num_nodes: int = None) -> int:
    """K: escenarios del banco de entrenamiento (semillas 1..K); no depende del tamaño de la red."""
    return BANCO_ESCENARIOS["train"]


def get_val_worlds(num_nodes: int = None) -> int:
    """Escenarios de validación (semillas desde 100001); no dependen del tamaño de la red."""
    return BANCO_ESCENARIOS["val"]


def get_test_worlds(num_nodes: int = None) -> int:
    """Escenarios del banco de prueba con la fuente "generador" (con "datos" son MARKET_M_EVAL_WORLDS; semillas desde 200001)."""
    return BANCO_ESCENARIOS["test"]


# ── Baselines ─────────────────────────────────────────────────
# B2 y B3 planifican cada episodio sobre el pronóstico del mercado a partir del tablero de hoy (baselines/plan_episodio.py): B3 con una
# programación dinámica sobre (nodo, franja) y B2 con los valores esperados de cada lane. El camión puede revisitar nodos, así que el
# estado no lleva visitados.
UBDP_DT_HORAS   = 0.25    # paso de tiempo de los planes (franjas de 15 min; tiempos de viaje redondeados hacia abajo)
UBIM_DT_HORAS   = 1.0 / 12.0   # paso de tiempo de la DP hacia atrás de UB-IM (franjas de 5 min; redondeo hacia abajo)
UBDP_S          = 1000    # sorteos del pronóstico de cada día de mercado de un plan
UBDP_SEED       = 20261018   # semilla base de los sorteos del pronóstico de los planes
# Los planes de los episodios que los necesitan en el mismo paso se calculan en lotes en la GPU.
B3_PLANES_LOTE      = int(os.environ.get("B3_PLANES_LOTE", "32"))      # planes de B3 por lote (se recorta a la memoria libre)
# Un plan es función pura del tablero de hoy, la casa, el día y la creencia (no de la política que lo pide ni de la trayectoria): B3, B3-1cot,
# "DRL-dest+dp", la sombra del DRL y cada celda del barrido de validate_pricing piden los MISMOS planes. Los ya resueltos se guardan en la
# RAM (baselines/plan_episodio.CachePlanes) hasta estos GB y no se recalculan; 0 lo apaga. Un plan pesa N · 309 · 4 bytes (194 nodos: 240 KB).
CACHE_PLANES_GB     = float(os.environ.get("CACHE_PLANES_GB", "2"))
# Variantes de diagnóstico de B3 (B3-1cot, B3-tablero-medio, B3-mundo: baselines/b2_b3_memoria.py): cada una quita una pieza de
# B3 para medir cuánto aporta. Se calculan con los baselines (cada una tarda lo que B3) y se reportan aparte, como diagnóstico.
# B3_VARIANTES=0 las salta.
B3_VARIANTES        = os.environ.get("B3_VARIANTES", "1") != "0"
BOOTSTRAP_B     = 10000   # remuestreos del intervalo bootstrap de la diferencia pareada
BOOTSTRAP_SEED  = 20261019

# ── Hiperparámetros por tamaño de grafo ──────────────────────
# Lo que se escriba aquí para un tamaño pisa el valor global de este archivo; {} = los globales.
# Claves admitidas: PPO_LR, PPO_N_EPISODES_PER_UPDATE, PPO_ENTROPY_COEF_START, PPO_ENTROPY_COEF_END,
# LR_FINAL_FRAC.
HP_POR_NODOS = {
    10: {},
    20: {"LR_FINAL_FRAC": 0.20},
    35: {"LR_FINAL_FRAC": 0.30},
    50: {"LR_FINAL_FRAC": 0.30},
    75: {"LR_FINAL_FRAC": 0.30},
    100: {"LR_FINAL_FRAC": 0.30},
    150: {"LR_FINAL_FRAC": 0.30},     # mismo criterio que 35-100
    194: {"LR_FINAL_FRAC": 0.30},
}
HP_OVERRIDES = {}   # se llena en configurar_hp()


def configurar_hp(num_nodes: int) -> None:
    """Carga HP_POR_NODOS[num_nodes] en HP_OVERRIDES (en el sitio). Llamar desde main()."""
    HP_OVERRIDES.clear()
    HP_OVERRIDES.update(HP_POR_NODOS.get(num_nodes, {}))


def hp(nombre: str, default):
    """Valor de la variante activa para `nombre`, o `default` si la variante no lo cambia."""
    return HP_OVERRIDES.get(nombre, default)

# ── Debug ──────────────────────────────────────────────────────
CHECK_TENSORS = os.environ.get("CHECK_TENSORS", "0") == "1"   # True: valida NaN/Inf en cada tensor
                                  # de _forward (model/debug_utils.check_tensor). Cada check fuerza
                                  # una sincronización CPU-GPU, que frena mucho el
                                  # update. Activar con CHECK_TENSORS=1 solo para diagnosticar NaN/Inf.



def get_n_updates(num_nodes: int) -> int:
    """Updates PPO del entrenamiento completo por tamaño. Los episodios totales son n_updates × PPO_N_EPISODES_PER_UPDATE.
    Cadena de transfer 20 / 50 / 100 / 150 / 194 nodos: 2000 / 3000 / 4000 / 4500 / 5000 (35 y 75, fuera de la cadena:
    2500 y 3500). Crecen con N porque cada update tiene 700 episodios fijos: a más nodos, menos episodios por nodo de
    inicio (35 a 20 nodos, ≈ 3.6 a 194); escalar en proporción a N sería ~19 400 updates a 194 nodos, inviable.
    100, 150 y 194 son una extrapolación sublineal: criterio de suficiencia, si el mejor checkpoint del
    MA(3) cae en el último 25 % del entrenamiento, el tamaño quedó corto. El LR (coseno) y la entropía se recocen sobre
    la fracción del entrenamiento, así que cambiar este número cambia toda la curva, no solo dónde termina.
    10 nodos: sin recalibrar."""
    if num_nodes <= 10:  return 500
    if num_nodes <= 20:  return 2000
    if num_nodes <= 50:  return 2000
    if num_nodes <= 100: return 2500
    if num_nodes <= 150: return 3000
    return 3500                         # 194 nodos (la red completa)
