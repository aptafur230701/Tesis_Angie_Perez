import os
"""
am_training.py
==============
Loop de entrenamiento PPO para AMRoutingAgent + CriticHead, diseñado para la GPU.

Algoritmo: Proximal Policy Optimization (PPO-Clip)
  1. Recolectar B episodios en paralelo con la política actual (sin gradientes).
  2. Calcular ventajas con GAE (Generalized Advantage Estimation).
  3. Actualizar actor + critic durante K épocas con mini-batches.
  4. Repetir hasta completar el número de updates.

Todo vive en el dispositivo (config.DEVICE): los escenarios se sortean en la GPU al empezar cada update
(market_process.sortear_escenarios), el entorno y las features son tensores, las transiciones se guardan como
tensores y GAE se calcula vectorizado sobre los B episodios. A la CPU solo vuelven los escalares del log.

· La acción es (destino, nivel de precio) en el entorno con cotización (routing_env.VectorRoutingEnv).
"""

import gc
import math
import time
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn as nn

from config import (
    MARKET_SEED_VAL, VAL_CHECKS, get_val_worlds,
    DEVICE,
    SEED,
    TRAIN_START, TRAIN_DAYS,
    MARKET_DIAS_EPISODIO,
    get_n_updates,
    AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, AM_PRE_NORM, AM_DROPOUT,
    PPO_N_EPISODES_PER_UPDATE, PPO_N_EPOCHS, PPO_BATCH_SIZE, PPO_RELLENAR_MINIBATCH,
    PPO_LR, PPO_LR_CRITICO_MULT, PPO_GAMMA, PPO_GAE_LAMBDA, PPO_CLIP_EPS,
    PPO_ENTROPY_COEF_START, PPO_ENTROPY_COEF_END, PPO_GRAD_CLIP,
    PPO_WEIGHT_DECAY,
    USE_SELF_CRITICAL, SELF_CRITICAL_COEF, SELF_CRITICAL_WARMUP_UPDATES,
    MARKET_SEED_TRAIN,
    USE_CONTINUATION_FEATURES,
    CKPT_SELECTION, CKPT_WINDOW, USE_LR_COSINE, LR_FINAL_FRAC, hp,
    PPO_ENTROPY_COEF_PRECIO_START, PPO_ENTROPY_COEF_PRECIO_END,
    REWARD_SCALE_FACTOR, CRITIC_N_LAYERS, PRECISION_MIXTA, PRECISION_MIXTA_DTYPE, COMPILAR_PPO, USE_EDGE_ATTENTION,
    PUNTERO_COEF_ATASCO, VIGIA_ACTOR_UPDATES, VIGIA_KL_MIN, RESUME_CADA,
    MODO_COMPILAR, COMPILAR_ROLLOUT, CUBETA_ROLLOUT, ROLLOUT_GRAFO,
)
from routing_env import VectorRoutingEnv, OPCION_VACIO
from reglas_precio import crear_regla
from greedy_rollout import EntradasAgente, greedy_rollout, construir_features
from model.agent import AMRoutingAgent
from model.encoder import COT_COLS
from model.critic_head import CriticHead
from baselines.dp_relajada import PENALIZACION_USD
from model.debug_utils import check_tensor
from evaluation import dias_de_salida, disenar_escenarios
from rollout_grafo import RolloutGrafo

_FEATS = ("node_feats", "temporal", "market", "dow", "cot") + (("aristas",) if USE_EDGE_ATTENTION else ())
FICHAS_CRITICO = 100_000    # nodos por bloque (filas × N) del pase del crítico que sigue a cada rollout (_valores)


def _a_guardar(clave: str, x: torch.Tensor, amp) -> torch.Tensor:
    """Cómo se guarda una feature en las transiciones del rollout. Las aristas (B, N, N, E) son la más grande y crecen
    con N² (con 75 nodos y float32, 135 KB por transición): con precisión mixta se guardan en su dtype, la mitad. Es
    exacto: solo entran a la primera Linear de EdgeBias, que bajo autocast las convierte a ese mismo dtype, en el rollout
    y en el update (redondear a fp16 y volver a fp32 da el mismo número que la conversión de autocast)."""
    return x.to(amp) if amp is not None and clave == "aristas" else x


def _liberar_memoria() -> None:
    """Tras un intento fallido (rollout grabado o compilado, update compilado): recoge los ciclos que retienen sus
    tensores y devuelve al driver los bloques libres del caché de PyTorch, para que el respaldo (y el handle de cuBLAS)
    tengan memoria. Los pools de los CUDA graphs descartados no se tocan (rollout_grafo._GRAFOS_DESCARTADOS)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _imprimir_memoria(etapa: str) -> None:
    """Memoria máxima de GPU hasta `etapa` (lo que usó PyTorch, con los pools de los CUDA graphs) contra el total: el
    margen que queda. Sin GPU, nada."""
    if DEVICE.type != "cuda":
        return
    total = torch.cuda.get_device_properties(DEVICE).total_memory / 2**30
    print(f"Memoria de GPU hasta {etapa}: máximo {torch.cuda.max_memory_allocated(DEVICE) / 2**30:.2f} GiB usados, "
          f"{torch.cuda.max_memory_reserved(DEVICE) / 2**30:.2f} GiB reservados, de {total:.2f} GiB", flush=True)


def dtype_mixta(device: torch.device, activa: bool = PRECISION_MIXTA, preferido: str = None):
    """dtype de la precisión mixta para `device` (None = float32). En GPU, el de config.PRECISION_MIXTA_DTYPE
    (`preferido` lo pisa): fp16 (con GradScaler; default: ver config) o bf16, que solo existe en
    Ampere o posteriores (en una GPU anterior se usa fp16 y se avisa). En CPU bf16 (solo lo usan los tests, forzando
    `activa`)."""
    if not activa:
        return None
    if device.type == "cuda":
        if (preferido or PRECISION_MIXTA_DTYPE) == "fp16":
            return torch.float16
        if torch.cuda.get_device_capability(device)[0] >= 8:
            return torch.bfloat16
        print(f"Aviso: bf16 pedido pero {torch.cuda.get_device_name(device)} no es Ampere o posterior; se usa fp16.")
        return torch.float16
    return torch.bfloat16


def _forward(agent, critic, feats_t: dict, mask_t, actions_t=None, opcion_t=None, n_muestra=None, amp=None):
    """encoder → context → decoder del actor, y el crítico (con su propio encoder) para un batch, con la acción
    (destino, opción de precio).

    feats_t : tensores node_feats, temporal, market, dow, cot, opciones y current_node. Si actions_t es None
    samplea (recolección); si no, evalúa las acciones almacenadas (actualización PPO).
    n_muestra : solo en la recolección. None ⇒ samplean todas las filas; un entero ⇒ samplean las primeras
    n_muestra y el resto toma el argmax (decoder.act_mixto); log π y las entropías son solo de las muestreadas, y V(s)
    no se calcula (None): se calcula después del rollout (_valores).
    amp : dtype de la precisión mixta (dtype_mixta) o None (float32). Las redes corren en ese dtype; las salidas
    (log π, entropías, V(s), (W, L)) vuelven siempre en float32.
    Retorna (destino, opción, log π(j, o), H_destino, H_precio, V(s), (W, L), atasco); (W, L) (batch, 2) es la
    continuación de la cabeza de precio para la acción evaluada y atasco (batch,) la penalización del puntero atrapado
    (model/decoder.penalizacion_atasco); los dos son None en la recolección.
    """
    f = lambda x: None if x is None else x.float()
    if amp is None:
        return _forward_red(agent, critic, feats_t, mask_t, actions_t, opcion_t, n_muestra)
    with torch.autocast(device_type=feats_t["node_feats"].device.type, dtype=amp):
        a, o, lp, h_dest, h_precio, values, wl, atasco = _forward_red(agent, critic, feats_t, mask_t, actions_t,
                                                                      opcion_t, n_muestra)
    return a, o, lp.float(), h_dest.float(), h_precio.float(), f(values), f(wl), f(atasco)


def _forward_red(agent, critic, feats_t: dict, mask_t, actions_t=None, opcion_t=None, n_muestra=None):
    """Cuerpo de _forward (sin el contexto de precisión mixta)."""
    nf = feats_t["node_feats"]
    B = nf.shape[0]
    embeddings, graph_emb = agent.encoder(nf, feats_t.get("aristas"))
    check_tensor("embeddings", embeddings)
    current_emb = embeddings[torch.arange(B, device=nf.device), feats_t["current_node"], :]
    h_t = agent.context_net(graph_emb, current_emb, feats_t["temporal"], feats_t["market"], feats_t["dow"],
                            feats_t["cot"])
    check_tensor("context h_t", h_t)
    values = critic(feats_t) if n_muestra is None else None     # recolección mixta: V(s) va después (_valores)
    cot = nf[..., COT_COLS]                                                    # entra también a la cabeza de precio
    wl = atasco = None
    if actions_t is None and n_muestra is not None:
        actions, opcion, log_probs, h_dest, h_precio = agent.decoder.act_mixto(
            h_t, embeddings, mask_t, feats_t["opciones"], cot, n_muestra)
    elif actions_t is None:
        actions, opcion, log_probs, h_dest, h_precio = agent.decoder.act_cotizacion(
            h_t, embeddings, mask_t, feats_t["opciones"], cot)
    else:
        log_probs, h_dest, h_precio, wl, atasco = agent.decoder.evaluate_cotizacion(
            h_t, embeddings, mask_t, feats_t["opciones"], cot, actions_t, opcion_t)
        actions, opcion = actions_t, opcion_t
    check_tensor("log_probs", log_probs)
    return actions, opcion, log_probs, h_dest, h_precio, values, wl, atasco


def _autocast(device: torch.device, amp, cache: bool = True):
    """Contexto de la precisión mixta (dtype_mixta) o uno vacío (float32). cache=False: sin la caché de pesos convertidos
    de autocast (obligatorio dentro de una captura manual de CUDA graphs, rollout_grafo.py)."""
    return nullcontext() if amp is None else torch.autocast(device_type=device.type, dtype=amp, cache_enabled=cache)


def _tronco_politica(agent, feats_t: dict, mask_t, amp=None, cache: bool = True) -> tuple:
    """Lo pesado de un paso del rollout, para todas las filas de `feats_t`: encoder y contexto del actor y los logits
    enmascarados del destino con el glimpse (decoder._logits_y_glimpse). Son las mismas operaciones que _forward_red en
    la recolección; es la parte que _AceleradorRollout compila (con CUDA graphs), y lo que sigue (muestreo y cabeza de
    precio, decoder.muestrear_mixto) va sin compilar. El crítico no está: no decide nada (_valores).
    Retorna (embeddings, h_t, logits, glimpse), en el dtype de la precisión mixta. cache: la de _autocast
    (rollout_grafo.RolloutGrafo, que lo graba entero, la apaga)."""
    nf = feats_t["node_feats"]
    with _autocast(nf.device, amp, cache):
        B = nf.shape[0]
        embeddings, graph_emb = agent.encoder(nf, feats_t.get("aristas"))
        current_emb = embeddings[torch.arange(B, device=nf.device), feats_t["current_node"], :]
        h_t = agent.context_net(graph_emb, current_emb, feats_t["temporal"], feats_t["market"], feats_t["dow"],
                                feats_t["cot"])
        logits, glimpse = agent.decoder._logits_y_glimpse(h_t, embeddings, agent.decoder._bool_mask(mask_t))
    return embeddings, h_t, logits, glimpse


@torch.no_grad()
def _valores(critic, tr: dict, amp) -> torch.Tensor:
    """(n,) float32: V(s) de cada transición. El crítico no interviene en ninguna decisión del rollout, así que corre una
    sola vez, al terminarlo, solo sobre las transiciones muestreadas (no sobre las filas del greedy) y en bloques grandes
    de FICHAS_CRITICO / N filas (en vez de un forward en cada paso)."""
    nf = tr["node_feats"]
    filas = max(1, FICHAS_CRITICO // nf.shape[1] // int(os.environ.get("CRITICO_DIV", "1")))   # [auditoria]
    claves = _FEATS + ("current_node",)
    with _autocast(nf.device, amp):
        partes = [critic({k: tr[k][ini:ini + filas] for k in claves}).float() for ini in range(0, nf.shape[0], filas)]
    return torch.cat(partes)


class _AceleradorRollout:
    """Versiones compiladas de lo que se repite en cada paso de _rollout (config.COMPILAR_ROLLOUT): las features del
    agente y env.step de `env` (forma fija: todas las filas del entorno; inductor sin CUDA graphs, porque sus salidas se
    guardan entre pasos) y el tronco de la red (_tronco_politica) con `modo` (config.MODO_COMPILAR: CUDA graphs con
    "reduce-overhead").

    El tronco recibe solo las filas activas, rellenadas con copias de la primera hasta un múltiplo de `cubeta`: así hay
    pocas formas distintas (≤ 2B / cubeta) y cada una se graba una sola vez. Las salidas del tronco viven en el pool de los
    CUDA graphs y se sobrescriben en el paso siguiente: se consumen en el mismo paso. Con `backend` (los tests, en CPU:
    "aot_eager") se traza igual pero sin inductor ni CUDA graphs."""

    def __init__(self, env, modo: str = MODO_COMPILAR, cubeta: int = CUBETA_ROLLOUT, backend: str = "inductor"):
        self.env, self.cubeta = env, int(cubeta)
        opciones = {"backend": backend} if backend != "inductor" else {}
        self.features = torch.compile(construir_features, dynamic=False, **opciones)
        self.paso = torch.compile(env.step, dynamic=False, **opciones)
        # dynamic=None: la primera forma se compila fija y, al ver la segunda, se recompila con el batch simbólico (dos
        # compilaciones en total); los CUDA graphs graban una vez cada cubeta.
        self.tronco = torch.compile(_tronco_politica, **({"mode": modo} if backend == "inductor" else opciones))

    def red(self, agent, feats: dict, mask, n_s: int, amp) -> tuple:
        """(destino, opción, log π de las n_s filas muestreadas) de las filas de `feats`, como
        _forward(..., n_muestra=n_s)."""
        n = mask.shape[0]
        n_pad = -(-n // self.cubeta) * self.cubeta
        if n_pad > n:
            rel = lambda x: torch.cat([x, x[:1].expand(n_pad - n, *x.shape[1:])])
            feats_p, mask_p = {k: rel(x) for k, x in feats.items()}, rel(mask)
        else:
            feats_p, mask_p = feats, mask
        torch.compiler.cudagraph_mark_step_begin()       # las salidas del paso anterior ya no se usan
        emb, h_t, logits, glimpse = self.tronco(agent, feats_p, mask_p, amp)
        with _autocast(mask.device, amp):
            a, o, lp, _, _ = agent.decoder.muestrear_mixto(h_t[:n], glimpse[:n], emb[:n], logits[:n], feats["opciones"],
                                                           feats["node_feats"][..., COT_COLS], n_s)
        return a, o, lp.float()


def coeficientes_ppo(entropia: float, entropia_precio: float, aplicar_sc: bool,
                     sc_coef: float, clip_eps: float, device) -> torch.Tensor:
    """Tensor `coefs` de _perdidas_ppo. Los límites del recorte se calculan en Python (doble precisión), así
    que las cuentas en float32 son las mismas que con los escalares de Python."""
    return torch.tensor([entropia, entropia_precio, float(aplicar_sc), sc_coef,
                         1.0 - clip_eps, 1.0 + clip_eps, clip_eps], dtype=torch.float32, device=device)


def _g(x, i):                       # [auditoria] filas i de x, en el dispositivo de i (x puede estar en la CPU)
    return x[i] if x.device == i.device else x[i.cpu()].to(i.device, non_blocking=True)


_ACUM = {"fuera": False, "peso": 1.0, "ncot": None}   # [auditoria] acumulación de gradiente (PPO_MICRO)


def _perdidas_ppo(agent, critic, feats_b: dict, mask_b, act_b, opc_b, old_lp, ret_b, adv_b, cot_b, gano_b, y_b,
                  sc_b, coefs, amp=None) -> tuple:
    """Forward y pérdidas de un minibatch del update PPO. Es la parte que se compila (config.COMPILAR_PPO): todo lo que
    cambia entre updates, y también los hiperparámetros del HPO, entra como tensor, para que la versión compilada no se
    recompile (ni entre updates ni entre trials del HPO, que reusan la misma compilación: RecursosEntrenamiento).

    coefs: tensor (7,) de coeficientes_ppo = (coeficiente de entropía del destino, del precio, 1.0 si se aplica el
    término self-critical y 0.0 si no, SELF_CRITICAL_COEF, 1 − clip, 1 + clip, clip). sc_b: ventaja self-critical de cada transición (ceros sin self-critical).
    Retorna (pérdida total, fila de 11 escalares para el log: KL, fracción recortada, pérdida del actor total, del
    actor, del valor, entropías, self-critical, Δ, Δ medio y fracción de decisiones con el puntero atrapado)."""
    # Normalización por mini-batch (media 0, std 1) y recorte de ventajas extremas.
    if not _ACUM["fuera"]:                                         # [auditoria] si no, ya viene normalizada
        adv_b = ((adv_b - adv_b.mean()) / (adv_b.std(unbiased=False) + 1e-8)).clamp(-5.0, 5.0)
    _, _, new_lp, entropy, entropy_precio, new_val, wl, atasco = _forward(
        agent, critic, feats_b, mask_b, actions_t=act_b, opcion_t=opc_b, amp=amp)
    ratio = torch.exp(new_lp - old_lp)
    actor_loss = -torch.min(ratio * adv_b, ratio.clamp(coefs[4], coefs[5]) * adv_b).mean()
    value_loss = nn.functional.mse_loss(new_val, ret_b)
    # Pérdida auxiliar de Δ: regresión de W (si se ganó) o L (si se perdió) sobre lo realizado.
    pred = torch.where(gano_b, wl[:, 0], wl[:, 1])
    delta_loss = ((pred - y_b) ** 2 * cot_b).sum() / (cot_b.sum().clamp_min(1.0) if _ACUM["ncot"] is None
                                                     else _ACUM["ncot"])          # [auditoria]
    # Entropía del destino y de la cabeza de precio, cada una con su coeficiente.
    actor_loss_total = actor_loss - coefs[0] * entropy.mean() - coefs[1] * entropy_precio.mean()
    # Término REINFORCE adicional (solo actor); con coefs[2] = 0 suma exactamente 0.
    sc_loss = coefs[2] * -(coefs[3] * sc_b * new_lp).mean()
    actor_loss_total = actor_loss_total + sc_loss
    # Puntero atrapado (todos los destinos válidos saturados del mismo lado): devuelve el gradiente que el tanh anula.
    actor_loss_total = actor_loss_total + PUNTERO_COEF_ATASCO * atasco.mean()
    # Las tres pérdidas tocan parámetros disjuntos (actor; crítico; cabeza de continuación, que recibe sus entradas sin
    # gradiente): un solo backward sobre la suma da lo mismo que tres por separado.
    total = (actor_loss_total + value_loss) * _ACUM["peso"] + delta_loss       # [auditoria] peso 1 = tesis
    with torch.no_grad():
        n_cot_b = cot_b.sum().clamp_min(1.0)
        fila = torch.stack([(old_lp - new_lp).mean(), ((ratio - 1).abs() > coefs[6]).float().mean(),
                            actor_loss_total, actor_loss, value_loss, entropy.mean(), entropy_precio.mean(), sc_loss,
                            delta_loss, ((wl[:, 0] - wl[:, 1]) * cot_b).sum() / n_cot_b,
                            (atasco > 0).float().mean()]).detach()
    return total, fila


# ─────────────────────────────────────────────────────────────────────────────
# Cronómetro por fase
# ─────────────────────────────────────────────────────────────────────────────

class _Fases:
    """Cronómetro por fase del update. `sync=True` espera a la GPU antes de leer el reloj
    (los kernels son asíncronos)."""

    def __init__(self):
        self.t = defaultdict(float)

    @contextmanager
    def __call__(self, nombre: str, sync: bool = True):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if sync and DEVICE.type == "cuda":
                torch.cuda.synchronize()
            self.t[nombre] += time.perf_counter() - t0


_FASES_ORDEN = ("escenarios", "rollout", "gae", "ppo", "validacion")   # "rollout" incluye el greedy del self-critical


# ─────────────────────────────────────────────────────────────────────────────
# Validación en escenarios fijos
# ─────────────────────────────────────────────────────────────────────────────

class ValidacionSimulada:
    """Validación del greedy en episodios fijos de escenarios simulados del período de VALIDACIÓN (septiembre).

    Un conjunto fijo de episodios (nodo, día de la semana y día de salida balanceados, con salida en el período de
    validación y la semilla propia MARKET_SEED_VAL) se sortea UNA vez en el dispositivo y se evalúa en una sola llamada
    batcheada de greedy_rollout. Reporta el margen en USD (suma del reward de cada lane con el precio cotizado), la
    validez, la tasa de aceptación y el nivel medio cotizado. Es observacional: no afecta los gradientes ni el RNG global.

    No calcula B3: el entrenamiento no puede depender de la tabla de la DP (a 75-100 nodos
    puede no ser tratable). Las comparaciones contra los baselines son de la evaluación final.
    """

    def __init__(self, market_process, env: VectorRoutingEnv, entradas: EntradasAgente, num_nodes: int):
        M = get_val_worlds(num_nodes)
        dis = disenar_escenarios(num_nodes, M, market_process, periodo="val", semilla=MARKET_SEED_VAL)
        self.M = M
        g = torch.Generator(device=env.device).manual_seed(MARKET_SEED_VAL)
        self.escenarios = market_process.sortear_escenarios(dis["start_day"], MARKET_DIAS_EPISODIO, dis["dia_max"], g)
        self.nodos = dis["nodo"]
        self.env, self.entradas = env, entradas

    def evaluar(self, agent) -> dict:
        """Margen medio del greedy, validez, tasa de aceptación y nivel medio cotizado."""
        res = greedy_rollout(agent, self.env, self.escenarios, self.nodos, self.entradas)
        margen = torch.where(res.valid, res.raw_reward, res.raw_reward + PENALIZACION_USD)   # como en la evaluación
        margen, valid = margen.cpu().numpy(), res.valid.cpu().numpy()
        n_cot, n_gan, s_niv = (int(x.sum()) for x in (res.n_cotizaciones, res.n_ganadas, res.suma_niveles))
        out = {"margen": float(margen.mean()), "valid_rate": float(valid.mean()),
               "tasa_aceptacion": n_gan / n_cot if n_cot else float("nan"),
               "nivel_medio": s_niv / n_cot if n_cot else float("nan")}
        out["score"] = out["margen"]           # con las fallas penalizadas: elige el mejor update
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Rollout muestreado y GAE (en el dispositivo)
# ─────────────────────────────────────────────────────────────────────────────

def _rollout(agent, critic, env, escenarios, start_nodes, entradas, con_greedy: bool, amp=None,
             acel: "_AceleradorRollout" = None) -> tuple:
    """B episodios en paralelo con la política muestreada y, con `con_greedy`, el rollout greedy del self-critical
    sobre los MISMOS escenarios y nodos, en el mismo loop.

    Con con_greedy el entorno tiene 2B filas: las B primeras samplean y las B siguientes (copias de los mismos
    episodios) toman el argmax, en un solo forward por paso (decoder.act_mixto). En cada paso el agente solo procesa
    las filas activas: las que ya terminaron no pasan por la red (el entorno les da una acción ficticia que ignora).
    El greedy da exactamente lo mismo que greedy_rollout(...).env_reward.

    amp: dtype de la precisión mixta de la red (_forward); las features y el entorno van en su propia precisión.
    acel: _AceleradorRollout de `env` (config.COMPILAR_ROLLOUT) o None (sin compilar). Mismas operaciones.

    Retorna (transiciones, r_greedy): las transiciones de las filas muestreadas activas concatenadas (tensores
    (n, ...)), con el episodio `ep` y el paso `t` de cada una; r_greedy (B,) la recompensa del entorno del greedy
    (None sin con_greedy).
    """
    B = len(start_nodes)
    copias = 2 if con_greedy else 1                      # las filas del greedy comparten los escenarios (env.reset)
    if con_greedy:
        start_nodes = np.concatenate([start_nodes, start_nodes])
    dev = env.device
    if acel is not None and acel.env is not env:
        raise ValueError("el _AceleradorRollout es de otro entorno")
    features = construir_features if acel is None else acel.features
    paso_env = env.step if acel is None else acel.paso
    masks = env.reset(escenarios, start_nodes, copias)
    claves = _FEATS + ("opciones", "current_node")
    n_filas = env.B
    active = env.active.clone()                   # una fila sin ninguna jugada desde casa no sale (sin transiciones)
    r_greedy = torch.zeros(B, dtype=torch.float32, device=dev) if con_greedy else None
    trans = defaultdict(list)
    for t in range(env.max_steps):
        act_cpu = active.cpu()                    # una sola sincronización por paso: filas activas y cuántas muestrean
        idx_cpu = act_cpu.nonzero().squeeze(1)
        if idx_cpu.numel() == 0:
            break
        n_s = int(act_cpu[:B].sum())              # las activas muestreadas van primero en idx (índices < B)
        idx = idx_cpu.to(dev)
        feats = {k: x[idx] for k, x in features(env, entradas).items()}
        m = masks[idx]
        if acel is None:
            a, o, lp = _forward(agent, critic, feats, m, n_muestra=n_s, amp=amp)[:3]
        else:
            a, o, lp = acel.red(agent, feats, m, n_s, amp)
        acciones = torch.zeros(n_filas, dtype=torch.long, device=dev)            # inactivas: acción ficticia válida
        opciones = torch.full((n_filas,), OPCION_VACIO, dtype=torch.long, device=dev)
        acciones[idx] = a
        opciones[idx] = o
        rewards, terminated, next_masks = paso_env(acciones, opciones)

        ids = idx[:n_s]                           # episodios muestreados activos en este paso
        for k in claves:
            trans[k].append(_a_guardar(k, feats[k][:n_s], amp))
        for k, x in (("mask", m), ("action", a), ("opcion", o)):
            trans[k].append(x[:n_s])
        trans["log_prob"].append(lp)
        for k, x in (("reward", rewards), ("raw", env.last_raw_reward), ("done", terminated),
                     ("time_violation", env.last_time_violation),
                     ("viajo", ~(env.last_cotizo & ~env.last_gano)),
                     ("cotizo", env.last_cotizo), ("gano", env.last_gano)):
            trans[k].append(x[ids])
        trans["ep"].append(ids)
        trans["t"].append(torch.full_like(ids, t))
        if con_greedy:
            r_greedy += torch.where(active[B:], rewards[B:], torch.zeros_like(r_greedy))
        masks = next_masks
        active = active & ~terminated
    if bool(active.any()):
        # max_pasos_cotizacion bastan para cerrar cualquier ciclo: un episodio activo aquí sería un bug.
        raise RuntimeError(f"{int(active.sum())} episodios no terminaron dentro del techo de {env.max_steps} pasos")
    tr = {k: torch.cat(v) for k, v in trans.items()}
    tr["value"] = _valores(critic, tr, amp)
    return tr, r_greedy


def _copia_a_cpu(x: torch.Tensor) -> tuple:
    """Empieza a copiar `x` a la CPU sin esperar a la GPU: (copia, evento). Leer con _leer_copia."""
    if x.device.type != "cuda":
        return x, None
    y = x.to("cpu", non_blocking=True)            # destino en memoria fijada: la copia es asíncrona
    ev = torch.cuda.Event()
    ev.record()
    return y, ev


def _leer_copia(copia: tuple) -> list:
    """Espera solo hasta que la copia de _copia_a_cpu terminó (no al resto de la cola de la GPU) y la devuelve."""
    y, ev = copia
    if ev is not None:
        ev.synchronize()
    return y.tolist()


def _registrar_minibatch(stats: dict, copia: tuple) -> bool:
    """Agrega los escalares de un minibatch de PPO a `stats`. Devuelve True si su KL pasó de 0.05 (corte): entonces
    solo cuentan su KL y su fracción recortada."""
    kl, clip_frac, tot, pol, vl, ent, ent_p, scl, dl, dm, atascado = _leer_copia(copia)
    stats["kl"].append(kl)
    stats["clip"].append(clip_frac)
    stats["atasco"].append(atascado)
    if kl > 0.05:
        return True
    for k, x in (("total", tot), ("pol", pol), ("val", vl), ("ent", ent), ("ent_p", ent_p), ("sc", scl),
                 ("delta_loss", dl), ("delta", dm)):
        stats[k].append(x)
    return False


class ActorSinAprendizaje(RuntimeError):
    """El PPO dejó de cambiar los pesos del actor (VigiaActor)."""


class VigiaActor:
    """Corta el entrenamiento tras `max_updates` updates SEGUIDOS con |KL| < kl_min o no finita: el actor quedó muerto
    (puntero saturado sin gradiente, o NaN en la red) y lo que siga no entrena. Cualquier update sano repone la cuenta."""

    def __init__(self, max_updates: int, kl_min: float):
        self.max_updates, self.kl_min = int(max_updates), float(kl_min)
        self.seguidos = 0

    def revisar(self, update: int, kl: float) -> None:
        sin_cambio = not math.isfinite(kl) or abs(kl) < self.kl_min
        self.seguidos = self.seguidos + 1 if sin_cambio else 0
        if self.seguidos >= self.max_updates:
            raise ActorSinAprendizaje(
                f"El actor no está aprendiendo desde el update {update - self.seguidos + 1}: {self.seguidos} updates "
                f"seguidos con KL < {self.kl_min:g} o no finita (última: {kl:g}). El mejor checkpoint de validación "
                f"anterior sigue guardado; el último no se escribe.")


class PesosNoFinitos(RuntimeError):
    """Algún peso del actor o del crítico es NaN o infinito: el modelo no sirve y no se recupera."""


def exigir_pesos_finitos(agent, critic, cuando: str) -> None:
    """PesosNoFinitos si algún tensor de las dos redes tiene NaN o infinito. Una sola sincronización con la GPU."""
    tensores = [(f"{red}.{nombre}", t) for red, m in (("actor", agent), ("critico", critic))
                for nombre, t in m.state_dict().items() if t.is_floating_point()]
    finitos = torch.stack([torch.isfinite(t).all() for _, t in tensores])
    if bool(finitos.all()):
        return
    malos = [n for (n, _), ok in zip(tensores, finitos.tolist()) if not ok]
    raise PesosNoFinitos(f"pesos con NaN o infinito {cuando}: {len(malos)} de {len(tensores)} tensores "
                         f"(p. ej. {malos[0]})")


class RolloutNoFinito(RuntimeError):
    """El rollout muestreó con filas sin destino u opción válida, o con logits NaN o infinitos. Sin esto el multinomial
    de CUDA aborta con un assert asíncrono ("probability tensor contains either inf, nan or element < 0") que deja el
    contexto muerto y no dice dónde nació."""


def exigir_rollout_sano(update: int, diag: dict) -> None:
    """RolloutNoFinito si el diagnóstico del decoder (AttentionDecoder.leer_diagnostico) no es todo cero. El mensaje
    dice cuántas filas y por dónde empezar a buscar. Lo muestreado en ese update no se usa."""
    if not any(diag.values()):
        return
    cuentas = ", ".join(f"{k}={v}" for k, v in diag.items() if v)
    pistas = []
    if diag.get("destino_sin_validos") or diag.get("precio_sin_validas"):
        pistas.append("filas sin nada válido: la máscara del entorno dejó un destino u opciones de precio vacíos")
    if diag.get("entrada_no_finita"):
        pistas.append("las entradas del decoder (contexto, glimpse o embedding) ya traían NaN o infinito: mirar el "
                      "encoder y el contexto")
    elif diag.get("destino_no_finito") or diag.get("precio_no_finito"):
        pistas.append("las entradas eran finitas y los logits no: mirar la cabeza de precio o el puntero")
    raise RolloutNoFinito(f"rollout del update {update} con filas no muestreables ({cuentas}). " + "; ".join(pistas))


# ── Checkpoint reanudable ────────────────────────────────────────────────────

RESUME_VERSION = 1


def ruta_reanudacion(best_checkpoint_path: str) -> str:
    """am_checkpoint_200nodes_best.pt → am_checkpoint_200nodes_resume.pt (en la misma carpeta)."""
    base = os.path.splitext(best_checkpoint_path)[0]
    return (base[:-len("_best")] if base.endswith("_best") else base) + "_resume.pt"


def ruta_de_reanudacion_o_none(best_checkpoint_path, recursos) -> str:
    """Dónde guardar/leer la reanudación, o None si no aplica: apagada (RESUME_CADA = 0), sin ruta de checkpoint o en el
    HPO (RecursosEntrenamiento comparte agente y compilaciones entre trials)."""
    if RESUME_CADA <= 0 or not best_checkpoint_path or recursos is not None:
        return None
    return ruta_reanudacion(best_checkpoint_path)


def guardar_reanudacion(ruta: str, estado: dict, firma: dict) -> None:
    """Escribe `estado` en `ruta` de forma atómica (archivo temporal y os.replace): si el proceso muere a la mitad queda
    el guardado anterior entero, nunca uno cortado."""
    tmp = ruta + ".tmp"
    torch.save({"version": RESUME_VERSION, "firma": firma, **estado}, tmp)
    os.replace(tmp, ruta)


def cargar_reanudacion(ruta: str, firma: dict):
    """El estado guardado en `ruta`, o None si no hay archivo, no se puede leer o es de otra corrida (otra `firma`: otro
    tamaño, otro número de updates, otra semilla…). Nunca lanza: lo peor que pasa es empezar de cero, con un aviso."""
    if not os.path.exists(ruta):
        return None
    try:
        est = torch.load(ruta, map_location="cpu", weights_only=False)
    except Exception as e:     # noqa: BLE001 — archivo cortado, de otra versión de torch…
        print(f"AVISO: no se pudo leer {ruta} ({type(e).__name__}); se entrena desde cero.")
        return None
    if est.get("version") != RESUME_VERSION or est.get("firma") != firma:
        print(f"AVISO: {ruta} no es de esta corrida (otra versión, tamaño, semilla o número de updates); se ignora.")
        return None
    return est


def resumen_no_finitos(training_log: list):
    """Texto si algún update del entrenamiento dejó una KL, pérdida, recompensa o validación NaN o infinita; None si
    ninguno (en un entrenamiento sano no pasa nunca)."""
    claves = ("kl_divergence", "total_loss", "value_loss", "reward", "val_score")
    malos = [e["update"] for e in training_log
             if any(not math.isfinite(e[k]) for k in claves if e.get(k) is not None)]
    if not malos:
        return None
    return f"hubo NaN o infinito en {len(malos)} updates (el primero, el {malos[0]})"


def _gae(tr: dict, B: int, gamma: float, lam: float) -> tuple:
    """Ventajas, retornos (λ-retornos) y el retorno del estado SIGUIENTE de cada transición, con GAE, vectorizado
    sobre los B episodios. Las transiciones de un episodio ocupan los pasos 0 … len−1 sin huecos (la fila está activa
    hasta que termina) y el valor después del último es 0 (también su retorno siguiente)."""
    dev = tr["reward"].device
    P = int(tr["t"].max()) + 1
    R = torch.zeros(B, P + 1, device=dev)
    V = torch.zeros(B, P + 1, device=dev)
    hay = torch.zeros(B, P + 1, dtype=torch.bool, device=dev)
    R[tr["ep"], tr["t"]] = tr["reward"].float()
    V[tr["ep"], tr["t"]] = tr["value"].float()
    hay[tr["ep"], tr["t"]] = True
    adv = torch.zeros(B, P + 1, device=dev)
    for t in range(P - 1, -1, -1):
        sig = hay[:, t + 1].float()
        delta = R[:, t] + gamma * V[:, t + 1] * sig - V[:, t]
        adv[:, t] = delta + gamma * lam * adv[:, t + 1] * sig
    ventajas = adv[tr["ep"], tr["t"]]
    ret_grid = (adv + V) * hay.float()                                       # 0 donde no hay transición
    return ventajas, ventajas + tr["value"].float(), ret_grid[tr["ep"], tr["t"] + 1]


# ─────────────────────────────────────────────────────────────────────────────
# Función principal de entrenamiento
# ─────────────────────────────────────────────────────────────────────────────

class RecursosEntrenamiento:
    """Lo que sobrevive entre llamadas consecutivas a run_am_training en un mismo proceso (el trabajador persistente
    del HPO, hpo_optuna.py): entorno, entradas del agente, validación, las versiones compiladas (rollout y update PPO)
    y los objetos de la red y del crítico.

    Para qué: compilar (unos minutos) y armar el entorno/validación se paga UNA vez por proceso y no una vez por
    trial. Reusar los mismos objetos de la red importa: los CUDA graphs guardan las direcciones de los parámetros, y con
    un modelo nuevo por trial habría que regrabarlos (y Dynamo podría recompilar). Cada entrenamiento crea su red con
    el mismo consumo de números aleatorios que sin recursos y copia esos pesos iniciales EN EL SITIO a la red guardada
    (load_state_dict), así que el entrenamiento es el mismo; los optimizadores, schedulers y el GradScaler son nuevos.
    Los hiperparámetros del HPO entran a lo compilado como tensor (coeficientes_ppo): cambiarlos no recompila.
    Solo para entrenamientos desde cero (sin pretrained_agent) de un mismo tamaño y mismos datos."""

    def __init__(self):
        self.clave = None
        self.env = self.entradas = self.val = self.acel = self.grafo = None
        self.escenarios = None            # tensores donde sortea cada update (el rollout grabado apunta a ellos)
        self.perdidas_compiladas = None
        self.agent = self.critic = None
        self.ppo_fallo = self.rollout_fallo = False   # una compilación que falló no se reintenta en el trial siguiente
        self.grafo_fallo = False                      # ídem para el rollout grabado (rollout_grafo.RolloutGrafo)
        self.ppo_probado = False                      # el update PPO compilado ya corrió una vez sin errores


def run_am_training(
    time_matrix,
    distance_arr:   np.ndarray,
    diesel_arr:     np.ndarray,
    num_nodes:      int,
    market_process,                           # MarketProcess: cada episodio es un escenario simulado del proceso exógeno
    avail_expected_arr: np.ndarray = None,    # [num_nodes, num_nodes] E[loads] histórico (feature avail_prior)
    reward_global_p95: float      = 1.0,
    num_dias:       int = TRAIN_DAYS - TRAIN_START,   # nº de días de entrenamiento (los escenarios solo usan esos días: 15 jun–31 ago)
    pretrained_agent:  AMRoutingAgent = None,
    pretrained_critic: CriticHead     = None,
    best_checkpoint_path: str = None,  # ruta donde se guarda el update con mejor margen de validación; None = no se guarda
    trial_callback: callable = None,   # HPO opcional: fn(step, n_updates, log_entry) -> bool (True = detener ya)
    est_lane: object = None,           # EstadisticasLane (MarketProcess.estadisticas_dow); None ⇒ se calcula aquí
    recursos: RecursosEntrenamiento = None,   # HPO: reusar entorno, validación, compilaciones y red entre trials
    precio: str = "aprendido",         # "aprendido" | "mediana" | "miope" (reglas_precio: ablación del precio)
    historial: dict = None,            # salida: "recompensas", "perdidas" y "training_log", llenos aunque falle
) -> tuple:
    """
    Entrena AMRoutingAgent + CriticHead con PPO, todo en config.DEVICE.

    En cada update se sortean B = PPO_N_EPISODES_PER_UPDATE escenarios (hub inicial, día real inicial, cargas y
    competidores) y se recolecta un episodio en cada uno, en paralelo. `best_checkpoint_path` guarda
    {"agent", "critic"} del update con mejor margen en los episodios fijos de validación (ValidacionSimulada).

    Regla de precio (`precio`): con "mediana" o "miope" la regla pone el precio en el rollout, el self-critical y la
    validación, y el PPO aprende solo el destino; el best_checkpoint la registra.

    Retorna (agent, critic, episode_rewards (list), episode_losses (list), training_log (list de dicts)).
    """
    if recursos is not None and precio != "aprendido":
        raise ValueError("RecursosEntrenamiento (HPO) es solo para precio='aprendido'")
    regla = crear_regla(precio, time_matrix, distance_arr, diesel_arr, DEVICE)
    marca_precio = {} if regla is None else {"precio": precio}   # en los checkpoints
    d_h, n_heads, n_layers, d_ff = AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF
    # hp(): lo definido en config.HP_POR_NODOS para este tamaño manda; si no cambia el valor, se usa el global del
    # módulo (que hpo_optuna.aplicar_hiperparametros sobreescribe en cada trial del HPO).
    n_episodes_per_update = hp("PPO_N_EPISODES_PER_UPDATE", PPO_N_EPISODES_PER_UPDATE)
    n_ppo_epochs          = PPO_N_EPOCHS
    ppo_batch_size        = PPO_BATCH_SIZE
    lr                    = hp("PPO_LR", PPO_LR)
    entropy_start         = hp("PPO_ENTROPY_COEF_START", PPO_ENTROPY_COEF_START)
    entropy_end           = hp("PPO_ENTROPY_COEF_END",   PPO_ENTROPY_COEF_END)
    lr_final_frac         = hp("LR_FINAL_FRAC", LR_FINAL_FRAC)
    gamma, gae_lambda, clip_eps, grad_clip = PPO_GAMMA, PPO_GAE_LAMBDA, PPO_CLIP_EPS, PPO_GRAD_CLIP
    entropy_precio_start  = hp("PPO_ENTROPY_COEF_PRECIO_START", PPO_ENTROPY_COEF_PRECIO_START)
    entropy_precio_end    = hp("PPO_ENTROPY_COEF_PRECIO_END",   PPO_ENTROPY_COEF_PRECIO_END)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    n_updates      = get_n_updates(num_nodes)
    total_episodes = n_updates * n_episodes_per_update
    num_train_days = min(int(num_dias), TRAIN_DAYS - TRAIN_START)   # nunca más allá del período de entrenamiento
    ultimo_dia = TRAIN_START + num_train_days - 1                   # último día absoluto de los escenarios

    # ── Modelos ───────────────────────────────────────────────────────────────
    agent  = pretrained_agent  if pretrained_agent  is not None \
             else AMRoutingAgent(num_nodes, d_h, n_heads, n_layers, d_ff, device=DEVICE,
                                 pre_norm=AM_PRE_NORM, dropout=AM_DROPOUT)
    critic = pretrained_critic if pretrained_critic is not None \
             else CriticHead(d_h, n_heads, CRITIC_N_LAYERS, d_ff, pre_norm=AM_PRE_NORM,
                             dropout=AM_DROPOUT).to(DEVICE)
    agent.to(DEVICE)
    critic.to(DEVICE)
    if recursos is not None:
        if pretrained_agent is not None or pretrained_critic is not None:
            raise ValueError("RecursosEntrenamiento es solo para entrenamientos desde cero (sin pretrained_*)")
        clave = (int(num_nodes), id(market_process), DEVICE.type)
        if recursos.clave not in (None, clave):
            raise ValueError("RecursosEntrenamiento de otro tamaño, mercado o dispositivo")
        recursos.clave = clave
        if recursos.agent is None:
            recursos.agent, recursos.critic = agent, critic
        else:
            # Pesos iniciales de este entrenamiento (recién sorteados arriba) copiados en el sitio: mismas direcciones
            # de memoria que las que grabaron los CUDA graphs.
            with torch.no_grad():
                recursos.agent.load_state_dict(agent.state_dict())
                recursos.critic.load_state_dict(critic.state_dict())
            agent, critic = recursos.agent, recursos.critic

    # Optimizers separados. Actor con AdamW (weight_decay es el regularizador PPO-safe primario). El resto se ajusta por
    # regresión, con Adam puro: el crítico (su encoder al LR del actor, su MLP final PPO_LR_CRITICO_MULT× más rápido) y
    # la cabeza de continuación (W, L) de la cabeza de precio, que sale del actor (no la mueve el gradiente de política).
    delta_params = list(agent.decoder.precio.delta.parameters())
    ids_delta = {id(p) for p in delta_params}
    actor_params = [p for p in agent.parameters() if id(p) not in ids_delta]
    regresion_params = list(critic.parameters()) + delta_params
    # fused: un solo kernel por paso del optimizador en la GPU (mismo algoritmo; en CPU no aplica).
    fused = DEVICE.type == "cuda"
    actor_optimizer  = torch.optim.AdamW(actor_params, lr=lr, weight_decay=PPO_WEIGHT_DECAY, fused=fused)
    lr_regresion = lr * PPO_LR_CRITICO_MULT
    critic_optimizer = torch.optim.Adam([
        {"params": critic.parametros_encoder(), "lr": lr},
        {"params": critic.parametros_cabeza(), "lr": lr_regresion},
        {"params": delta_params, "lr": lr_regresion},
    ], lr=lr_regresion, fused=fused)

    # Precisión mixta (config.PRECISION_MIXTA): con fp16 el GradScaler escala la pérdida para que los gradientes no se
    # vayan a cero, y salta el paso si alguno se desborda. Con bf16 o float32 el escalador está apagado y no hace nada
    # (scale, unscale_ y step quedan como un backward y un step normales).
    amp = dtype_mixta(DEVICE)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=amp == torch.float16)
    if amp is not None:
        print(f"Precisión mixta  : {str(amp).replace('torch.', '')} en el rollout y el update PPO"
              f"{' (con GradScaler)' if scaler.is_enabled() else ''}; validación y evaluación en float32")
    # torch.compile del forward + pérdidas de los minibatches completos del update PPO (config.COMPILAR_PPO). Comparte
    # los parámetros con agent y critic; compila en la primera llamada (forma fija: dynamic=False). Con
    # MODO_COMPILAR = "reduce-overhead" el forward y el backward quedan grabados como CUDA graphs.
    # Con `recursos` se reusa la MISMA envoltura entre entrenamientos (una envoltura nueva de torch.compile es otro
    # backend para Dynamo y recompilaría desde cero).
    if recursos is not None and recursos.perdidas_compiladas is not None:
        perdidas_compiladas = recursos.perdidas_compiladas
    elif COMPILAR_PPO and not (recursos is not None and recursos.ppo_fallo):
        perdidas_compiladas = torch.compile(_perdidas_ppo, dynamic=False, mode=MODO_COMPILAR)
        if recursos is not None:
            recursos.perdidas_compiladas = perdidas_compiladas
    else:
        perdidas_compiladas = None
    compilacion_probada = recursos is not None and recursos.ppo_probado
    if perdidas_compiladas is not None:
        print(f"torch.compile    : forward + pérdidas de los minibatches completos del update PPO (modo {MODO_COMPILAR})")

    # LR con decaimiento coseno: cada LR baja desde su valor inicial hasta LR_FINAL_FRAC de ese valor
    # al terminar n_updates (un scheduler.step() al final de cada update).
    schedulers = []
    if USE_LR_COSINE:
        def _cos(u, n=n_updates, f=lr_final_frac):
            return f + (1.0 - f) * 0.5 * (1.0 + math.cos(math.pi * min(u, n) / max(n, 1)))
        schedulers = [torch.optim.lr_scheduler.LambdaLR(o, _cos) for o in (actor_optimizer, critic_optimizer)]

    # ── Entorno, entradas fijas del agente y validación (una sola vez) ────────
    if recursos is not None and recursos.env is not None:
        # Mismo proceso, mismo tamaño y mismos datos: el entorno (se reinicia en cada rollout), las entradas fijas, la
        # validación (escenarios fijos de septiembre) y el rollout compilado del entrenamiento anterior.
        env, entradas, val, acel, grafo = recursos.env, recursos.entradas, recursos.val, recursos.acel, recursos.grafo
    else:
        if est_lane is None and USE_CONTINUATION_FEATURES:
            est_lane = market_process.estadisticas_dow(distance_arr, diesel_arr)
        env = VectorRoutingEnv(time_matrix, distance_arr, diesel_arr, market_process, device=DEVICE)
        entradas = EntradasAgente.crear(env, avail_expected_arr, est_lane, reward_global_p95, regla=regla)
        # Rollout con el paso entero grabado en CUDA graphs (config.ROLLOUT_GRAFO); si no, el tronco compilado
        # (config.COMPILAR_ROLLOUT). Con el grabado, _AceleradorRollout solo se crea si el grabado falla.
        grafo = (RolloutGrafo(env, entradas, n_episodes_per_update, con_greedy=USE_SELF_CRITICAL,
                              compilar=COMPILAR_ROLLOUT, copiar_escenarios=False)
                 if ROLLOUT_GRAFO and not (recursos is not None and recursos.grafo_fallo) else None)
        acel = _AceleradorRollout(env) if COMPILAR_ROLLOUT and grafo is None else None
        val = ValidacionSimulada(market_process, env, entradas, num_nodes)
        if recursos is not None:
            recursos.env, recursos.entradas, recursos.val, recursos.acel = env, entradas, val, acel
            recursos.grafo = grafo
    if grafo is not None:
        print(f"Rollout grabado  : paso completo (features, red, muestreo, env.step, transiciones) en CUDA graphs, "
              f"cubetas de {CUBETA_ROLLOUT} filas{' (piezas compiladas con inductor)' if grafo.compilar else ''}")
    elif acel is not None:
        print(f"torch.compile    : features, env.step y tronco de la red del rollout (tronco en modo {MODO_COMPILAR}, "
              f"cubetas de {CUBETA_ROLLOUT} filas)")
    print(f"Regla de precio  : {precio}")
    claves_ppo = _FEATS + ("opciones", "current_node")
    gen_escenarios = torch.Generator(device=DEVICE).manual_seed(MARKET_SEED_TRAIN)   # escenarios de entrenamiento
    n_salida = dias_de_salida(num_train_days)

    print(f"\n--- Entrenamiento AM-PPO en {DEVICE}: {total_episodes} episodios "
          f"({n_updates} updates × {n_episodes_per_update} ep/update) ---")
    print("Mercado: realizaciones diarias — cada episodio sortea una vez hub inicial, día real inicial.")
    print(f"Validación: {val.M} episodios fijos con salida en septiembre (semilla {MARKET_SEED_VAL})")

    best_score = -np.inf
    ventana = deque(maxlen=CKPT_WINDOW)     # selección por media móvil: pesos (CPU) y score de las últimas validaciones
    best_ma = -np.inf
    ckpt_update = ckpt_score = None
    best_pesos = None                       # {"agent", "critic"} (CPU) del mejor checkpoint
    episode_rewards, episode_losses, training_log = [], [], []
    if historial is not None:               # las mismas listas: si el entrenamiento se corta, quien llama las tiene
        historial.update(recompensas=episode_rewards, perdidas=episode_losses, training_log=training_log)
    fases_acum, updates_acum = defaultdict(float), 0

    primer_rollout = True
    # Todos los updates se sortean en los mismos tensores (con N grande son lo que más memoria ocupa).
    escenarios = None if recursos is None else recursos.escenarios

    @torch.no_grad()
    def recolectar(escenarios, start_nodes) -> tuple:
        """(transiciones, r_greedy) del rollout de B episodios: el grabado en CUDA graphs (rollout_grafo) y, si falla,
        grabado sin compilar, después el tronco compilado (_AceleradorRollout) y por último el rollout sin compilar."""
        nonlocal grafo, acel, primer_rollout
        t0 = time.perf_counter()
        tr = r_greedy = None
        while tr is None and grafo is not None:
            fallo = None
            try:
                tr, r_greedy = grafo.rollout(agent, critic, escenarios, start_nodes, amp=amp)
            except Exception as e:      # noqa: BLE001 — respaldo: grabado sin compilar, después el rollout sin grabar
                if type(e).__name__ == "AcceleratorError" or "CUDA error" in str(e):
                    # Un fallo de kernel deja el contexto CUDA inutilizable: ningún respaldo puede seguir en este proceso.
                    raise RuntimeError("el rollout grabado provocó un error de CUDA (el contexto de la GPU queda "
                                       "inutilizable; no hay respaldo posible dentro de este proceso). Para entrenar "
                                       "sin el rollout grabado: variable de entorno ROLLOUT_GRAFO=0") from e
                fallo = f"{type(e).__name__}: {e}"
            if fallo is not None:
                # Fuera del except: la excepción (y con ella los tensores del intento) ya se soltó.
                compilado = grafo.compilar
                print(f"AVISO: el rollout grabado{' (compilado)' if compilado else ''} falló ({fallo}); se sigue "
                      f"{'grabando sin compilar' if compilado else 'con el rollout sin grabar'}.")
                grafo.liberar()
                grafo = None
                if recursos is not None:
                    recursos.grafo = None
                _liberar_memoria()
                grafo = (RolloutGrafo(env, entradas, n_episodes_per_update, con_greedy=USE_SELF_CRITICAL,
                                      compilar=False, copiar_escenarios=False) if compilado else None)
                if grafo is None and COMPILAR_ROLLOUT and acel is None:
                    acel = _AceleradorRollout(env)
                if recursos is not None:
                    recursos.grafo, recursos.acel, recursos.grafo_fallo = grafo, acel, grafo is None
        if tr is not None:
            if primer_rollout:
                print(f"Rollout grabado: {len(grafo.grafos)} grafos"
                      f"{', verificados contra el paso sin grabar' if grafo.verificado else ' (sin grabar)'}; "
                      f"primer rollout en {time.perf_counter() - t0:.0f} s (incluye compilar y grabar)")
        else:
            fallo = None
            try:
                tr, r_greedy = _rollout(agent, critic, env, escenarios, start_nodes, entradas,
                                        con_greedy=USE_SELF_CRITICAL, amp=amp, acel=acel)
            except Exception as e:      # noqa: BLE001 — una falla de compilación cae a eager (rollout desde cero)
                if acel is None:
                    raise
                fallo = f"{type(e).__name__}: {e}"
            if fallo is not None:       # fuera del except: los tensores del intento ya se soltaron
                print(f"AVISO: el rollout compilado falló ({fallo}); se sigue sin compilar.")
                acel = None
                if recursos is not None:
                    recursos.acel, recursos.rollout_fallo = None, True
                _liberar_memoria()
                tr, r_greedy = _rollout(agent, critic, env, escenarios, start_nodes, entradas,
                                        con_greedy=USE_SELF_CRITICAL, amp=amp)
            if acel is not None and primer_rollout:
                print(f"torch.compile del rollout: primer rollout en {time.perf_counter() - t0:.0f} s "
                      f"(incluye la compilación)")
        primer_rollout = False
        return tr, r_greedy

    def retropropagar(args) -> torch.Tensor:
        """Pérdidas de un minibatch (_perdidas_ppo con `args`) y su backward (con el escalador de fp16), con la versión
        compilada en los minibatches completos (forma fija; el último de la época, sin compilar). Si la primera llamada
        compilada falla, sigue sin compilar. Deja los gradientes listos (el paso del optimizador lo da quien llama) y
        devuelve la fila de escalares del log, en el dispositivo."""
        nonlocal perdidas_compiladas, compilacion_probada
        compilar = perdidas_compiladas is not None and args[4].shape[0] == ppo_batch_size
        agent.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        if compilar:
            # CUDA graphs: empieza una iteración nueva (las salidas del minibatch anterior ya no se usan: su fila del
            # log ya se copió o se acumuló).
            torch.compiler.cudagraph_mark_step_begin()
        if compilar and not compilacion_probada:
            # Primera llamada compilada (compila forward y backward): si falla, sigue sin compilar.
            t0 = time.perf_counter()
            total = fila = fallo = None
            try:
                total, fila = perdidas_compiladas(*args)
                scaler.scale(total).backward()
                compilacion_probada = True
                if recursos is not None:
                    recursos.ppo_probado = True
                print(f"torch.compile del update PPO: listo en {time.perf_counter() - t0:.0f} s")
            except Exception as e:      # noqa: BLE001 — cualquier falla de compilación cae a eager
                fallo = f"{type(e).__name__}: {e}"
            if fallo is not None:
                # Fuera del except y sin el grafo de autograd del intento (total): sus activaciones se liberan antes
                # del reintento sin compilar.
                print(f"AVISO: torch.compile del update PPO falló ({fallo}); se sigue sin compilar.")
                total = fila = None
                perdidas_compiladas = None
                if recursos is not None:
                    recursos.perdidas_compiladas, recursos.ppo_fallo = None, True
                agent.zero_grad(set_to_none=True)
                critic.zero_grad(set_to_none=True)
                _liberar_memoria()
                total, fila = _perdidas_ppo(*args)
                scaler.scale(total).backward()
        else:
            total, fila = (perdidas_compiladas if compilar else _perdidas_ppo)(*args)
            scaler.scale(total).backward()
        return fila

    vigia = VigiaActor(VIGIA_ACTOR_UPDATES, VIGIA_KL_MIN)

    # Reanudación: si una corrida anterior de esta misma configuración murió, sigue desde su último guardado.
    resume_path = ruta_de_reanudacion_o_none(best_checkpoint_path, recursos)
    firma = {"num_nodes": int(num_nodes), "n_updates": int(n_updates), "n_ep": int(n_episodes_per_update),
             "seed": int(SEED), "lr": float(lr), "amp": str(amp), "precio": precio}
    update_ini, n_reanudaciones, segundos_previos, t_proceso0 = 0, 0, 0.0, time.time()
    est = cargar_reanudacion(resume_path, firma) if resume_path else None
    if est is not None:
        agent.load_state_dict(est["agent"])
        critic.load_state_dict(est["critic"])
        actor_optimizer.load_state_dict(est["actor_optimizer"])
        critic_optimizer.load_state_dict(est["critic_optimizer"])
        scaler.load_state_dict(est["scaler"])
        for sch, sd in zip(schedulers, est["schedulers"]):
            sch.load_state_dict(sd)
        best_score, best_ma, ckpt_update, ckpt_score = est["best_score"], est["best_ma"], est["ckpt_update"], est["ckpt_score"]
        best_pesos = est["best_pesos"]
        # main.py borra am_checkpoint_<N>nodes_best.pt al arrancar y aquí solo se reescribe cuando un update mejora: si
        # tras reanudar ninguno supera al mejor de antes del corte, el archivo no volvería a existir. Se repone del guardado.
        if best_pesos is not None and best_checkpoint_path and not os.path.exists(best_checkpoint_path):
            torch.save(best_pesos, best_checkpoint_path)
        ventana.extend(est["ventana"])
        training_log[:] = est["training_log"]                  # slices: `historial` apunta a las mismas listas
        episode_rewards[:] = est["episode_rewards"]
        episode_losses[:] = est["episode_losses"]
        vigia.seguidos = est["vigia_seguidos"]
        update_ini, n_reanudaciones = int(est["update"]), int(est["reanudaciones"]) + 1
        segundos_previos = float(est["segundos"])             # lo que ya habían entrenado los procesos anteriores
        if historial is not None:
            historial["segundos_previos"] = segundos_previos  # main.py lo suma al tiempo de entrenamiento que reporta
        # Los números aleatorios NO se restauran: otra semilla para cada reintento. Con los mismos, un fallo que depende
        # de una muestra rara (el assert del multinomial) se repetiría idéntico en el mismo update.
        semilla_r = SEED + 1_000_003 * n_reanudaciones + update_ini
        torch.manual_seed(semilla_r)
        np.random.seed(semilla_r % 2**32)
        gen_escenarios.manual_seed(MARKET_SEED_TRAIN + 7919 * n_reanudaciones + update_ini)
        print(f"REANUDACIÓN {n_reanudaciones}: sigue del update {update_ini} de {n_updates} (guardado en {resume_path}); "
              f"los números aleatorios se re-siembran (semilla {semilla_r}).", flush=True)
    del est
    exigir_pesos_finitos(agent, critic, "en el modelo de partida (antes del primer update)")

    # ── Loop principal ────────────────────────────────────────────────────────
    for update in range(update_ini, n_updates):
        t_update0 = time.perf_counter()
        fases     = _Fases()
        progress  = update / max(1, n_updates - 1)
        entropy_coef = entropy_start + (entropy_end - entropy_start) * progress
        entropy_coef_precio = entropy_precio_start + (entropy_precio_end - entropy_precio_start) * progress
        B = n_episodes_per_update

        # ── Fase 1: escenarios y recolección (B episodios en paralelo) ────────────
        with fases("escenarios"):
            # Nodos de inicio balanceados: cada nodo aparece ⌊B/N⌋ veces y el resto al azar.
            start_nodes = np.repeat(np.arange(num_nodes), B // num_nodes)
            if B % num_nodes:
                start_nodes = np.concatenate([start_nodes, np.random.choice(num_nodes, size=B % num_nodes, replace=False)])
            start_nodes = np.random.permutation(start_nodes).astype(np.int64)
            start_days = (TRAIN_START + np.random.randint(0, n_salida, size=B)).astype(np.int64)
            _TANDAS = int(os.environ.get("ROLLOUT_TANDAS", "1"))                    # [auditoria]
            if _TANDAS <= 1:
                escenarios = market_process.sortear_escenarios(start_days, MARKET_DIAS_EPISODIO, ultimo_dia,
                                                               gen_escenarios, salida=escenarios)
            if recursos is not None:
                recursos.escenarios = escenarios

        # Self-critical: el rollout greedy sobre los MISMOS escenarios y nodos va en el mismo loop (2B filas).
        agent.eval()
        critic.eval()
        with fases("rollout"):
            if _TANDAS > 1:                                                          # [auditoria]
                _partes, _rgs = [], []
                for _ix in np.array_split(np.arange(B), _TANDAS):
                    _esc = market_process.sortear_escenarios(start_days[_ix], MARKET_DIAS_EPISODIO, ultimo_dia,
                                                             gen_escenarios)
                    _tr, _rg = recolectar(_esc, start_nodes[_ix])
                    _tr["ep"] = _tr["ep"] + int(_ix[0])
                    if os.environ.get("TRANS_CPU") == "1":                       # [auditoria]
                        for _k in list(_tr):
                            if _tr[_k].dim() >= 3:
                                _tr[_k] = _tr[_k].cpu()
                    _partes.append(_tr); _rgs.append(_rg)
                    del _esc, _tr
                tr = {k: torch.cat([q.pop(k) for q in _partes]) for k in list(_partes[0])}   # [auditoria] suelta cada tanda al juntarla
                r_greedy = torch.cat(_rgs) if _rgs[0] is not None else None
                del _partes, _rgs
            else:
                tr, r_greedy = recolectar(escenarios, start_nodes)

        exigir_rollout_sano(update + 1, agent.decoder.leer_diagnostico())   # una sincronización por update

        with fases("gae"):
            ventajas, retornos, ret_sig = _gae(tr, B, gamma, gae_lambda)
            ep, dev = tr["ep"], tr["reward"].device
            # Objetivo de la continuación (W, L) de la cabeza de precio, en unidades de p95: lo que vino después del
            # tramo en la rama que ocurrió (ganar o perder). Es el reward del paso sin el margen de la lane (queda la
            # penalización si la hubo) más el λ-retorno del estado siguiente; solo cuenta en las cotizaciones.
            y_cont = ((tr["reward"].float() - tr["raw"].float() / REWARD_SCALE_FACTOR + ret_sig)
                      * (REWARD_SCALE_FACTOR / max(float(reward_global_p95), 1e-6)))
            n_tr = ep.numel()
            r_ep = torch.zeros(B, device=dev).index_add_(0, ep, tr["reward"].float())
            n_pasos_ep = torch.zeros(B, dtype=torch.long, device=dev).index_add_(0, ep, torch.ones_like(ep))
            con_tr = n_pasos_ep > 0                        # episodios con al menos una transición
            sc_ep = None
            if USE_SELF_CRITICAL:
                sc_raw = (r_ep - r_greedy)[con_tr]
                sc_norm = torch.zeros(B, device=dev)
                sc_norm[con_tr] = (sc_raw - sc_raw.mean()) / (sc_raw.std(unbiased=False) + 1e-8)
                sc_ep = sc_norm[ep]                        # ventaja self-critical de cada transición

        # ── Fase 2: actualización PPO ─────────────────────────────────────────
        agent.train()
        critic.train()
        stats = defaultdict(list)
        apply_self_critical = USE_SELF_CRITICAL and update >= SELF_CRITICAL_WARMUP_UPDATES
        with fases("ppo"):
            # Los escalares de cada minibatch (KL, clip, pérdidas) se copian a la CPU sin esperar a la GPU y se leen
            # un minibatch después: mientras la CPU revisa la KL del minibatch anterior, la GPU ya calcula el
            # siguiente. Corte por KL: si la KL de un minibatch pasa de 0.05 se dejan las épocas que faltan; con la
            # lectura diferida el minibatch siguiente ya se aplicó (a lo más un paso más que leyendo en el acto).
            kl_too_high = False
            pendiente = None
            # Lo que cambia entre updates va como tensor (la versión compilada no se recompila).
            coefs = coeficientes_ppo(entropy_coef, entropy_coef_precio, apply_self_critical,
                                     SELF_CRITICAL_COEF, clip_eps, dev)
            sc_todas = sc_ep if sc_ep is not None else torch.zeros(n_tr, device=dev)
            for _ in range(n_ppo_epochs):
                perm = torch.randperm(n_tr, device=dev)
                if PPO_RELLENAR_MINIBATCH and n_tr > ppo_batch_size:     # todos los minibatches completos (config.py)
                    perm = torch.cat((perm, perm[:-n_tr % ppo_batch_size]))
                for ini in range(0, n_tr, ppo_batch_size):
                    idx = perm[ini:ini + ppo_batch_size]
                    args = (agent, critic, ({} if int(os.environ.get("PPO_MICRO", "1")) > 1
                                            else {k: _g(tr[k], idx) for k in claves_ppo}), tr["mask"][idx], tr["action"][idx],
                            tr["opcion"][idx], tr["log_prob"][idx], retornos[idx], ventajas[idx],
                            tr["cotizo"][idx].float(), tr["gano"][idx], y_cont[idx], sc_todas[idx], coefs, amp)
                    _M = int(os.environ.get("PPO_MICRO", "1"))                     # [auditoria]
                    if _M <= 1:
                        fila = retropropagar(args)
                    else:
                        agent.zero_grad(set_to_none=True)
                        critic.zero_grad(set_to_none=True)
                        _adv = ventajas[idx]
                        _adv = ((_adv - _adv.mean()) / (_adv.std(unbiased=False) + 1e-8)).clamp(-5.0, 5.0)
                        _cot = tr["cotizo"][idx].float()
                        _ACUM.update(fuera=True, ncot=_cot.sum().clamp_min(1.0))
                        fila, _n = 0.0, idx.numel()
                        for _j in torch.arange(_n, device=dev).tensor_split(_M):
                            if _j.numel() == 0:                                  # [auditoria] pedazo vacío
                                continue
                            _i = idx[_j]
                            _ACUM["peso"] = _j.numel() / _n
                            _tot, _f = _perdidas_ppo(agent, critic, {k: _g(tr[k], _i) for k in claves_ppo},
                                                     tr["mask"][_i], tr["action"][_i], tr["opcion"][_i],
                                                     tr["log_prob"][_i], retornos[_i], _adv[_j], _cot[_j],
                                                     tr["gano"][_i], y_cont[_i], sc_todas[_i], coefs, amp)
                            scaler.scale(_tot).backward()
                            fila = fila + _f * _ACUM["peso"]
                            del _tot, _f
                        _ACUM.update(fuera=False, peso=1.0, ncot=None)
                    scaler.unscale_(actor_optimizer)
                    scaler.unscale_(critic_optimizer)
                    nn.utils.clip_grad_norm_(actor_params, grad_clip)
                    scaler.step(actor_optimizer)
                    nn.utils.clip_grad_norm_(list(critic.parameters()), grad_clip)
                    nn.utils.clip_grad_norm_(delta_params, grad_clip)
                    scaler.step(critic_optimizer)
                    scaler.update()

                    actual = _copia_a_cpu(fila)
                    if pendiente is not None and _registrar_minibatch(stats, pendiente):
                        _registrar_minibatch(stats, actual)          # el minibatch que ya se aplicó
                        kl_too_high = True
                        break
                    pendiente = actual
                if kl_too_high:   # sale también de n_ppo_epochs
                    break
            if pendiente is not None and not kl_too_high:
                _registrar_minibatch(stats, pendiente)

        # ── Diagnósticos del update (en el dispositivo; a la CPU solo los escalares) ──
        with torch.no_grad():
            ret_all, val_all = retornos, tr["value"].float()
            var_ret = ret_all.var(unbiased=False)
            explained_var = float(1.0 - (ret_all - val_all).var(unbiased=False) / (var_ret + 1e-8)) if var_ret > 1e-8 else 0.0
            r_ep_c = r_ep[con_tr]
            n_ep = int(con_tr.sum())
            update_ep_rewards = r_ep_c.cpu().tolist()
            largo = torch.zeros(B, dtype=torch.long, device=dev).index_add_(0, ep, tr["viajo"].long())
            ult = torch.zeros(B, dtype=torch.long, device=dev).scatter_reduce_(0, ep, torch.arange(n_tr, device=dev),
                                                                                "amax", include_self=False)
            viol_ep = tr["time_violation"][ult] & con_tr
            n_cot = int(tr["cotizo"].sum())
            n_gan = int(tr["gano"].sum())
            nivel_medio = float(tr["opcion"][tr["cotizo"]].float().mean()) if n_cot else float("nan")
            diag_rutas = None
            if n_ep:
                lens = largo[con_tr].cpu().numpy()
                diag_rutas = {"n_episodes": int(len(lens)), "mean_length": float(lens.mean()),
                              "p50_length": float(np.percentile(lens, 50)),
                              "p90_length": float(np.percentile(lens, 90)), "max_length": int(lens.max()),
                              "time_violation_rate": float(viol_ep[con_tr].float().mean())}

        avg_reward = float(np.mean(update_ep_rewards)) if update_ep_rewards else 0.0
        episode_rewards.extend(update_ep_rewards)
        media = lambda k: float(np.mean(stats[k])) if stats[k] else 0.0
        episode_losses.append(media("total"))

        log_entry = {
            "update": update + 1, "reward": avg_reward, "total_loss": media("total"), "policy_loss": media("pol"),
            "value_loss": media("val"), "entropy": media("ent"), "kl_divergence": media("kl"),
            "clip_fraction": media("clip"), "explained_var": explained_var, "entropy_coef": entropy_coef,
            "diag_rutas": diag_rutas,
        }
        if USE_SELF_CRITICAL:
            sc_raw_mean = float((r_ep - r_greedy)[con_tr].mean()) if n_ep else 0.0
            log_entry["r_greedy_avg"] = float(r_greedy[con_tr].mean()) if n_ep else 0.0
            log_entry["sc_advantage_mean"] = sc_raw_mean
            log_entry["sc_loss_value"] = media("sc")
        # Del rollout muestreado: cuántas cotizaciones se ganan, en qué nivel se cotiza y cuántas por episodio.
        log_entry["entropy_precio"]      = media("ent_p")
        log_entry["entropy_coef_precio"] = entropy_coef_precio
        log_entry["tasa_aceptacion"]     = n_gan / n_cot if n_cot else float("nan")
        log_entry["nivel_medio"]         = nivel_medio
        log_entry["cotizaciones_por_ep"] = n_cot / max(n_ep, 1)
        log_entry["rechazos_por_ep"]     = (n_cot - n_gan) / max(n_ep, 1)
        # Cabeza de continuación del precio: error de la regresión (unidades de p95²) y Δ = W − L medio en las
        # cotizaciones, en USD.
        log_entry["delta_loss"]          = media("delta_loss")
        log_entry["delta_medio_usd"]     = media("delta") * float(reward_global_p95)
        log_entry["puntero_atrapado"]    = media("atasco")      # fracción de decisiones (penalizacion_atasco)
        if update == 0:
            _imprimir_memoria("primer update PPO")

        stop_now = False
        log_freq = max(1, n_updates // 20)
        val_freq = max(1, n_updates // VAL_CHECKS)
        es_log = (update + 1) % log_freq == 0

        with fases("validacion"):
            # Validación con episodios fijos (observacional); guarda el mejor update.
            v = None
            if es_log or (update + 1) % val_freq == 0 or update == n_updates - 1:
                try:                                            # antes de guardar cualquier checkpoint
                    exigir_pesos_finitos(agent, critic, f"en el update {update + 1}")
                except PesosNoFinitos:
                    training_log.append(log_entry)              # el update que falló también queda en el historial
                    raise
                v = val.evaluar(agent)
                log_entry["val"]               = {k: v[k] for k in ("margen", "valid_rate", "tasa_aceptacion",
                                                                    "nivel_medio")}
                log_entry["greedy_reward"]     = v["margen"]
                log_entry["greedy_valid_rate"] = v["valid_rate"]
                log_entry["val_score"] = v["score"]
                if CKPT_SELECTION == "moving_avg":
                    ventana.append({
                        "update": update + 1, "score": v["score"],
                        "agent":  {k: t.detach().cpu().clone() for k, t in agent.state_dict().items()},
                        "critic": {k: t.detach().cpu().clone() for k, t in critic.state_dict().items()},
                    })
                    ma = float(np.mean([w["score"] for w in ventana])) if len(ventana) == CKPT_WINDOW else None
                    if ma is not None and ma > best_ma:
                        best_ma = ma
                        centro = ventana[len(ventana) // 2]         # update CENTRAL de la ventana, no el último
                        ckpt_update, ckpt_score = centro["update"], centro["score"]
                        log_entry["val_best"] = True
                        best_pesos = {"agent": centro["agent"], "critic": centro["critic"], **marca_precio}
                        if best_checkpoint_path:
                            torch.save(best_pesos, best_checkpoint_path)
                    log_entry["val_ma"] = ma
                    log_entry["ckpt_update"] = ckpt_update
                    log_entry["ckpt_score"] = ckpt_score
                elif v["score"] > best_score:
                    best_score = v["score"]
                    log_entry["val_best"] = True
                    ckpt_update, ckpt_score = update + 1, v["score"]
                    best_pesos = {"agent":  {k: t.detach().cpu().clone() for k, t in agent.state_dict().items()},
                                  "critic": {k: t.detach().cpu().clone() for k, t in critic.state_dict().items()},
                                  **marca_precio}
                    if best_checkpoint_path:
                        torch.save(best_pesos, best_checkpoint_path)
                if CKPT_SELECTION != "moving_avg":
                    log_entry["ckpt_update"] = ckpt_update
                    log_entry["ckpt_score"] = ckpt_score

        if es_log:
            greedy_valid_rate = v["valid_rate"]
            episodes_done = (update + 1) * n_episodes_per_update
            print(f"  [{num_nodes} nodos] update {update+1:>5}/{n_updates} | episodios {episodes_done:>8}/{total_episodes} "
                  f"| reward_train {avg_reward:6.1f}")
            print(f"    val margen={v['margen']:.0f}usd acept={v['tasa_aceptacion']:.0%} nivel={v['nivel_medio']:.1f}")
            if log_entry.get("val_ma") is not None:
                ckpt = (f" *checkpoint guardado (mejor update={log_entry['ckpt_update']})"
                        if log_entry.get("val_best") else "")
                print(f"    MA({CKPT_WINDOW} val)={log_entry['val_ma']:.0f}usd{ckpt}")
            print(f"    validez={greedy_valid_rate:.0%} | entropía destino={log_entry['entropy']:.3f} "
                  f"| KL={log_entry['kl_divergence']:.4f} | var_explicada={explained_var:.3f}"
                  f" | puntero atrapado={log_entry['puntero_atrapado']:.1%}")
            if diag_rutas is not None:
                print(f"    rutas (rollout): arcos medios={diag_rutas['mean_length']:.1f} "
                      f"| p90={diag_rutas['p90_length']:.0f} | violan tiempo={diag_rutas['time_violation_rate']:.2f}")
            if trial_callback is not None:
                stop_now = bool(trial_callback(update + 1, n_updates, log_entry))

        log_entry["lr_actor"] = actor_optimizer.param_groups[0]["lr"]
        for sch in schedulers:
            sch.step()

        # ── Tiempos por fase (s). "otro" = lo que no cae en ninguna fase medida.
        t_total = time.perf_counter() - t_update0
        for nombre in _FASES_ORDEN:
            log_entry[f"t_{nombre}"] = fases.t.get(nombre, 0.0)
            fases_acum[nombre] += fases.t.get(nombre, 0.0)
        log_entry["t_otro"] = t_total - sum(fases.t.values())
        log_entry["t_total"] = t_total
        fases_acum["otro"] += log_entry["t_otro"]
        fases_acum["total"] += t_total
        updates_acum += 1
        if es_log:
            partes = " | ".join(
                f"{n} {fases_acum[n] / updates_acum:.2f}s ({100 * fases_acum[n] / fases_acum['total']:.0f}%)"
                for n in (*_FASES_ORDEN, "otro") if fases_acum[n] > 0)
            print(f"    tiempos/update ({updates_acum} upd): total {fases_acum['total'] / updates_acum:.2f}s | {partes}")
            fases_acum.clear()
            updates_acum = 0

        if n_reanudaciones:
            log_entry["reanudado_desde"] = update_ini    # el update del que siguió este tramo del entrenamiento
        training_log.append(log_entry)
        vigia.revisar(update + 1, log_entry["kl_divergence"])   # después de validar: el mejor checkpoint ya está
        if resume_path and (update + 1) % RESUME_CADA == 0 and update + 1 < n_updates and not stop_now:
            guardar_reanudacion(resume_path, {
                "update": update + 1, "reanudaciones": n_reanudaciones,
                "segundos": segundos_previos + (time.time() - t_proceso0),
                "agent": agent.state_dict(), "critic": critic.state_dict(),
                "actor_optimizer": actor_optimizer.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                "scaler": scaler.state_dict(), "schedulers": [sch.state_dict() for sch in schedulers],
                "best_score": best_score, "best_ma": best_ma, "ckpt_update": ckpt_update, "ckpt_score": ckpt_score,
                "best_pesos": best_pesos, "ventana": list(ventana), "training_log": training_log,
                "episode_rewards": episode_rewards, "episode_losses": episode_losses,
                "vigia_seguidos": vigia.seguidos}, firma)
        if stop_now:
            break

    # Entrenamientos tan cortos que nunca llenaron la ventana: guarda el centro de lo que haya.
    if CKPT_SELECTION == "moving_avg" and ckpt_update is None and ventana and best_checkpoint_path:
        centro = ventana[len(ventana) // 2]
        torch.save({"agent": centro["agent"], "critic": centro["critic"], **marca_precio}, best_checkpoint_path)
        ckpt_update = centro["update"]
        for e in training_log:
            if e["update"] == ckpt_update:
                e["val_best"] = True
        if training_log:
            training_log[-1]["ckpt_update"] = ckpt_update

    if resume_path and os.path.exists(resume_path):
        os.remove(resume_path)          # terminó bien: otra corrida en esta carpeta no debe seguir de aquí
    print(f"Entrenamiento AM-PPO completo ({num_nodes} nodos).")
    return agent, critic, episode_rewards, episode_losses, training_log
