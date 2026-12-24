"""
model/encoder.py
================
Transformer encoder for the AM-Actor-Critic routing agent.

Componentes:
  NodeFeatureProjection  — proyecta features crudas de nodos a dimensión d_h
  MultiHeadSelfAttention — atención multi-cabeza estándar (scaled dot-product)
  TransformerEncoderLayer — MHA + FFN + LayerNorm con residual
  AttentionEncoder        — apila L capas, produce embeddings por nodo
                            y embedding global del grafo
  ContextNetwork          — combina embedding global + nodo actual + features
                            temporales → vector de contexto h_t

Lo usan AttentionDecoder (destino y precio) con el encoder del actor y CriticHead (V(s)) con su propio encoder y su
propia ContextNetwork.

Features por nodo j (desde la posición actual del camión):
  [0] reward_norm   — ganancia neta del arco actual→j (día actual), normalizada
  [1] time_norm     — tiempo de viaje actual→j, normalizado por max_duration
  [2] dist_norm     — distancia actual→j, normalizada por máximo
  [3] is_depot      — 1.0 si j es el nodo de inicio del episodio, 0.0 si no
  [4] avail_prior   — E[loads] histórico (train) del arco actual→j, normalizado por
                      LOADS_EXPECTED_CLIP y clipeado a [0, 1]. Preserva la magnitud
                      real (avail_expected_arr) en vez de colapsarla a una
                      probabilidad de existencia; es puramente descriptivo.
  [5] reward_abs    — reward crudo / REWARD_GLOBAL_P95, clipeado a [0, 1]; 0 si negativo

Features de continuación (solo con USE_CONTINUATION_FEATURES; i = nodo actual, h = casa, t = tiempo transcurrido,
est = EstadisticasLane de market_process.py: la media del generador por día de la semana, de los días de ENTRENAMIENTO).
Con t_j = llegada a j y dow_j = (dow0 + t_j // 14) % 7. Son datos del mercado, no la salida de ningún baseline: la red
combina sola estas estadísticas en una continuación.
  [6]  home_time     — T[j, h] / MAX_DURATION (tiempo de j a casa)
  [7]  slack_after   — clip((MAX − t_j − T[j,h]) / MAX, 0, 1) (holgura después de j)
  [8]  ret_margin    — clip(G[dow_j, j, h] / p95, −1, 1): margen de la lane de regreso j→casa al precio mediano
  [9]  ret_loads     — min(L[dow_j, j, h], CLIP) / CLIP: cargas esperadas de esa lane
  [10] out_best      — clip(max_{l ∈ F_j} P1·G / p95, −1, 1): valor de la mejor lane que sale de j
  [11] out_loads     — media de min(L, CLIP) / CLIP sobre las lanes salientes factibles
  [12] out_factible  — |F_j| / N: qué fracción de las lanes que salen de j se pueden usar con el tiempo que queda
  [13] a_j           — ubicacion_normalizada(A[dow_j, j]) = a / A_MAX, en [−1, 1]: ubicación media de la aceptación en j
                       ese día de la semana (negativa en un mercado de referencia: es difícil ganar)
  F_j = {l ∉ {i, j, h}: t_j + T[j,l] + T[l,h] ≤ MAX} (hay tiempo de ir de j a l y volver a casa). Para j == h (el ciclo
  termina) [8]-[13] valen 0. La fila j == i no es ninguna jugada (no hay acción de esperar, routing_env): siempre
  está enmascarada, y su reward [0] es 0.

Tablero de HOY en toda la red (también con USE_CONTINUATION_FEATURES): las cargas publicadas hoy (día en que está el
camión) en las lanes que salen de cada j, y su margen a la mediana de hoy, G_hoy = p50_hoy · dist − costo. Es lo
que muestra un load board público. [6-13] son promedios por día de la semana (lo mismo que sabe la DP de B3); estas
describen el régimen del día, que es persistente (la media de cargas de una lane cambia mucho entre días del mismo día
de la semana y se mantiene de un día al siguiente), así que informan también de lo que habrá en j al llegar.
  [14] out_loads_hoy  — media de min(cargas_hoy[j, l], CLIP) / CLIP sobre F_j
  [15] out_best_hoy   — clip(max_{l ∈ F_j, cargas_hoy[j, l] > 0} G_hoy[j, l] / p95, −1, 1); 0 si ninguna tiene carga
  [16] ret_loads_hoy  — min(cargas_hoy[j, h], CLIP) / CLIP: cargas de hoy en la lane de regreso
  [17] ret_margin_hoy — clip(G_hoy[j, h] / p95, −1, 1)
  Mismos casos especiales que [8]-[13]: [16]-[17] valen 0 en j == h; [14]-[15] valen 0 si el ciclo termina en j.

Régimen de HOY (también con USE_CONTINUATION_FEATURES): cuánto se aparta el tablero de hoy de la media de entrenamiento
del mismo día de la semana (est.L[dow_hoy]), con dow_hoy el día de la semana de la visita actual. Es información
observable (el load board de hoy), no del futuro; el régimen es persistente, así que anticipa el mercado de mañana.
Las estadísticas [8]-[13] (y la tabla de B3) son la media de los días de entrenamiento: estas columnas le dicen a la red cuánto corregirlas.
  [18] regimen_red    — clip(log((Σ cargas_hoy + 1) / (Σ L[dow_hoy] + 1)), −2, 2) / 2 sobre toda la red (igual para
                        todo j)
  [19] regimen_j      — lo mismo con las lanes que salen de j
  [20] out_loads_reg  — [11] con cada L multiplicado por exp(clip(log ratio de j, −2, 2)): cargas esperadas en las
                        salientes de j corregidas por el régimen observado hoy en j
  [19]-[20] valen 0 si el ciclo termina en j (como [10]-[15]).

Regreso a casa desde j (config.FEATURES_REGRESO, activado por defecto; build_return_features_batch). Dos columnas al
final de las de continuación; con FEATURES_REGRESO=0 no están y las columnas siguientes se corren 2 lugares atrás:
  [21] caben        — cotizaciones de la lane j→casa que alcanzan a hacerse llegando a t_j (de a COTIZACION_HORAS, y tras la
                   última perdida todavía se vuelve a tiempo), recortadas a COTIZACIONES_MAX_POR_NODO y divididas por él.
                   Da la holgura corta con resolución de un cuarto de hora (en [7] está dividida por MAX_DURATION).
  [22] p_regreso    — probabilidad de ganar al menos una carga de vuelta con esas cotizaciones, cada una a la mediana
                   (p = σ(A[dow_j, j])). Si se llega en el mismo día de mercado, con las cargas publicadas hoy en la
                   lane; si no, P1 · (1 − (1 − p)^min(caben, L / P1)) con las estadísticas del día de llegada.
  Valen 0 si j es casa.

Índice de mercado (columna INDEX_COL: [23] con continuación, [6] sin ella):
  [23] market_index — índice(j, día actual) / desviación del índice histórico (una sola para todos los
                      nodos, calculada en el ajuste). Estado del mercado de salida del nodo j neto del
                      nivel nacional, en desviaciones estándar (market_process.py).

Cotización conjunta (las ÚLTIMAS N_COT_FEATURES columnas):
  [24] dispersion   — (p_0.8 − p_0.2) / p_0.5 de la lane i→j, recortada a [0, 1]
  [25] break_even   — costo / (dist · p_0.5): qué tan cerca está el mínimo rentable de la mediana, en [0, 2] / 2
  [26] intentos     — cargas de la lane i→j que se pueden cotizar todavía en esta visita / COTIZACIONES_MAX_POR_NODO
                      (> 0 si y solo si se puede cotizar)
  [27 … 26+K]       — v_k = P_k·(p_k·d − c) / p95: valor esperado de cotizar cada nivel, recortado a [−1, 1]
  [27+K … 26+2K]    — P_k = σ(a − b·logit(u_k)): probabilidad de ganar con cada nivel
  [27+2K]           — valor de la lane con todos sus intentos (pricing.valor_reintentos) si perderlos vale 0, / p95
  [28+2K]           — lo mismo si perderlos es recorrer la lane vacía (la vuelta): base −c
  Las de [24] en adelante son 0 si la lane no se puede cotizar. Las columnas de cotización entran también a la
  cabeza de precio (model/decoder.PriceHead), que así ve el valor de cada nivel y no solo el embedding.
  Las features [0] y [5] ya son, en ese modo, el margen si se cobrara la mediana (env.reward_rows).

Sin señales de la red (config.SENALES_RED = False): para los nodos j ≠ actual quedan en cero
[14]-[17], [19]-[20], el índice de mercado y las features de arista 2 y 3 (cargas y margen de hoy) de sus lanes; [18],
que es de toda la red, queda en cero en todos. La fila del nodo actual y las estadísticas históricas no cambian.

Las funciones build_*_batch arman las entradas con tensores de torch en el dispositivo del entorno (la GPU en el
servidor), sin loops sobre B ni N: el estado del entorno nunca pasa por la CPU.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from config import HORAS_DIA_MERCADO   # [sim-corregido] antes 14.0 escrito a mano
from config import (
    LTR_CLIP, LOADS_EXPECTED_CLIP, USE_CONTINUATION_FEATURES, COTIZACIONES_MAX_POR_NODO,
    CHECK_TENSORS, USE_EDGE_ATTENTION, ACEPTACION_A_MAX, SENALES_RED, FEATURES_REGRESO,
    COTIZACION_HORAS,
)
from model.debug_utils import check_tensor
from pricing import N_NIVELES, U_NIVELES_ARR, indice_nivel, prob_ganar_t, valor_reintentos_t

# Número de features por nodo — debe coincidir con build_node_features_batch()
N_BASE_NODE_FEATURES  = 6
N_CONT_FEATURES       = 15  # home_time, slack_after + 6 estadísticas de las lanes que salen de j + 4 del tablero de hoy
                            # + 3 del régimen de hoy
N_RETURN_FEATURES     = 2   # regreso a casa desde j (config.FEATURES_REGRESO): al final de las de continuación
if FEATURES_REGRESO:
    N_CONT_FEATURES += N_RETURN_FEATURES
N_INDEX_FEATURES      = 1   # índice de mercado (columna INDEX_COL)
N_COT_FEATURES        = 3 + 2 * N_NIVELES + 2   # cotización conjunta: las últimas columnas
COT_V = slice(3, 3 + N_NIVELES)                              # dentro de las de cotización: v_k
COT_P = slice(3 + N_NIVELES, 3 + 2 * N_NIVELES)              # … y P_k
INDEX_COL = N_BASE_NODE_FEATURES + (N_CONT_FEATURES if USE_CONTINUATION_FEATURES else 0)
COT_COLS  = slice(INDEX_COL + N_INDEX_FEATURES, INDEX_COL + N_INDEX_FEATURES + N_COT_FEATURES)
N_NODE_FEATURES = INDEX_COL + N_INDEX_FEATURES + N_COT_FEATURES

# Con SENALES_RED = False (config): columnas que se ponen en cero en los nodos j ≠ actual (en la fila del nodo actual
# describen su propio tablero) y columnas de toda la red, que se ponen en cero en todos.
_COLS_HOY_OTROS = ((14, 15, 16, 17, 19, 20) if USE_CONTINUATION_FEATURES else ()) + (INDEX_COL,)
if USE_CONTINUATION_FEATURES and FEATURES_REGRESO:
    _COLS_HOY_OTROS += (INDEX_COL - 1,)                    # p_regreso usa las cargas publicadas hoy
_COLS_HOY_RED = (18,) if USE_CONTINUATION_FEATURES else ()
_ARISTAS_HOY = (2, 3)                          # cargas y margen de hoy de la lane

# Features por arista j→l para el sesgo de atención del encoder (build_edge_features_batch, EdgeBias).
N_EDGE_FEATURES = 6
_CANALES_ARISTA = ("duración", "factible", "cargas de hoy", "margen de hoy", "valor esperado", "vuelve a casa")  # solo para mensajes

# Features de contexto de la cotización (último bloque de ContextNetwork): ubicacion_normalizada(a) del nodo actual
# y rechazos en esta visita / COTIZACIONES_MAX_POR_NODO. En cero fuera del modo cotización.
N_COT_CONTEXT = 2


def ubicacion_normalizada(a: torch.Tensor) -> torch.Tensor:
    """a / A_MAX: la ubicación de la aceptación (acotada en [A_MIN, A_MAX]) llevada a [−1, 1] si A_MIN = −A_MAX.
    Puede ser negativa: el encoder solo la proyecta linealmente (sin log, sqrt ni cubetas)."""
    return a / ACEPTACION_A_MAX

_U_20, _U_50, _U_80 = indice_nivel(0.2), indice_nivel(0.5), indice_nivel(0.8)

# Día de la semana (one-hot, lunes = 0) del día en que está el camión: el proceso de cargas
# depende de él (factor por día de la semana f_w), así que el agente lo necesita para estimar el
# valor de los nodos siguientes.
N_DOW_FEATURES = 7


# ─────────────────────────────────────────────────────────────────────────────
# Features de continuación
# ─────────────────────────────────────────────────────────────────────────────

def build_continuation_features_batch(
    current_node:      torch.Tensor,   # (B,) long — i
    start_node:        torch.Tensor,   # (B,) long — casa h
    time_elapsed:      torch.Tensor,   # (B,) horas transcurridas t
    dow0:              torch.Tensor,   # (B,) día de la semana (lunes = 0) del día de salida
    T:                 torch.Tensor,   # (N, N) f64 horas de viaje
    est,                               # EstadisticasLane en el dispositivo (EstadisticasLane.a(device))
    max_duration:      float,
    reward_global_p95: float,
    cargas_hoy:        torch.Tensor,   # (B, N, N) cargas publicadas hoy en cada lane (env.cargas_hoy)
    margen_hoy:        torch.Tensor,   # (B, N, N) margen de cada lane a la mediana de hoy, USD (env.margen_hoy)
    dow_hoy:           torch.Tensor,   # (B,) long día de la semana de la visita actual (env.current_dow)
) -> torch.Tensor:                     # (B, N, N_CONT_FEATURES) float32
    """Features de continuación por nodo j (ver docstring del módulo), sin loops sobre B ni N.

    [2]-[7] son estadísticas (por día de la semana de llegada a j) de las lanes que SALEN de j: la red no ve esas lanes
    en ninguna otra entrada, porque sus features describen solo las lanes que salen del nodo actual i. [8]-[11] son
    las mismas lanes en el tablero de hoy.
    """
    N    = T.shape[0]
    i, h = current_node, start_node
    t    = time_elapsed.double()
    MAX  = max(float(max_duration), 1e-6)
    p95  = max(float(reward_global_p95), 1e-6)
    jj   = torch.arange(N, device=T.device)

    is_h = jj[None, :] == h[:, None]                                         # (B, N)
    is_i = jj[None, :] == i[:, None]                                         # (B, N)
    t_j  = t[:, None] + T[i, :]                                             # (B, N) llegada a j
    T_jh = torch.where(is_h, torch.zeros_like(t_j), T[:, h].T)              # (B, N) tiempo de j a casa

    home_time = T_jh / MAX
    slack     = ((MAX - t_j - T_jh) / MAX).clamp(0.0, 1.0)

    dow_j = (dow0[:, None] + torch.div(t_j, HORAS_DIA_MERCADO, rounding_mode="floor").long()) % 7   # (B, N) día de la semana en j
    jx, hx = jj[None, :], h[:, None]

    # Lane de regreso j → casa.
    ret_margin = (est.G[dow_j, jx, hx] / p95).clamp(-1.0, 1.0)
    ret_loads  = est.L[dow_j, jx, hx].clamp(max=LOADS_EXPECTED_CLIP) / LOADS_EXPECTED_CLIP

    # Lanes salientes j → l con tiempo de llegar a l y volver a casa: l ∉ {i, j, h}.
    t_l  = t_j[:, :, None] + T[None, :, :]                                   # (B, N, N) llegada a l desde j
    T_lh = T[:, h].T[:, None, :]                                             # (B, 1, N) T[l, h]
    lx3  = jj[None, None, :]
    F    = ((lx3 != jj[None, :, None]) & (lx3 != i[:, None, None]) & (lx3 != h[:, None, None])
            & (t_l + T_lh <= max_duration))                                  # (B, N, N)
    dj, jx3 = dow_j[:, :, None], jj[None, :, None]
    n_fact    = F.sum(dim=2)                                                 # (B, N)
    hay       = n_fact > 0
    valor     = torch.where(F, est.P1[dj, jx3, lx3] * est.G[dj, jx3, lx3],
                            torch.full((), float("-inf"), device=T.device)).amax(dim=2)
    out_best  = torch.where(hay, (valor / p95).clamp(-1.0, 1.0), torch.zeros_like(valor))
    cargas    = est.L[dj, jx3, lx3].clamp(max=LOADS_EXPECTED_CLIP) / LOADS_EXPECTED_CLIP
    out_loads = torch.where(hay, torch.where(F, cargas, torch.zeros_like(cargas)).sum(dim=2) / n_fact.clamp_min(1),
                            torch.zeros_like(valor))
    out_fact  = n_fact.float() / max(N, 1)
    a_j = ubicacion_normalizada(est.A[dow_j, jx])

    # Tablero de hoy: las mismas lanes (F_j y la de regreso) con las cargas y el margen publicados hoy.
    c_hoy = cargas_hoy.float().clamp(max=LOADS_EXPECTED_CLIP) / LOADS_EXPECTED_CLIP          # (B, N, N)
    g_hoy = (margen_hoy.double() / p95).clamp(-1.0, 1.0)                                    # (B, N, N)
    out_loads_hoy = torch.where(hay, torch.where(F, c_hoy, torch.zeros_like(c_hoy)).sum(dim=2) / n_fact.clamp_min(1),
                                torch.zeros_like(valor))
    con_carga = F & (cargas_hoy > 0)
    out_best_hoy = torch.where(con_carga, g_hoy, torch.full((), float("-inf"), dtype=g_hoy.dtype,
                                                            device=T.device)).amax(dim=2)
    out_best_hoy = torch.where(con_carga.any(dim=2), out_best_hoy, torch.zeros_like(out_best_hoy))
    col_h = h[:, None, None].expand(-1, N, 1)                                               # lane j → casa
    ret_loads_hoy = c_hoy.gather(2, col_h).squeeze(2)
    ret_margin_hoy = g_hoy.gather(2, col_h).squeeze(2)

    # Régimen de hoy: cargas publicadas hoy frente a la media de entrenamiento del mismo día de la semana.
    L_hoy = est.L[dow_hoy]                                                                  # (B, N, N)
    c_j, L_j = cargas_hoy.float().sum(dim=2), L_hoy.sum(dim=2)                              # (B, N) salientes de j
    log_j = torch.log((c_j + 1.0) / (L_j + 1.0)).clamp(-2.0, 2.0)
    log_red = torch.log((c_j.sum(dim=1) + 1.0) / (L_j.sum(dim=1) + 1.0)).clamp(-2.0, 2.0)  # (B,)
    regimen_red = (log_red / 2.0)[:, None].expand(-1, N)
    regimen_j = log_j / 2.0
    cargas_reg = ((est.L[dj, jx3, lx3] * torch.exp(log_j)[:, :, None]).clamp(max=LOADS_EXPECTED_CLIP)
                  / LOADS_EXPECTED_CLIP)
    out_loads_reg = torch.where(hay, torch.where(F, cargas_reg, torch.zeros_like(cargas_reg)).sum(dim=2)
                                / n_fact.clamp_min(1), torch.zeros_like(valor))

    # j == h es volver a casa: la lane de regreso no existe y el ciclo termina (sin salientes). La holgura [7] se conserva.
    termina = is_h & ~is_i
    def cero(x, msk):
        return torch.where(msk, torch.zeros_like(x), x)
    ret_margin, ret_loads, ret_loads_hoy, ret_margin_hoy = (cero(x, is_h) for x in (ret_margin, ret_loads,
                                                                                    ret_loads_hoy, ret_margin_hoy))
    out_best, out_loads, out_fact, a_j, out_loads_hoy, out_best_hoy, regimen_j, out_loads_reg = (
        cero(x, termina) for x in (out_best, out_loads, out_fact, a_j, out_loads_hoy, out_best_hoy, regimen_j,
                                   out_loads_reg))

    cont = torch.stack([home_time.float(), slack.float(), ret_margin, ret_loads, out_best, out_loads, out_fact, a_j,
                        out_loads_hoy.float(), out_best_hoy.float(), ret_loads_hoy.float(), ret_margin_hoy.float(),
                        regimen_red.float(), regimen_j.float(), out_loads_reg.float()],
                       dim=-1).float()
    if not FEATURES_REGRESO:
        return cont
    regreso = build_return_features_batch(i, h, t, dow0, T, est, max_duration, cargas_hoy)
    return torch.cat([cont, regreso], dim=-1)


def build_return_features_batch(
    current_node: torch.Tensor,   # (B,) long — i
    start_node:   torch.Tensor,   # (B,) long — casa h
    time_elapsed: torch.Tensor,   # (B,) horas transcurridas t
    dow0:         torch.Tensor,   # (B,) día de la semana (lunes = 0) del día de salida
    T:            torch.Tensor,   # (N, N) f64 horas de viaje
    est,                          # EstadisticasLane en el dispositivo
    max_duration: float,
    cargas_hoy:   torch.Tensor,   # (B, N, N) env.cargas_hoy
) -> torch.Tensor:                # (B, N, N_RETURN_FEATURES) float32: caben / COTIZACIONES_MAX_POR_NODO y p_regreso
    """Regreso a casa desde cada destino j (ver docstring del módulo). Solo tensores del dispositivo y sin
    sincronizar (CUDA graphs)."""
    N = T.shape[0]
    i, h = current_node, start_node
    t = time_elapsed.double()
    jj = torch.arange(N, device=T.device)
    t_j = t[:, None] + T[i, :]                                              # (B, N) llegada a j
    holgura = float(max_duration) - t_j - T[:, h].T                          # (B, N) horas libres antes de volver desde j
    caben = torch.floor(holgura / COTIZACION_HORAS + 1e-6).clamp(0.0, float(COTIZACIONES_MAX_POR_NODO))
    dia_j = torch.div(t_j, HORAS_DIA_MERCADO, rounding_mode="floor").long()
    mismo_dia = dia_j == torch.div(t, HORAS_DIA_MERCADO, rounding_mode="floor").long()[:, None]
    dow_j = (dow0[:, None] + dia_j) % 7
    jx, hx = jj[None, :], h[:, None]
    p = torch.sigmoid(est.A[dow_j, jx].double())                             # ganar una cotización a la mediana (logit 0)
    pierde = 1.0 - p
    hoy = cargas_hoy.gather(2, h[:, None, None].expand(-1, N, 1)).squeeze(2).double()      # cargas de hoy en j→casa
    p_hoy = 1.0 - pierde ** torch.minimum(caben, hoy)
    p1 = est.P1[dow_j, jx, hx].double()
    si_hay = est.L[dow_j, jx, hx].double() / p1.clamp_min(1e-12)             # cargas esperadas dado que hay alguna
    p_otro = p1 * (1.0 - pierde ** torch.minimum(caben, si_hay))
    p_regreso = torch.where(mismo_dia, p_hoy, p_otro)
    es_casa = jx == hx
    out = torch.stack([caben / float(COTIZACIONES_MAX_POR_NODO), p_regreso], dim=-1)
    return torch.where(es_casa[:, :, None], torch.zeros_like(out), out).float()


def build_edge_features_batch(
    current_node:      torch.Tensor,   # (B,) long — i
    start_node:        torch.Tensor,   # (B,) long — casa h
    time_elapsed:      torch.Tensor,   # (B,) horas transcurridas t
    dow0:              torch.Tensor,   # (B,) día de la semana del día de salida
    T:                 torch.Tensor,   # (N, N) f64 horas de viaje
    est,                               # EstadisticasLane en el dispositivo
    max_duration:      float,
    reward_global_p95: float,
    cargas_hoy:        torch.Tensor,   # (B, N, N) env.cargas_hoy
    margen_hoy:        torch.Tensor,   # (B, N, N) env.margen_hoy (USD)
) -> torch.Tensor:                     # (B, N, N, N_EDGE_FEATURES) float32
    """Features de la lane j→l (fila j, columna l) para el sesgo de atención entre los tokens j y l, sin loops.

    Con t_j = llegada a j desde el nodo actual i y dow_j su día de la
    semana (como en las features de continuación):
      [0] T[j, l] / MAX                                  — duración de la lane
      [1] factible                                        — t_j + T[j, l] + T[l, casa] ≤ MAX (desde l se vuelve a tiempo)
      [2] min(cargas_hoy[j, l], CLIP) / CLIP              — cargas publicadas hoy
      [3] clip(margen_hoy[j, l] / p95, −1, 1)             — margen a la mediana de hoy
      [4] clip(P1 · G[dow_j, j, l] / p95, −1, 1)          — valor esperado de cotizarla ese día de la semana
      [5] l == casa                                       — la lane vuelve a casa
    La diagonal (j = l) va en cero salvo [5]: no es una lane.
    """
    N = T.shape[0]
    i, h = current_node, start_node
    t = time_elapsed.double()
    MAX = max(float(max_duration), 1e-6)
    p95 = max(float(reward_global_p95), 1e-6)
    jj = torch.arange(N, device=T.device)
    is_i = jj[None, :] == i[:, None]                                         # (B, N)
    t_j = t[:, None] + T[i, :]                                              # (B, N) llegada a j
    dow_j = (dow0[:, None] + torch.div(t_j, HORAS_DIA_MERCADO, rounding_mode="floor").long()) % 7
    es_casa_l = jj[None, None, :] == h[:, None, None]                        # (B, 1, N) l == casa
    T_lh = torch.where(es_casa_l, torch.zeros((), dtype=T.dtype, device=T.device), T[:, h].T[:, None, :])
    factible = (t_j[:, :, None] + T[None, :, :] + T_lh) <= max_duration       # (B, N, N)
    dj, jx3, lx3 = dow_j[:, :, None], jj[None, :, None], jj[None, None, :]
    esperado = (est.P1[dj, jx3, lx3] * est.G[dj, jx3, lx3] / p95).clamp(-1.0, 1.0)
    B = t.shape[0]
    e = torch.stack([
        (T / MAX).float()[None].expand(B, N, N),
        factible.float(),
        cargas_hoy.float().clamp(max=LOADS_EXPECTED_CLIP) / LOADS_EXPECTED_CLIP,
        (margen_hoy.double() / p95).clamp(-1.0, 1.0).float(),
        esperado.float(),
        es_casa_l.expand(B, N, N).float(),
    ], dim=-1)
    if not SENALES_RED:                       # cargas y margen de hoy solo en las lanes que salen del nodo actual
        canal = torch.arange(N_EDGE_FEATURES, device=T.device)
        de_hoy = (canal == _ARISTAS_HOY[0]) | (canal == _ARISTAS_HOY[1])
        e = torch.where(~is_i[:, :, None, None] & de_hoy, torch.zeros_like(e), e)
    diag = (jj[:, None] == jj[None, :])[None, :, :, None]                    # (1, N, N, 1)
    return torch.where(diag & (torch.arange(N_EDGE_FEATURES, device=T.device) < 5), torch.zeros_like(e), e)


# ─────────────────────────────────────────────────────────────────────────────
# Bloques del Transformer Encoder
# ─────────────────────────────────────────────────────────────────────────────

class NodeFeatureProjection(nn.Module):
    """
    Proyección lineal de las features crudas de nodos a la dimensión de embedding.

    Entrada : (batch, N, d_input)
    Salida  : (batch, N, d_h)
    """

    def __init__(self, d_input: int, d_h: int):
        super().__init__()
        self.proj = nn.Linear(d_input, d_h)
        self.norm = nn.LayerNorm(d_h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.relu(self.proj(x)))


def compatibilidad(Q: torch.Tensor, K: torch.Tensor, sesgo: torch.Tensor = None,
                   acotados: bool = False) -> torch.Tensor:
    """Q·Kᵀ/√d_k (+ sesgo, broadcast a la forma del producto). Se divide Q antes de multiplicar.

    En fp16 el producto pasa a infinito desde 65 504 y la softmax a NaN, así que:
      · acotados=True (Q y K salen de normas_qk): el producto va en la precisión del contexto (fp16 con precisión
        mixta, lo más rápido). |q| ≤ g_q·√d_k y |k| ≤ g_k·√d_k, con g la ganancia de la LayerNorm (empieza en 1), así
        que |q·k|/√d_k ≤ g_q·g_k·√d_k: para desbordar, g_q·g_k tendría que pasar de ~13 000 (d_k = 24).
      · acotados=False: sin cota, en float32 también con precisión mixta."""
    escala = Q.shape[-1] ** -0.5
    if acotados:
        s = torch.matmul(Q * escala, K.transpose(-2, -1))
        return s if sesgo is None else s + sesgo.to(s.dtype)
    with torch.autocast(device_type=Q.device.type, enabled=False):
        s = torch.matmul(Q.float() * escala, K.float().transpose(-2, -1))
        if sesgo is not None:
            s += sesgo                  # en el sitio: sin otra copia (B, H, N, N) en float32
    return s


def normas_qk(d_k: int) -> tuple:
    """(norma de Q, norma de K): LayerNorm sobre las d_k componentes de cada cabeza (config.AM_NORMA_QK), o identidades.
    No consumen el RNG global."""
    if not config.AM_NORMA_QK:
        return nn.Identity(), nn.Identity()
    return nn.LayerNorm(d_k), nn.LayerNorm(d_k)


def proyectar_cabezas(W: nn.Module, norma: nn.Module, x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """x (B, n, d_h) → norma(W x) repartido en cabezas (B, H, n, d_k). La norma va ANTES de trasponer: aplicada después,
    el backward compilado de la LayerNorm (torch.compile) falla con "view size is not compatible"."""
    B, n, d_h = x.shape
    return norma(W(x).view(B, n, n_heads, d_h // n_heads)).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """
    Atención multi-cabeza (scaled dot-product), con Q y K normalizados por cabeza (normas_qk).

    Entrada : (batch, N, d_h)
    Salida  : (batch, N, d_h)
    """

    def __init__(self, d_h: int, n_heads: int):
        super().__init__()
        assert d_h % n_heads == 0, "d_h debe ser divisible por n_heads"
        self.n_heads = n_heads
        self.d_k = d_h // n_heads

        self.W_q = nn.Linear(d_h, d_h, bias=False)
        self.W_k = nn.Linear(d_h, d_h, bias=False)
        self.W_v = nn.Linear(d_h, d_h, bias=False)
        self.W_o = nn.Linear(d_h, d_h, bias=False)
        self.norm_q, self.norm_k = normas_qk(self.d_k)
        self.qk_acotados = config.AM_NORMA_QK

    def forward(self, x: torch.Tensor, sesgo: torch.Tensor = None) -> torch.Tensor:
        """sesgo: (B, H, N, N) que se suma a los scores antes del softmax (atención con aristas), o None."""
        B, N, _ = x.shape

        def split_heads(t):
            return t.view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        Q = proyectar_cabezas(self.W_q, self.norm_q, x, self.n_heads)        # (B, H, N, d_k)
        K = proyectar_cabezas(self.W_k, self.norm_k, x, self.n_heads)
        V = split_heads(self.W_v(x))

        attn = F.softmax(compatibilidad(Q, K, sesgo, acotados=self.qk_acotados), dim=-1)

        out = torch.matmul(attn, V)                         # (B, H, N, d_k)
        out = out.transpose(1, 2).contiguous().view(B, N, -1)  # (B, N, d_h)
        return self.W_o(out)


class TransformerEncoderLayer(nn.Module):
    """
    Una capa del encoder Transformer: MHA + FFN con residual y LayerNorm.

    Entrada : (batch, N, d_h)
    Salida  : (batch, N, d_h)
    """

    def __init__(self, d_h: int, n_heads: int, d_ff: int, pre_norm: bool = True, dropout: float = 0.0):
        super().__init__()
        self.pre_norm = pre_norm
        self.mha   = MultiHeadSelfAttention(d_h, n_heads)
        self.norm1 = nn.LayerNorm(d_h)
        self.ffn   = nn.Sequential(
            nn.Linear(d_h, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_h),
        )
        self.norm2 = nn.LayerNorm(d_h)
        self.dropout = nn.Dropout(dropout)
        self.idx = 0              # lugar de la capa en el encoder (AttentionEncoder lo asigna): solo para los mensajes

    def forward(self, x: torch.Tensor, sesgo: torch.Tensor = None) -> torch.Tensor:
        if self.pre_norm:
            rama = self.dropout(self.mha(self.norm1(x), sesgo))
            if CHECK_TENSORS:                                   # solo para diagnosticar un NaN/Inf: dice en qué rama nace
                check_tensor(f"encoder capa {self.idx}: MHA", rama)
            x = x + rama
            rama = self.dropout(self.ffn(self.norm2(x)))
            if CHECK_TENSORS:
                check_tensor(f"encoder capa {self.idx}: FFN", rama)
            x = x + rama
        else:
            x = self.norm1(x + self.mha(x, sesgo))
            x = self.norm2(x + self.ffn(x))
        return x


class EdgeBias(nn.Module):
    """Sesgo de atención por arista: MLP compartido N_EDGE_FEATURES → d_hidden → n_layers · n_heads sobre las features de
    cada lane j→l (build_edge_features_batch). Devuelve un sesgo (B, H, N, N) por capa, que se suma a los scores de la
    atención entre los tokens j (query) y l (key). No depende de N: sirve igual a cualquier tamaño (transfer).

    Se inicializa con un RNG propio (no consume el RNG global: el resto del agente y el crítico se inicializan igual
    que sin él) y con la última capa en cero: al empezar el sesgo es nulo."""

    _INIT_SEED = 20261128

    def __init__(self, n_layers: int, n_heads: int, d_hidden: int = 32):
        super().__init__()
        self.n_layers, self.n_heads = n_layers, n_heads
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._INIT_SEED + config.SEED - 42)
            self.net = nn.Sequential(nn.Linear(N_EDGE_FEATURES, d_hidden), nn.ReLU(),
                                     nn.Linear(d_hidden, n_layers * n_heads))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, aristas: torch.Tensor) -> torch.Tensor:   # (B, N, N, E) → (L, B, H, N, N)
        B, N = aristas.shape[:2]
        x = self.net(aristas.to(self.net[0].weight.dtype))
        return x.view(B, N, N, self.n_layers, self.n_heads).permute(3, 0, 4, 1, 2)


class AttentionEncoder(nn.Module):
    """
    Encoder Transformer: mapea N vectores de features a N embeddings ricos.

    Parámetros
    ----------
    d_input  : int — features por nodo (N_NODE_FEATURES: 30, o 47 con USE_CONTINUATION_FEATURES y FEATURES_REGRESO).
    d_h      : int — dimensión del embedding (ej. 128).
    n_heads  : int — cabezas de atención (ej. 8, debe dividir d_h).
    n_layers : int — capas del encoder (ej. 3).
    d_ff     : int — dimensión interna del FFN (ej. 512 = 4 × d_h).

    Forward
    -------
    node_features : Tensor (batch, N, d_input)

    Retorna
    -------
    embeddings      : Tensor (batch, N, d_h)  — embedding por nodo.
    graph_embedding : Tensor (batch, d_h)     — promedio de todos los embeddings.
    """

    def __init__(
        self,
        d_input:  int = N_NODE_FEATURES,
        d_h:      int = 128,
        n_heads:  int = 8,
        n_layers: int = 3,
        d_ff:     int = 512,
        pre_norm: bool = True,
        dropout:  float = 0.0,
        aristas:  bool = USE_EDGE_ATTENTION,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.input_proj = NodeFeatureProjection(d_input, d_h)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_h, n_heads, d_ff, pre_norm=pre_norm, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_h)
        for k, capa in enumerate(self.layers):
            capa.idx = k
        # Después de las demás capas: su inicialización (RNG global) queda igual que sin aristas.
        self.edge_bias = EdgeBias(n_layers, n_heads) if aristas else None

    def forward(self, node_features: torch.Tensor, aristas: torch.Tensor = None):
        """aristas: (batch, N, N, N_EDGE_FEATURES) de build_edge_features_batch, o None (sin sesgo de aristas).

        Con config.ENCODER_FP32 todo el encoder (proyección, atención, FFN y sesgo de aristas) calcula en float32 aunque
        haya precisión mixta: en fp16 una activación mayor que 65 504 se vuelve infinito y la LayerNorm la deja en NaN."""
        if not config.ENCODER_FP32:
            return self._calcular(node_features, aristas)
        with torch.autocast(device_type=node_features.device.type, enabled=False):
            return self._calcular(node_features.float(), None if aristas is None else aristas.float())

    def _calcular(self, node_features: torch.Tensor, aristas: torch.Tensor = None):
        if CHECK_TENSORS:                    # solo para diagnosticar un NaN/Inf: la primera etapa mala da el nombre
            check_tensor("encoder: features de nodo", node_features)
            if aristas is not None:
                for c, nombre in enumerate(_CANALES_ARISTA):
                    check_tensor(f"encoder: aristas canal {c} ({nombre})", aristas[..., c])
        x = self.input_proj(node_features)   # (batch, N, d_h)
        if CHECK_TENSORS:
            check_tensor("encoder: proyección de entrada", x)
        sesgos = (self.edge_bias(aristas) if self.edge_bias is not None and aristas is not None
                  else [None] * len(self.layers))
        if CHECK_TENSORS and self.edge_bias is not None and aristas is not None:
            check_tensor("encoder: sesgo de aristas", sesgos)
        for layer, sesgo in zip(self.layers, sesgos):
            x = layer(x, sesgo)              # (batch, N, d_h)
            if CHECK_TENSORS:
                check_tensor(f"encoder capa {layer.idx}", x)
        if self.pre_norm:
            x = self.norm_out(x)
        graph_emb = x.mean(dim=1)            # (batch, d_h)
        return x, graph_emb


# ─────────────────────────────────────────────────────────────────────────────
# Vector de contexto h_t
# ─────────────────────────────────────────────────────────────────────────────

class ContextNetwork(nn.Module):
    """
    Construye el vector de contexto h_t que usan el decoder (destino y precio) y el crítico (cada uno con su instancia).

    Combina:
      · graph_embedding   (d_h)       — estado global del grafo
      · current_node_emb  (d_h)       — posición actual del camión
      · temporal_features (3)         — tiempo_norm, pasos_restantes_norm,
                                        progreso_norm
      · market_features   (n_market)  — LTR del hub actual (build_market_features_batch)
      · dow_features      (n_dow)     — día de la semana actual (one-hot)

      · cot_features      (n_cot)     — cotización conjunta: competencia del nodo actual y rechazos en esta
                                        visita (build_cotizacion_context_batch). Último bloque.

    Entrada total: 2·d_h + 3 + n_market + n_dow + n_cot  →  MLP  →  d_h

    Parámetros
    ----------
    d_h      : int — dimensión del embedding (debe coincidir con AttentionEncoder).
    n_market : int — número de features de mercado adicionales (default 1).
    n_dow    : int — one-hot del día de la semana (default N_DOW_FEATURES = 7).
    n_cot    : int — features de contexto de la cotización (default N_COT_CONTEXT = 2).
    """

    def __init__(self, d_h: int, n_market: int = 1, n_dow: int = N_DOW_FEATURES, n_cot: int = N_COT_CONTEXT):
        super().__init__()
        self.n_dow = n_dow
        self.n_cot = n_cot
        n_temporal = 3          # time_norm, remaining_steps_norm, progress_norm
        d_in = 2 * d_h + n_temporal + n_market + n_dow + n_cot
        self.proj = nn.Sequential(
            nn.Linear(d_in, d_h),
            nn.ReLU(),
            nn.Linear(d_h, d_h),
            nn.LayerNorm(d_h),
        )

    def forward(
        self,
        graph_emb:        torch.Tensor,   # (batch, d_h)
        current_node_emb: torch.Tensor,   # (batch, d_h)
        temporal_feats:   torch.Tensor,   # (batch, 3)
        market_feats:     torch.Tensor = None,  # (batch, n_market) | None
        dow_feats:        torch.Tensor = None,  # (batch, n_dow) | None (None ⇒ ceros)
        cot_feats:        torch.Tensor = None,  # (batch, n_cot) | None (None ⇒ ceros)
    ) -> torch.Tensor:
        """
        Retorna el vector de contexto h_t de forma (batch, d_h).
        """
        parts = [graph_emb, current_node_emb, temporal_feats]
        if market_feats is not None:
            parts.append(market_feats)
        if self.n_dow:
            parts.append(dow_feats if dow_feats is not None
                         else torch.zeros(graph_emb.shape[0], self.n_dow, device=graph_emb.device))
        if self.n_cot:
            parts.append(cot_feats if cot_feats is not None
                         else torch.zeros(graph_emb.shape[0], self.n_cot, device=graph_emb.device))
        h = torch.cat(parts, dim=-1)
        return self.proj(h)



# ─────────────────────────────────────────────────────────────────────────────
# Features del agente desde el estado del entorno (tensores en el dispositivo del entorno)
# ─────────────────────────────────────────────────────────────────────────────

def build_node_features_batch(
    current_node:      torch.Tensor,   # (B,) long
    start_node:        torch.Tensor,   # (B,) long
    T:                 torch.Tensor,   # (N, N) f64 horas
    dist:              torch.Tensor,   # (N, N) f64 millas
    max_duration:      float,
    reward_global_p95: float,
    avail_expected:    torch.Tensor,   # (N, N) f32 — E[loads] histórico (train), feature [4]; None ⇒ 0
    reward_rows:       torch.Tensor,   # (B, N) — env.reward_rows: margen de las lanes salientes a la mediana del mercado
    est,                               # EstadisticasLane en el dispositivo — features de continuación [6-13]
    time_elapsed:      torch.Tensor,   # (B,) horas transcurridas
    dow0:              torch.Tensor,   # (B,) día de la semana (lunes = 0) de salida
    market_index:      torch.Tensor,   # (B, N) índice de mercado de todos los nodos en el día actual (env.market_index)
    index_std:         float,          # desviación del índice histórico (env.index_std)
    cotizacion_feats:  torch.Tensor = None,   # (B, N, N_COT_FEATURES); None ⇒ esas columnas en cero (tests)
    cargas_hoy:        torch.Tensor = None,   # (B, N, N) env.cargas_hoy (tablero de hoy; requerido con continuación)
    margen_hoy:        torch.Tensor = None,   # (B, N, N) env.margen_hoy
    dow_hoy:           torch.Tensor = None,   # (B,) env.current_dow (régimen de hoy; requerido con continuación)
) -> torch.Tensor:                     # (B, N, N_NODE_FEATURES) float32
    """Matriz (N, N_NODE_FEATURES) de cada uno de los B episodios (ver el docstring del módulo), sin loops."""
    B, N = reward_rows.shape
    dev = reward_rows.device
    if USE_CONTINUATION_FEATURES and (est is None or cargas_hoy is None or margen_hoy is None or dow_hoy is None):
        raise ValueError("USE_CONTINUATION_FEATURES requiere est (MarketProcess.estadisticas_dow(...).a(device)), el "
                         "tablero de hoy (env.cargas_hoy, env.margen_hoy) y su día de la semana (env.current_dow)")
    filas = torch.arange(B, device=dev)

    # f0 (margen a la mediana) y f5 (el mismo en escala absoluta), recortados para evitar desbordes.
    raw = reward_rows.float().clamp(-1e4, 1e4)

    def _minmax(x):   # normalización por fila: preserva el ranking local entre las alternativas desde i
        lo, hi = x.amin(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)
        rng = hi - lo
        return torch.where(rng > 0, (x - lo) / torch.where(rng > 0, rng, torch.ones_like(rng)), torch.zeros_like(x))

    f0 = _minmax(raw)
    f2 = _minmax(dist[current_node].float())
    # Fila propia (j = i): no es una jugada (siempre enmascarada); f2 = 0 (la diagonal de distancias trae una
    # distancia intra-hub).
    f2[filas, current_node] = f2.new_zeros(())          # tensor del dispositivo (no un escalar de la CPU: CUDA graphs)
    f1 = T[current_node].clone()
    f1 = (f1 / max(max_duration, 1e-6)).clamp(0.0, 1.0).float()
    f3 = (torch.arange(N, device=dev)[None, :] == start_node[:, None]).float()
    f4 = (avail_expected[current_node].float().clamp(max=LOADS_EXPECTED_CLIP) / LOADS_EXPECTED_CLIP
          if avail_expected is not None else torch.zeros_like(raw))
    f5 = (raw / max(reward_global_p95, 1e-6)).clamp(0.0, 1.0)

    partes = [torch.stack([f0, f1, f2, f3, f4, f5], dim=-1)]
    if USE_CONTINUATION_FEATURES:
        partes.append(build_continuation_features_batch(current_node, start_node, time_elapsed, dow0, T, est,
                                                        max_duration, reward_global_p95, cargas_hoy, margen_hoy,
                                                        dow_hoy))
    partes.append((market_index.double() / max(float(index_std), 1e-12)).float()[..., None])
    partes.append(cotizacion_feats if cotizacion_feats is not None
                  else torch.zeros(B, N, N_COT_FEATURES, dtype=torch.float32, device=dev))
    feats = torch.cat(partes, dim=-1)
    if not SENALES_RED:
        feats = _ocultar_hoy_fuera_del_nodo(feats, current_node)
    if CHECK_TENSORS and not torch.isfinite(feats).all():
        raise RuntimeError("features de nodo con NaN/Inf")
    return feats


def _ocultar_hoy_fuera_del_nodo(feats: torch.Tensor, current_node: torch.Tensor) -> torch.Tensor:
    """(B, N, N_NODE_FEATURES) sin lo de HOY fuera del nodo actual (SENALES_RED = False; _COLS_HOY_*). Solo tensores del
    dispositivo y sin sincronizar (CUDA graphs)."""
    N, n_cols = feats.shape[1], feats.shape[2]
    col = torch.arange(n_cols, device=feats.device)
    def _en(cols):
        m = col < 0
        for c in cols:
            m = m | (col == c)
        return m
    otros = torch.arange(N, device=feats.device)[None, :] != current_node[:, None]      # (B, N)
    ocultar = (otros[:, :, None] & _en(_COLS_HOY_OTROS)) | _en(_COLS_HOY_RED)
    return torch.where(ocultar, torch.zeros_like(feats), feats)


def build_cotizacion_node_features_batch(
    current_node: torch.Tensor,   # (B,) long
    precios:      torch.Tensor,   # (B, N, K) USD/milla de cada nivel (env.precios_row)
    opciones:     torch.Tensor,   # (B, N, K+1) bool (env.opciones_validas)
    dist_rows:    torch.Tensor,   # (B, N) distancia i→j
    cost_rows:    torch.Tensor,   # (B, N) costo i→j
    a:            torch.Tensor,   # (B,) ubicación de la aceptación del nodo actual (env.ubicacion)
    b:            torch.Tensor,   # () pendiente de la aceptación, tensor 0-d del dispositivo (env.pendiente)
    intentos:    torch.Tensor,   # (B, N) cargas cotizables que quedan por lane (env.intentos)
    reward_global_p95: float,
    u_niveles:    torch.Tensor = None,   # (K,) f64 U_NIVELES_ARR en el dispositivo (env.u_niveles); None ⇒ se copia
) -> torch.Tensor:                # (B, N, N_COT_FEATURES) float32
    """Features de cotización por lane i→j (ver docstring del módulo): dispersión del precio, break-even
    relativo a la mediana, si se puede cotizar y, por nivel, el valor esperado de cotizarlo y P(ganar). El
    self-loop (j = i) queda en cero."""
    B, N = precios.shape[:2]
    dev = precios.device
    precios = precios.double()
    p_med = precios[..., _U_50]
    ok = p_med > 1e-9
    seguro = torch.where(ok, p_med, torch.ones_like(p_med))
    d, c = dist_rows.double(), cost_rows.double()
    dispersion = torch.where(ok, (precios[..., _U_80] - precios[..., _U_20]) / seguro, torch.zeros_like(p_med))
    break_even = torch.where(ok, c / (d.clamp_min(1e-9) * seguro), torch.full_like(p_med, 2.0))
    cotizable = opciones[..., :N_NIVELES].any(dim=-1)                                     # (B, N)
    # Sin copia desde la CPU si viene del entorno (no se puede copiar dentro de una captura de CUDA graphs).
    u_niv = u_niveles if u_niveles is not None else torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64, device=dev)
    P = prob_ganar_t(u_niv[None, :], a.double()[:, None], b.double())[:, None, :]         # (B, 1, K)
    p95 = max(float(reward_global_p95), 1e-6)
    margen = precios * d[..., None] - c[..., None]                                        # (B, N, K)
    v = P * margen / p95
    A = COTIZACIONES_MAX_POR_NODO
    n = intentos.long().clamp(0, A)                                                       # (B, N)

    def _con_intentos(base):   # valor de la lane con sus intentos (pricing.valor_reintentos), / p95
        V = valor_reintentos_t(P, margen, base, A)                                        # (A+1, B, N)
        return torch.gather(V, 0, n[None]).squeeze(0)[..., None] / p95                    # (B, N, 1)

    abierto, cierre = _con_intentos(torch.zeros_like(c)), _con_intentos(-c)
    por_nivel = torch.cat([v.clamp(-1.0, 1.0), P.expand_as(v), abierto.clamp(-1.0, 1.0), cierre.clamp(-1.0, 1.0)],
                          dim=-1)
    out = torch.cat([
        torch.stack([dispersion.clamp(0.0, 1.0), break_even.clamp(0.0, 2.0) / 2.0,
                     torch.where(cotizable, n.double() / A, torch.zeros_like(p_med))], dim=-1),
        torch.where(cotizable[..., None], por_nivel, torch.zeros_like(por_nivel)),
    ], dim=-1).float()
    out[torch.arange(B, device=dev), current_node] = out.new_zeros(())   # ídem: sin copia desde la CPU
    return out


def build_cotizacion_context_batch(a: torch.Tensor, n_rechazos: torch.Tensor) -> torch.Tensor:   # (B,), (B,) → (B, 2)
    """ubicacion_normalizada(a) (aceptación en el nodo actual, en [−1, 1]) y rechazos / COTIZACIONES_MAX_POR_NODO."""
    ubic = ubicacion_normalizada(a.double())
    return torch.stack([ubic, n_rechazos.double() / max(COTIZACIONES_MAX_POR_NODO, 1)], dim=-1).float()


def build_dow_features_batch(dow: torch.Tensor) -> torch.Tensor:   # (B,) long → (B, 7) float32
    """One-hot del día de la semana (lunes = 0) de cada episodio."""
    # Comparación en vez de F.one_hot: one_hot valida el rango leyendo a la CPU (rompe la captura de CUDA graphs).
    return ((dow.long() % N_DOW_FEATURES)[:, None]
            == torch.arange(N_DOW_FEATURES, device=dow.device)[None, :]).float()


def build_temporal_features_batch(
    time_elapsed: torch.Tensor,   # (B,) float32
    step_count:   torch.Tensor,   # (B,) long
    max_duration: float,
    num_nodes:    int,
) -> torch.Tensor:                # (B, 3) float32
    """Features temporales (elapsed/remaining/progreso) para ContextNetwork, batcheadas."""
    denom = max(max_duration, 1e-6)
    t = time_elapsed.float()
    return torch.stack([t.clamp(max=max_duration) / denom, (max_duration - t).clamp_min(0.0) / denom,
                        step_count.float() / max(num_nodes, 1)], dim=-1)


def build_market_features_batch(ltr: torch.Tensor) -> torch.Tensor:   # (B,) → (B, 1) float32
    """LTR del hub actual en el día actual (env.ltr_actual), normalizado a [0, 1], para ContextNetwork."""
    return (ltr.float().clamp(0.0, LTR_CLIP) / LTR_CLIP)[:, None]
