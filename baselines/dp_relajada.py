"""
baselines/dp_relajada.py
==========================
Tabla V de B3: programación dinámica sobre el estado (nodo, hora) con la decisión de precio. El camión puede revisitar
nodos intermedios, así que el estado no lleva el conjunto de visitados.

En cada llegada a i se sortea un tablero b: un día de entrenamiento al azar con el día de la semana de la llegada y
sus cargas sorteadas (`MarketProcess.sortear_cargas`); los precios por nivel p_jk son uno de
UBDP_VARIANTES_PRECIO remuestreos de ese día (`MarketProcess.sortear_cuantiles`, con n = media del generador) y a_i sale del LTR* del tablero (`MarketProcess.sortear_ltr` con sus cargas). Con P_k = σ(a_i − b·logit(u_k)), con la a0, b y γ de la CREENCIA del mercado (sin fijarla, las del mundo; la
tabla no depende del mundo con la creencia fija):

    G_jk(s)  = r_jk + V(j, s + f_ij)                r_jk = lane_reward(p_jk, carga, d_ij, c_ij); V(casa) = 0
    E(s)     = mejor jugada sin carga (routing_env.py): volver a casa vacío (−c), reposicionarse vacío a
               j a ≤ REPOSICION_MAX_MILLAS (R0_ij + V(j, s + f_ij)); no hay acción de esperar
    B_r      = max( E(s+rτ), max_j max_k [ P_k G_jk(s+rτ) + (1 − P_k) B_{r+1} ] )     después de r rechazos
    B_R      = E(s+Rτ)                                           R = COTIZACIONES_MAX_POR_NODO (5 h / τ)
    V(i, s)  = media_b B_0

τ = COTIZACION_HORAS en franjas (redondeo hacia abajo). Un rechazo reusa el MISMO tablero: un
tablero nuevo solo se ve al llegar a otro nodo. Cada carga de una lane es una
cotización distinta. Lejos de casa se cotiza solo si, al perder, aún se puede volver (la máscara del entorno).
Después de r rechazos se pueden cotizar las lanes con más de r cargas: es factible sea cual
sea la lane que se perdió (exacto si se insiste en una sola lane, conservador si se alternan lanes con pocas cargas).

La salida de casa es aparte (`_raiz`, solo en s = 0): el camión todavía no salió (puede reposicionarse, pero no
"volver"). Si en s = 0 no hay ninguna jugada, no sale: valor 0. Si se queda sin jugadas después de perder, el ciclo
falla: PENALIZACION_USD, como en el entorno.

Es una inducción hacia atrás: s + τ y s + f son franjas posteriores, ya calculadas. La tabla es el valor
aproximado (franjas de 15 min, S sorteos) de la mejor política que IGNORA EL ESTADO DEL MERCADO: conoce la
distribución de tableros por día de la semana pero no el día real, el índice ni el competidor. No es una
cota para una política que observa el índice; UB-IM (información del mercado) sí lo es.

Estado de la tabla: V[d0, h, j, s]
  · d0 : día de la semana del día de salida (lunes = 0). El día de la semana al llegar
         a la franja s es (d0 + s·dt // 14) % 7.
  · h  : nodo de casa.   · j : nodo actual.   · s : franja de tiempo, t = s · dt.

Representación de los tableros: por cada (día de la semana, nodo, sorteo) se guardan solo el día de
entrenamiento sorteado y las cargas; los rewards por nivel y P_k salen de una tabla por día real
(7, días, N, N, K), así que la memoria no crece con K × S. El máximo sobre k se hace en un bucle con un
máximo acumulado, en bloques de casas: en la GPU, los que quepan en la memoria libre (`_h_chunk`), y si un bloque no
cabe se parte por la mitad. La tabla es la misma con cualquier bloque (salvo redondeo de float32).

GPU: el núcleo del cálculo es `_max_jugadas` (máximo sobre niveles de precio y destinos de cada tablero sorteado). Sin
compilar arma tensores (bloque, I, S, J) por cada nivel —8 M de valores a 20 nodos con S = 1000— que se escriben y se
leen de la memoria de la GPU solo para quedarse con su máximo: el cálculo queda limitado por el ancho de banda. En la GPU
`_Nucleo` lo compila (torch.compile, inductor) en un solo kernel de reducción que nunca escribe esos tensores: lee el
tablero (cargas int8, día sorteado y P), la tabla de rewards por día —chica, queda en la caché— y escribe solo (bloque, I, S). La
primera vez de cada forma lo compara con la versión sin compilar; si no coincide (o la compilación falla) sigue sin
compilar. Es la misma DP: misma firma y misma tabla salvo el redondeo de float32.

La tabla se calcula a cualquier tamaño y sin tope de tiempo (UBDP_TIEMPO_MAX_HORAS = None). Solo si el cálculo se
queda sin memoria (o pasa de un tope pedido con --max-horas) esa corrida sigue sin B3; no se guarda nada, así que la
siguiente lo vuelve a intentar. Se puede calcular aparte, antes de entrenar: `python -m baselines.dp_relajada --num-nodes N`.
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # sin efecto si torch ya se cargó

import hashlib
import time

import numpy as np
import torch

from config import (
    DEVICE, MAX_DURATION, TIME_VIOLATION_PENALTY, REWARD_SCALE_FACTOR,
    UBDP_DT_HORAS, UBDP_S, UBDP_SEED, UBDP_TABLA_PATH, UBDP_VARIANTES_PRECIO, UBDP_TIEMPO_MAX_HORAS,
    COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO, U_NIVELES, REPOSICION_MAX_MILLAS,
)
from pricing import N_NIVELES, U_NIVELES_ARR, precios_niveles, prob_ganar
from problem_data import lane_reward
from routing_env import vacio_permitido

_CWD = os.path.dirname(os.path.abspath(__file__))
_NEG = -1e9          # "menos infinito" finito: evita NaN en sumas
PENALIZACION_USD = TIME_VIOLATION_PENALTY * REWARD_SCALE_FACTOR   # quedarse sin jugadas en casa: el ciclo falla
_DIA_HORAS = 14.0    # un día de mercado = 14 h (igual que el entorno)


def tabla_path(num_nodes: int, market=None) -> str:
    """Ruta absoluta del .npz con la tabla V de `num_nodes` nodos. Con las tablas del generador (`market.fuente_tablas`) es otro
    archivo, para que la tabla de los días reales y la del generador no se pisen; con "datos" es la de siempre."""
    ruta = os.path.join(_CWD, UBDP_TABLA_PATH.format(n=num_nodes))
    sufijo = "" if market is None else market.etiqueta_tablas()
    return ruta[:-len(".npz")] + sufijo + ".npz" if sufijo else ruta


class UBDPNoTratable(Exception):
    """El cálculo de la tabla superó el tiempo máximo o la memoria disponible."""

    def __init__(self, motivo: str, horas: float, fraccion: float, franja: int):
        self.motivo, self.horas, self.fraccion, self.franja = motivo, horas, fraccion, franja
        estimado = horas / fraccion if fraccion > 0 else float("inf")
        self.horas_estimadas = estimado
        super().__init__(f"Tabla de B3 no tratable ({motivo}): {horas:.2f} h, {100 * fraccion:.1f} % del cálculo "
                         f"(franja {franja}); estimado total {estimado:.1f} h")


# ═════════════════════════════════════════════════════════════════════════════
# Tabla V (la política B3 que se deriva de ella vive en baselines/politicas.py)
# ═════════════════════════════════════════════════════════════════════════════

class RejillaDelPlan:
    """Lo único que B3 con memoria toma de una "tabla": la rejilla de franjas del plan (`dt`, `Ns`). Con las tablas del generador B3 no
    lee la tabla V global (planifica cada episodio, baselines/b3_memoria.py), así que no se calcula; esto la sustituye y ocupa su
    lugar donde el arnés pregunta si la DP es tratable (`None` sigue significando "no tratable")."""

    def __init__(self, dt=UBDP_DT_HORAS):
        self.dt, self.Ns, self.tiempo_calculo = dt, int(MAX_DURATION / dt + 1e-9) + 1, 0.0


class TablaDP:
    """Tabla V de la DP y acceso en línea para B3.

    No es una cota: es el valor de la política que ignora el mercado (ver el docstring del módulo).

    Atributos
    ---------
    V      : (7, H, N, Ns) float32 — la tabla.
    V0     : (7, H) float32 — valor de la primera decisión desde casa.
    V0_se  : (7, H) float32 — error estándar de muestreo de V0.
    tiempo_calculo : segundos que tardó calcular (0.0 si se cargó de disco).
    """

    def __init__(self, time_matrix, V, V0, V0_se, dt=UBDP_DT_HORAS, S=UBDP_S, tiempo_calculo=0.0):
        self.dt, self.S = dt, S
        self.Ns = V.shape[-1]
        self.V, self.V0, self.V0_se = V, V0, V0_se
        self.tiempo_calculo = tiempo_calculo
        self.T = np.asarray(time_matrix, dtype=float)

    # ── Valor en la raíz ─────────────────────────────────────────────────────

    def ub_dp(self, nodo_inicio: int, dia_semana: int) -> float:
        """Valor aproximado en la raíz de la mejor política que ignora el estado del mercado (no es cota)."""
        return float(self.V0[dia_semana, nodo_inicio])



# ═════════════════════════════════════════════════════════════════════════════
# Tableros de la DP
# ═════════════════════════════════════════════════════════════════════════════

def franjas_rechazo(dt: float) -> int:
    """τ: franjas que consume un rechazo (COTIZACION_HORAS redondeado hacia abajo, como los viajes)."""
    return int(np.floor(COTIZACION_HORAS / dt + 1e-9))


def _sortear_tableros(market, distance_arr, diesel_arr, S, seed) -> dict:
    """Tableros sin memoria de S sorteos por (día de la semana, nodo), con su P de ganar, y las tablas por día real.

    Por cada sorteo: un día de entrenamiento al azar con ese día de la semana y las cargas sorteadas de ese día.
    Devuelve
      A   (7, N, S, N) int8    — cargas cotizables de la lane: min(cargas, COTIZACIONES_MAX_POR_NODO)
      D   (7, N, S) int64      — fila de Rk: día local (en dias[dow]) · V + variante de precios, V = UBDP_VARIANTES_PRECIO
      Rk  (7, Dmax·V, N, N, K) — lane_reward cobrando el nivel k con carga, por día real y variante (float32)
      P   (7, N, S, K)         — P_k = σ(a − b·logit(u_k)) del nodo de origen con el LTR* de cada tablero (float32)
      R0  (N, N)               — lane_reward sin carga (VACÍO)
      dias: lista de 7 arrays con los días de entrenamiento de cada día de la semana
    """
    N = market.num_nodes
    rng = np.random.Generator(np.random.PCG64(seed))
    dias = [market.dias_train_por_dow(d) for d in range(7)]
    Dmax = max(len(d) for d in dias)
    A = np.empty((7, N, S, N), dtype=np.int8)
    D = np.empty((7, N, S), dtype=np.int64)
    V = market.variantes_precio                       # UBDP_VARIANTES_PRECIO con días reales; 1 con los de referencia del generador
    Rk = np.zeros((7, Dmax * V, N, N, N_NIVELES), dtype=np.float32)
    P = np.zeros((7, N, S, N_NIVELES), dtype=np.float32)
    nodos = np.repeat(np.arange(N), S)
    for dow in range(7):
        idx = rng.integers(0, len(dias[dow]), size=N * S)
        loads = market.sortear_cargas(nodos, dias[dow][idx], rng)
        a = market.ubicacion(market.sortear_ltr(nodos, dias[dow][idx], loads, rng))      # (N·S,)
        P[dow] = prob_ganar(U_NIVELES_ARR[None, :], a[:, None], market.b_creida).reshape(N, S, N_NIVELES)
        A[dow] = np.minimum(loads, COTIZACIONES_MAX_POR_NODO).reshape(N, S, N)
        D[dow] = idx.reshape(N, S) * V + rng.integers(0, V, size=(N, S))
        for n_d, d in enumerate(dias[dow]):
            n = np.broadcast_to(np.rint(market.media_cargas(int(d))), (V, N, N))
            precios = precios_niveles(market.sortear_cuantiles(int(d), n, rng))             # (V, N, N, K)
            Rk[dow, n_d * V:(n_d + 1) * V] = lane_reward(precios, 1, distance_arr[..., None], diesel_arr[..., None])
    R0 = lane_reward(np.zeros_like(distance_arr), 0, distance_arr, diesel_arr).astype(np.float32)
    return dict(A=A, D=D, Rk=Rk, P=P, R0=R0, dias=dias)


def _firma(market, time_matrix, distance_arr, diesel_arr, S, dt, seed) -> str:
    """Huella de todo lo que determina la tabla (decide si un .npz guardado sirve)."""
    h = hashlib.sha256()
    h.update(market.firma_creencia().encode())        # cargas, cuantiles, LTR, a0/b/γ de la creencia, A_MIN, A_MAX, LTR_REF, U_NIVELES
    for a in (time_matrix, distance_arr, diesel_arr):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((S, dt, seed, MAX_DURATION, market.num_nodes, "cotizacion-varias-cargas-vuelta",
                   tuple(U_NIVELES), COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO,
                   "reposicionar-sin-espera", REPOSICION_MAX_MILLAS, UBDP_VARIANTES_PRECIO)).encode())
    return h.hexdigest()


# ═════════════════════════════════════════════════════════════════════════════
# Cálculo de la tabla
# ═════════════════════════════════════════════════════════════════════════════

FRAC_MEMORIA_LIBRE = 0.9      # de la memoria libre de la GPU que ocupan los bloques (B3 y UB-IM); el resto, para los
                              # tensores chicos que no entran en la estimación
_BARRIDO_BYTES_CPU = 1.5e9    # en CPU (pruebas): presupuesto fijo del barrido
_TENSORES_POR_BLOQUE = 5      # tensores (h_chunk, N, S, N) vivos a la vez en el barrido de los intentos


def memoria_libre(device) -> int:
    """Bytes que este proceso puede ocupar todavía en la GPU: lo libre según el driver más lo que PyTorch tiene
    reservado sin usar. None fuera de la GPU."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    libre, _ = torch.cuda.mem_get_info(dev)
    return int(libre + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))


def _h_chunk(N, S, libre: int = None):
    """Casas por bloque del barrido: las que quepan, con sus ~5 tensores (h_chunk, N, S, N) float32, en
    FRAC_MEMORIA_LIBRE de `libre` (bytes; None ⇒ _BARRIDO_BYTES_CPU), entre 1 y N."""
    presupuesto = _BARRIDO_BYTES_CPU if libre is None else FRAC_MEMORIA_LIBRE * libre
    bytes_por_h = _TENSORES_POR_BLOQUE * N * S * N * 4
    return max(1, min(N, int(presupuesto // bytes_por_h)))


class _Reloj:
    """Avance del cálculo y corte por tiempo (UBDP_TIEMPO_MAX_HORAS)."""

    def __init__(self, total: int, max_horas: float, verbose: bool = False):
        self.t0, self.total, self.hechas, self.max_horas = time.time(), total, 0, max_horas
        self.verbose, self._ultimo_decil = verbose, 0

    def horas(self) -> float:
        return (time.time() - self.t0) / 3600.0

    def avanzar(self, franja: int):
        self.hechas += 1
        decil = int(10 * self.hechas / self.total)
        if self.verbose and decil > self._ultimo_decil:        # avance cada 10 % (corridas largas: ver la tendencia)
            self._ultimo_decil = decil
            h = self.horas()
            print(f"  DP: {100 * self.hechas / self.total:5.1f} % en {h:.2f} h "
                  f"(total estimado {h * self.total / self.hechas:.2f} h)", flush=True)
        if self.max_horas is not None and self.horas() > self.max_horas:
            raise UBDPNoTratable("tiempo", self.horas(), self.hechas / self.total, franja)


def _mejor_por_niveles(Rk_d, P_d, D_dw, filas, C, respaldo, valido, K):
    """max_k [P_k (r_k + C) + (1 − P_k) respaldo] en (bloque, I, S, J), −∞ (_NEG) donde no es válido.

    Rk_d (Dmax, I, J, K) y P_d (I, S, K) del día de la semana; D_dw (I, S) día sorteado; filas (I, 1) el
    nodo de origen de cada fila; C (bloque, I, 1, J) continuación; respaldo broadcastable a (bloque, I, S, J).
    """
    acc = None
    for k in range(K):
        r = Rk_d[D_dw, filas, :, k]                                # (I, S, J)
        p = P_d[..., k][..., None]                                 # (I, S, 1)
        v = p * (r[None] + C) + (1.0 - p) * respaldo
        acc = v if acc is None else torch.maximum(acc, v)
    return acc.masked_fill(~valido, _NEG)


def _max_jugadas(Rk_d, P_d, D_dw, filas, C, B, A_dw, r, permitido):
    """max_j max_k [P_k (r_k + C) + (1 − P_k) B] (bloque, I, S, 1) sobre las jugadas válidas: lanes con más de r cargas
    en el tablero (A_dw (I, S, J) > r, r tensor 0-d) y `permitido` (bloque, I, 1, J); _NEG si no hay ninguna."""
    valido = (A_dw > r)[None] & permitido
    return _mejor_por_niveles(Rk_d, P_d, D_dw, filas, C, B, valido, Rk_d.shape[-1]).amax(dim=-1, keepdim=True)


class _Nucleo:
    """`_max_jugadas` compilado en la GPU (ver el docstring del módulo), o sin compilar en la CPU o si falla.

    Cada forma de entrada nueva (bloques de casas, el último bloque, la raíz) se compila una vez y se verifica contra la
    versión sin compilar en su primera llamada (una sincronización por forma). backend: el de torch.compile (los tests
    en CPU usan "aot_eager"); None ⇒ inductor en la GPU y sin compilar en la CPU."""

    def __init__(self, dev, backend: str = None):
        self.rs = torch.arange(COTIZACIONES_MAX_POR_NODO + 1, device=dev)     # r como tensor: no recompila por r
        if backend is None and dev.type != "cuda":
            self.f = None
        else:
            self.f = torch.compile(_max_jugadas, dynamic=False, **({} if backend is None else {"backend": backend}))
        self.verificadas = set()

    def __call__(self, Rk_d, P_d, D_dw, filas, C, B, A_dw, r: int, permitido):
        args = (Rk_d, P_d, D_dw, filas, C, B, A_dw, self.rs[r], permitido)
        if self.f is None:
            return _max_jugadas(*args)
        clave = tuple(tuple(x.shape) for x in args)
        if clave in self.verificadas:
            return self.f(*args)
        ref = _max_jugadas(*args)
        try:
            out = self.f(*args)
            ok = bool(torch.allclose(out, ref, rtol=1e-5, atol=1e-2))
            motivo = "no coincide con la versión sin compilar"
        except Exception as e:                                       # noqa: BLE001 — cualquier falla: sin compilar
            if es_falta_de_memoria(e):                               # el barrido parte el bloque y sigue compilando
                raise
            ok, motivo = False, f"{type(e).__name__}: {e}"
        if not ok:
            print(f"AVISO: el núcleo compilado de la DP ({motivo}); se sigue sin compilar.", flush=True)
            self.f = None
            return ref
        self.verificadas.add(clave)
        return out


def _sin_carga(V, d0, s, f, ok_rep, smax):
    """E(h, i, s), (H, I): la mejor jugada sin carga desde el intermedio i (ver el docstring del módulo):
    volver a casa vacío o reposicionarse."""
    N = f.shape[0]
    jj = torch.arange(N, device=f.device)
    Vn = V[d0][:, jj[None, :], torch.clamp(s + f, max=smax)]                          # (H, I, J)
    rep = (_R0[0][None] + Vn).masked_fill(~(ok_rep & (s + _BASE[0] <= smax)), _NEG)    # R0_ij + V(j, s + f_ij)
    return torch.maximum(_R0_T[0], rep.amax(dim=-1))             # (H, I): _R0_T = volver a casa vacío desde i


# Tensores fijos del cálculo (los fija calcular_tabla): R0 (I, J), su transpuesta (H, I) y f_ij + f_jh (H, I, J).
_R0, _R0_T, _BASE = [None], [None], [None]


def _barrido(V, tab, f, ok_est, base, smax, dt, tau, reloj, ok_rep, nucleo, *, casas=None, dia_tab=None, d0s=range(7)):
    """Rellena V[d0, h, i, s] hacia atrás en s con los intentos de cotización (ver el docstring del módulo).

    La continuación se lee de la misma V en franjas posteriores, ya calculadas (f ≥ 1).
    ok_rep : (H, I, J) reposicionamiento vacío permitido (≤ REPOSICION_MAX_MILLAS, j ∉ {i, h}).
    nucleo : _Nucleo (el máximo sobre niveles y destinos de cada tablero).

    Opcionales (con los valores por defecto el cálculo es el de siempre, la tabla completa de B3 en el modo "datos"):
    casas  : (H',) nodos de casa de la 2.ª dimensión de V, `ok_est`, `base`, `ok_rep` y de los tensores fijos `_R0_T`, `_BASE`
             (None = todos los nodos, H' = N).
    dia_tab: `dia_tab(d0, q) -> int`, la fila de `tab` del día q desde la salida (None = el día de la semana `(d0 + q) % 7`).
    d0s    : los d0 que se calculan, índices de la 1.ª dimensión de V.
    """
    N = f.shape[0]
    S = tab["A"].shape[2]
    dev = f.device
    jj = torch.arange(N, device=dev)
    filas = jj[:, None]                                            # (I, 1)
    H = V.shape[1]
    casa = (jj[None, :] == (jj if casas is None else casas)[:, None])    # (H, J): j == h
    fT = f.T if casas is None else f.T[casas]                        # (H, I): f_ih de cada casa
    h_chunk = _h_chunk(N, S, memoria_libre(dev))
    for s in range(smax, -1, -1):
        q = int((s * dt) // _DIA_HORAS)                            # días enteros transcurridos
        R = COTIZACIONES_MAX_POR_NODO
        ss = [min(s + r * tau, smax) for r in range(R + 1)]
        oks = [ok_est & (x + base <= smax) for x in ss[:R]]        # (H, I, J) destino intermedio factible tras r rechazos
        vuelve = [(s + (r + 1) * tau + fT) <= smax for r in range(R)]                  # (H, I): si se pierde, aún puede volver
        for d0 in d0s:
            dw = (d0 + q) % 7 if dia_tab is None else dia_tab(d0, q)
            Ad, Dd = tab["A"][dw], tab["D"][dw]                    # (I, S, J), (I, S)
            Rk_d, P_d = tab["Rk"][dw], tab["P"][dw]
            Es = [_sin_carga(V, d0, x, f, ok_rep, smax) for x in ss]                                   # (H, I)
            Vns = [V[d0][:, jj[None, :], torch.clamp(x + f, max=smax)] for x in ss[:R]]                # (H, I, J)
            def intentos(h0, h1):
                """(h1 − h0, I): V de las casas h0 … h1 − 1 en la franja s."""
                cs = casa[h0:h1][:, None, None, :]                 # (hc, 1, 1, J)
                B = Es[R][h0:h1][:, :, None, None].expand(-1, -1, S, 1)                 # (hc, I, S, 1): B_R = E
                for r in range(R - 1, -1, -1):
                    C = torch.where(cs, 0.0, Vns[r][h0:h1][:, :, None, :])              # V(casa) = 0
                    permitido = (oks[r][h0:h1][:, :, None, :] | cs) & vuelve[r][h0:h1][:, :, None, None]
                    Q = nucleo(Rk_d, P_d, Dd, filas, C, B, Ad, r, permitido)            # (hc, I, S, 1)
                    B = torch.maximum(Q, Es[r][h0:h1][:, :, None, None])
                return B[..., 0].mean(dim=-1)

            h0 = 0
            while h0 < H:
                h1 = min(h0 + h_chunk, H)
                try:
                    V[d0, h0:h1, :, s] = intentos(h0, h1)
                    h0 = h1
                    continue
                except Exception as e:                             # noqa: BLE001
                    if not es_falta_de_memoria(e) or h1 - h0 == 1:
                        raise
                # Fuera del except: el traceback ya no retiene los tensores del intento.
                h_chunk = (h1 - h0) // 2
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"  DP: sin memoria; se sigue con bloques de {h_chunk} casas.", flush=True)
        reloj.avanzar(s)


def _raiz(V, tab, f, smax, dt, tau, dev, ok_rep_casa, nucleo):
    """V0[d0, h] (la primera decisión desde casa, en s = 0) y su error estándar.

    En casa sin haber salido no hay "volver": E = reposicionarse vacío ≤ 300 mi → R0_hj + V(j, s + f_hj). Con los
    COTIZACIONES_MAX_POR_NODO intentos de cotización, como el barrido. Si no hay ninguna jugada, el camión no sale:
    valor 0.
    """
    N = f.shape[0]
    h_idx = torch.arange(N, device=dev)
    filas = h_idx[:, None]
    noeye = ~torch.eye(N, dtype=torch.bool, device=dev)
    V0 = torch.zeros(7, N, device=dev)
    se = torch.full((7, N), float("nan"), device=dev)
    R0 = tab["R0"]                                                 # (H, J): fila de casa
    R = COTIZACIONES_MAX_POR_NODO
    ss = [min(r * tau, smax) for r in range(R + 1)]                # s = 0: franja tras r rechazos
    oks = [((x + f + f.T) <= smax) & noeye for x in ss[:R]]       # (H, J) ida y vuelta posibles tras r rechazos

    def sin_carga(x, Vr):
        rep = (R0 + Vr).masked_fill(~(ok_rep_casa & ((x + f + f.T) <= smax)), _NEG)
        return rep.amax(dim=-1)

    for d0 in range(7):
        dw = d0 % 7
        Vr = [V[d0][h_idx[:, None], h_idx[None, :], (x + f).clamp(max=smax)] for x in ss]               # (H, J)
        Es = [sin_carga(x, v) for x, v in zip(ss, Vr)]
        Ad = tab["A"][dw][h_idx]                                    # (H, S, J): tablero sorteado en casa
        Dd = tab["D"][dw][h_idx]                                    # (H, S)
        Rk_d, P_d = tab["Rk"][dw], tab["P"][dw]
        # Mismas funciones que el barrido, con bloque = 1 (I = H es la casa misma). Después de perder, sin ninguna
        # otra jugada el ciclo falla (PENALIZACION_USD); en r = 0, si hay jugadas hay que tomar una.
        S_ = Ad.shape[1]
        falla = lambda x: torch.where(x <= _NEG / 2, torch.full_like(x, PENALIZACION_USD), x)
        B = falla(Es[R])[None, :, None, None].expand(1, -1, S_, 1)
        for r in range(R - 1, -1, -1):
            Q = nucleo(Rk_d, P_d, Dd, filas, Vr[r][None, :, None, :], B, Ad, r, oks[r][None, :, None, :])
            B = torch.maximum(Q, Es[r][None, :, None, None])
            if r > 0:
                B = falla(B)
        mejor = B[0, ..., 0]                                        # (H, S)
        # Sin ninguna jugada en s = 0 el camión no sale (0, exógeno).
        mejor = torch.where(mejor <= _NEG / 2, torch.zeros_like(mejor), mejor)
        V0[d0] = mejor.mean(dim=-1)
        se[d0] = mejor.std(dim=-1) / np.sqrt(mejor.shape[-1])
    return V0, se


def calcular_tabla(market, time_matrix, distance_arr, diesel_arr,
                   S=UBDP_S, dt=UBDP_DT_HORAS, seed=UBDP_SEED, device=None,
                   max_horas=UBDP_TIEMPO_MAX_HORAS, verbose: bool = False) -> TablaDP:
    """Calcula V y V0 con COTIZACIONES_MAX_POR_NODO intentos de cotización por visita.

    Lanza UBDPNoTratable si pasa de `max_horas` (None = sin tope)."""
    dev = device or DEVICE
    N = market.num_nodes
    T = np.asarray(time_matrix, dtype=float)
    dist = np.asarray(distance_arr, dtype=float)
    diesel = np.asarray(diesel_arr, dtype=float)
    smax = int(np.floor(MAX_DURATION / dt + 1e-9))
    Ns = smax + 1
    tau = franjas_rechazo(dt)
    f_np = np.floor(T / dt + 1e-9).astype(np.int64)          # franjas de viaje, redondeo hacia abajo
    if f_np[~np.eye(N, dtype=bool)].min() < 1:
        raise ValueError("Hay tiempos de viaje menores a un paso de la DP: la recursión no estaría "
                         "bien fundada. Reduce UBDP_DT_HORAS.")
    reloj = _Reloj(total=Ns, max_horas=max_horas, verbose=verbose)

    tableros = _sortear_tableros(market, dist, diesel, S, seed)
    tab = {k: torch.as_tensor(tableros[k]).to(dev) for k in ("A", "D", "Rk", "P", "R0")}
    f = torch.from_numpy(f_np).to(dev)
    eye = torch.eye(N, dtype=torch.bool, device=dev)
    # Destinos que cuentan como "continuar": j ≠ i y j ≠ h (el retorno va aparte).
    ok_est = (~eye)[None, :, :] & (~eye)[:, None, :]         # (H, I, J)
    base = f[None, :, :] + f.T[:, None, :]                   # (H, I, J) = f_ij + f_jh
    rep = torch.from_numpy(vacio_permitido(dist)).to(dev)    # (I, J) vacío ≤ REPOSICION_MAX_MILLAS
    ok_rep = rep[None] & ok_est                              # (H, I, J): reposicionarse a j ∉ {i, h}
    ok_rep_casa = rep                                        # (H, J): desde casa (j ≠ h por la diagonal)
    _R0[0], _R0_T[0], _BASE[0] = tab["R0"], tab["R0"].T.contiguous(), base
    nucleo = _Nucleo(torch.device(dev))

    # f ≥ 1 garantiza que la continuación se lee de franjas ya calculadas.
    V = torch.zeros(7, N, N, Ns, device=dev)
    _barrido(V, tab, f, ok_est, base, smax, dt, tau, reloj, ok_rep, nucleo)
    V0, V0_se = _raiz(V, tab, f, smax, dt, tau, dev, ok_rep_casa, nucleo)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return TablaDP(T, V.cpu().numpy(), V0.cpu().numpy(), V0_se.cpu().numpy(),
                   dt=dt, S=S, tiempo_calculo=reloj.horas() * 3600.0)


def es_falta_de_memoria(e: BaseException) -> bool:
    return isinstance(e, MemoryError) or isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or \
        (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def tabla_vigente(market, time_matrix, distance_arr, diesel_arr, S=UBDP_S, dt=UBDP_DT_HORAS,
                  seed=UBDP_SEED, path=None) -> bool:
    """True si cargar_o_calcular_tabla no tendría nada que calcular: hay un .npz con la misma firma, o las tablas son del generador
    (B3 no lee la tabla V)."""
    if market.fuente_tablas is not None:
        return True
    path = path or tabla_path(market.num_nodes, market)
    firma = _firma(market, time_matrix, distance_arr, diesel_arr, S, dt, seed)
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["firma"]) == firma:
                return True
    return False


def cargar_o_calcular_tabla(market, time_matrix, distance_arr, diesel_arr,
                            S=UBDP_S, dt=UBDP_DT_HORAS, seed=UBDP_SEED, device=None,
                            path=None, verbose=True, max_horas=UBDP_TIEMPO_MAX_HORAS):
    """La tabla guardada si existe y coincide con los datos; si no, la calcula y la guarda.

    Devuelve None solo si el cálculo se quedó sin memoria o pasó de `max_horas` (None = sin tope): esta corrida sigue
    sin B3 ("no tratable") y no se guarda nada.

    Con las tablas del generador (`market.fuente_tablas`) no hay tabla que calcular: B3 planifica cada episodio y solo necesita la
    rejilla de franjas (`RejillaDelPlan`)."""
    if market.fuente_tablas is not None:
        return RejillaDelPlan(dt)
    path = path or tabla_path(market.num_nodes, market)
    firma = _firma(market, time_matrix, distance_arr, diesel_arr, S, dt, seed)
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["firma"]) == firma:
                if verbose:
                    print(f"Tabla de B3 (DP): tabla V cargada de {path}")
                return TablaDP(time_matrix, z["V"], z["V0"], z["V0_se"], dt=dt, S=S,
                               tiempo_calculo=float(z["tiempo_calculo"]))
        if verbose:
            print(f"Tabla de B3 (DP): {path} no coincide con los datos actuales; se recalcula.")
    if verbose:
        tope = "sin tope de tiempo" if max_horas is None else f"tope {max_horas} h"
        print(f"Tabla de B3 (DP): calculando la tabla V ({market.num_nodes} nodos, S={S}, dt={dt} h, {tope})...",
              flush=True)
    try:
        tabla = calcular_tabla(market, time_matrix, distance_arr, diesel_arr, S, dt, seed, device, max_horas,
                               verbose=verbose)
    except Exception as e:                                                   # noqa: BLE001
        if not (isinstance(e, UBDPNoTratable) or es_falta_de_memoria(e)):
            raise
        print(f"Tabla de B3 (DP): no calculada a {market.num_nodes} nodos: {str(e)[:300]}", flush=True)
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # A un temporal y después os.replace: otro proceso nunca
    # lee una tabla a medio escribir.
    tmp = f"{path[:-4]}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, firma=firma, V=tabla.V, V0=tabla.V0, V0_se=tabla.V0_se,
                        tiempo_calculo=tabla.tiempo_calculo)
    os.replace(tmp, path)
    if verbose:
        print(f"Tabla de B3 (DP): tabla V calculada en {tabla.tiempo_calculo:.1f} s → {path}")
    return tabla


def main():
    """Calcula (o confirma) la tabla V de B3 de N nodos en un proceso aparte: antes de entrenar, o mientras se
    entrena en otra GPU (main.py lo lanza solo con CUDA_VISIBLE_DEVICES en la segunda GPU)."""
    import argparse
    from mercado.fuente_generador import adjuntar_fuente
    from mercado.market_process import MarketProcess, asegurar_parametros
    from problem_data import load_matrices
    ap = argparse.ArgumentParser(description="Tabla V de B3 (DP con los intentos de cotización).")
    ap.add_argument("--num-nodes", type=int, required=True)
    ap.add_argument("--max-horas", type=float, default=UBDP_TIEMPO_MAX_HORAS)
    args = ap.parse_args()
    asegurar_parametros()
    tm, _, _, dist, diesel, *_ = load_matrices(args.num_nodes)
    print(f"Dispositivo: {DEVICE}" + (f" ({torch.cuda.get_device_name(DEVICE)})" if DEVICE.type == "cuda" else ""),
          flush=True)
    market = MarketProcess(args.num_nodes)
    adjuntar_fuente(market)       # config.FUENTE_MERCADO / TABLAS_MERCADO: con las tablas del generador, otra tabla V
    tabla = cargar_o_calcular_tabla(market, tm, dist, diesel, max_horas=args.max_horas)
    print("no tratable" if tabla is None else f"lista ({tabla.tiempo_calculo / 3600:.2f} h)")
    if DEVICE.type == "cuda":
        print(f"Memoria máxima de GPU: {torch.cuda.max_memory_allocated(DEVICE) / 2**30:.2f} GiB "
              f"de {torch.cuda.get_device_properties(DEVICE).total_memory / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
