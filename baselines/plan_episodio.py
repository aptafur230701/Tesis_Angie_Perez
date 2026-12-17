"""
baselines/plan_episodio.py
==========================
Los planes de B2 y B3: la recursión hacia atrás sobre (nodo, franja) de la casa del camión (una sola salida) con los tableros que el
pronóstico del mercado (`baselines/pronostico_mercado.py`) espera para ESTE episodio, a partir del mercado publicado hoy. Un plan por
episodio y día de mercado; B2 y B3 lo leen igual (baselines/b2_b3_memoria.py) y se diferencian en lo que planean:

  · B3 resuelve la programación dinámica con los intentos de cotización sobre todos los tableros sorteados del pronóstico
    (`calcular_planes_b3`): V(i, s) = media_b B_0, con
        G_jk(s)  = r_jk + V(j, s + f_ij)                r_jk = lane_reward(p_jk, carga, d_ij, c_ij); V(casa) = 0
        E(s)     = mejor jugada sin carga (routing_env.py): volver a casa vacío (−c), reposicionarse vacío a j a
                   ≤ REPOSICION_MAX_MILLAS (R0_ij + V(j, s + f_ij)); no hay acción de esperar
        B_r      = max( E(s+rτ), max_j max_k [ P_k G_jk(s+rτ) + (1 − P_k) B_{r+1} ] )     después de r rechazos
        B_R      = E(s+Rτ)                                           R = COTIZACIONES_MAX_POR_NODO (5 h / τ)
    τ = COTIZACION_HORAS en franjas (redondeo hacia abajo). Un rechazo reusa el MISMO tablero: uno nuevo solo se ve al llegar a otro
    nodo. Cada carga de una lane es una cotización distinta. Lejos de casa se cotiza solo si, al perder, aún se puede volver (la máscara
    del entorno). Si se queda sin jugadas después de perder, el ciclo falla (PENALIZACION_USD).
  · B2 resuelve una recursión determinista con el valor esperado de cada arco futuro (`valores_esperados`): el de una lane con n cargas
    cotizables es `valor_reintentos` con la probabilidad y el precio medios del pronóstico, promediado sobre cuántas cargas tendrá
    (`calcular_planes_b2`: V(i, s) = max(ev_casa(i → casa), max_l ev(i → l) + V(l, s + f_il))).

Todo corre en el dispositivo (la GPU): `planes_de_episodios` sortea el pronóstico de cada fila con `ModeloPronostico.tableros` y arma el
plan. Los planes de B3 de hasta B3_PLANES_LOTE episodios se resuelven a la vez (un episodio es una fila de un tensor (E, ...) y los
kernels trabajan sobre los E planes; `_Nucleo` compila el paso de la DP en un solo kernel de reducción que nunca escribe los tensores
(E, I, S, J) de cada nivel de precio). Solo se calculan las franjas desde las 14·q0 h del día de hoy (las anteriores no se leen), y lo
que no depende del intento r se calcula una vez por franja: E(x) de cada franja se guarda y se lee, y las máscaras y las continuaciones
de los 20 intentos salen de un solo broadcast / gather.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import torch

from config import (
    B3_PLANES_LOTE, CACHE_PLANES_GB, COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO, HORAS_DIA_MERCADO, MARKET_DIAS_EPISODIO, MAX_DURATION,
    UBDP_DT_HORAS,
)
from memoria_gpu import FRAC_MEMORIA_LIBRE, es_falta_de_memoria, memoria_libre
from pricing import (
    U_NIVELES_ARR, lane_cost_t, lane_reward_t, precios_niveles_t, prob_ganar_t, ubicacion_aceptacion_t, valor_reintentos_t,
)
from routing_env import vacio_permitido
from problem_data import lane_reward

_NEG = -1e9          # "menos infinito" finito: evita NaN en sumas


def franjas_rechazo(dt: float) -> int:
    """τ: franjas que consume un rechazo (COTIZACION_HORAS redondeado hacia abajo, como los viajes)."""
    return int(np.floor(COTIZACION_HORAS / dt + 1e-9))


class PlanEstatico:
    """Lo que el plan de un episodio no cambia: tiempos de viaje en franjas, destinos factibles, `smax`, `tau`, el núcleo."""

    def __init__(self, time_matrix, distance_arr, diesel_arr, device, dt: float = UBDP_DT_HORAS):
        dev = torch.device(device)
        T = np.asarray(time_matrix, dtype=float)
        dist, diesel = np.asarray(distance_arr, dtype=float), np.asarray(diesel_arr, dtype=float)
        N = T.shape[0]
        f_np = np.floor(T / dt + 1e-9).astype(np.int64)
        if f_np[~np.eye(N, dtype=bool)].min() < 1:
            raise ValueError("Hay tiempos de viaje menores a un paso de la DP: reduce UBDP_DT_HORAS.")
        self.N, self.dt, self.device = N, dt, dev
        self.smax = int(np.floor(MAX_DURATION / dt + 1e-9))
        self.Ns = self.smax + 1
        self.tau = franjas_rechazo(dt)
        self.por_dia = int(round(HORAS_DIA_MERCADO / dt))             # franjas por día de mercado
        self.f = torch.from_numpy(f_np).to(dev)
        eye = torch.eye(N, dtype=torch.bool, device=dev)
        self.ok_est = (~eye)[None, :, :] & (~eye)[:, None, :]       # (H, I, J): j ≠ i y j ≠ h
        self.base = self.f[None, :, :] + self.f.T[:, None, :]        # (H, I, J) = f_ij + f_jh
        rep = torch.from_numpy(vacio_permitido(dist)).to(dev)
        self.ok_rep = rep[None] & self.ok_est
        self.R0 = torch.as_tensor(lane_reward(np.zeros_like(dist), 0, dist, diesel).astype(np.float32)).to(dev)
        self.nucleo = _Nucleo(dev)
        self.dist_t = torch.as_tensor(dist, dtype=torch.float64, device=dev)[..., None]       # (N, N, 1), para los rewards por nivel
        self.diesel_t = torch.as_tensor(diesel, dtype=torch.float64, device=dev)[..., None]
        self.u_niv = torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64, device=dev)
        self._huella = None

    def huella(self) -> str:
        """Huella de lo que el plan lee de la red (franjas de viaje, reward vacío, distancias, diésel, paso y dispositivo): parte de la clave
        de `CachePlanes`. Se calcula una vez."""
        if self._huella is None:
            h = hashlib.sha1()
            for x in (self.f, self.R0, self.dist_t, self.diesel_t):
                h.update(x.detach().cpu().numpy().tobytes())
            h.update(repr((self.dt, str(self.device))).encode())
            self._huella = h.hexdigest()
        return self._huella


class CachePlanes:
    """Planes `V[nodo, franja]` ya resueltos, en la RAM, con tope de bytes (el más viejo sale primero).

    Un plan lo determinan el tablero de hoy, la casa, el día de mercado, el pronóstico, S, la semilla y la creencia (`planes_de_episodios`
    arma la clave con eso): no depende de qué política lo pide, de la fila ni del lote. B3, B3-1cot, "DRL-dest+dp" y la sombra del DRL piden
    los mismos planes, y el barrido de validate_pricing los pide otra vez en cada celda (cambia el mundo, no la creencia); con el caché cada
    plan se resuelve una sola vez. Los guarda como copias en la CPU: no ocupan memoria de la GPU."""

    def __init__(self, max_bytes: float):
        self.max_bytes = float(max_bytes)
        self._d = {}                                  # clave → tensor (N, Ns) float32 en la CPU, en orden de inserción
        self.bytes = 0
        self.aciertos = self.fallos = 0

    def get(self, clave):
        v = self._d.get(clave)
        if v is None:
            self.fallos += 1
        else:
            self.aciertos += 1
        return v

    def put(self, clave, v: torch.Tensor) -> None:
        n = v.numel() * v.element_size()
        if clave in self._d or n > self.max_bytes:
            return
        while self._d and self.bytes + n > self.max_bytes:
            viejo = self._d.pop(next(iter(self._d)))
            self.bytes -= viejo.numel() * viejo.element_size()
        self._d[clave] = v
        self.bytes += n


def cache_de(modelo):
    """El `CachePlanes` del pronóstico `modelo` (lo comparten todas las políticas que lo usan; se crea la primera vez), o None si
    CACHE_PLANES_GB = 0."""
    if CACHE_PLANES_GB <= 0:
        return None
    c = getattr(modelo, "_cache_planes", None)
    if c is None:
        c = CachePlanes(CACHE_PLANES_GB * 1e9)
        try:
            modelo._cache_planes = c
        except AttributeError:                        # un modelo que no admite atributos: sin caché
            return None
    return c


def _semilla_plan(semilla_base: int, q0: int, casa: int, cargas_fila) -> int:
    """Semilla del pronóstico de un plan: depende solo de (semilla_base, día, casa, las cargas de hoy)."""
    huella = int.from_bytes(hashlib.sha1(np.ascontiguousarray(cargas_fila).tobytes()).digest()[:8], "little")
    return int(np.random.SeedSequence([int(semilla_base), int(q0), int(casa), huella]).generate_state(1)[0])


def _paso_lote(Rk, P, A, C, B, E_r, r, permitido):
    """Un intento r de la DP de E planes a la vez: B_r = max(E_r, max_j max_k [P_k (r_k + C_j) + (1 − P_k) B_{r+1}]) (E, I, S, 1).

    Es el máximo sobre destinos y niveles de precio de cada tablero + el máximo con la jugada sin carga, con los tableros de cada plan en su fila: Rk (E, K, I, S, J) (el
    sorteo m de cada tablero usa sus propios precios: `D[l, i, m] = m`, así que no hay gather por día sorteado), P (E, I, S, K),
    A (E, I, S, J) int8, C (E, I, 1, J), B (E, I, S, 1), E_r (E, I, 1, 1), r 0-d, permitido (E, I, 1, J)."""
    valido = (A > r) & permitido
    acc = None
    for k in range(Rk.shape[1]):
        p = P[..., k][..., None]                                   # (E, I, S, 1)
        v = p * (Rk[:, k] + C) + (1.0 - p) * B
        acc = v if acc is None else torch.maximum(acc, v)
    mejor = acc.masked_fill(~valido, _NEG).amax(dim=-1, keepdim=True)
    return torch.maximum(mejor, E_r)


class _Nucleo:
    """`_paso_lote` compilado en la GPU (torch.compile, inductor), o sin compilar en la CPU o si falla.

    Cada forma de entrada nueva (lotes de planes, tamaños de cubeta) se compila una vez y se verifica contra la versión sin compilar en
    su primera llamada (una sincronización por forma); si no coincide (o la compilación falla) sigue sin compilar. backend: el de
    torch.compile (los tests en CPU usan "aot_eager"); None ⇒ inductor en la GPU y sin compilar en la CPU."""

    def __init__(self, dev, backend: str = None):
        self.rs = torch.arange(COTIZACIONES_MAX_POR_NODO + 1, device=dev)     # r como tensor: no recompila por r
        if backend is None and dev.type != "cuda":
            self.f = None
        else:
            self.f = torch.compile(_paso_lote, dynamic=False, **({} if backend is None else {"backend": backend}))
        self.verificadas = set()

    def __call__(self, Rk, P, A, C, B, E_r, r: int, permitido):
        args = (Rk, P, A, C, B, E_r, self.rs[r], permitido)
        if self.f is None:
            return _paso_lote(*args)
        clave = tuple(tuple(x.shape) for x in args)
        if clave in self.verificadas:
            return self.f(*args)
        ref = _paso_lote(*args)
        try:
            out = self.f(*args)
            ok = bool(torch.allclose(out, ref, rtol=1e-5, atol=1e-2))
            motivo = "no coincide con la versión sin compilar"
        except Exception as e:                                       # noqa: BLE001 — cualquier falla: sin compilar
            if es_falta_de_memoria(e):                               # el lote se parte y sigue compilando
                raise
            ok, motivo = False, f"{type(e).__name__}: {e}"
        if not ok:
            print(f"AVISO: el núcleo compilado de la DP ({motivo}); se sigue sin compilar.", flush=True)
            self.f = None
            return ref
        self.verificadas.add(clave)
        return out


def calcular_planes_b3(est: PlanEstatico, tab: dict, casas, q0: int, s_min: int = 0) -> torch.Tensor:
    """`V[e, nodo, franja]` (E, N, Ns) float32 de E planes con una sola salida cada uno (d0 = 0).

    `tab`: `A (E, L, N, S, N) int8`, `P (E, L, N, S, K) float32`, `Rk (E, L, K, N, S, N) float32` (el sorteo m del tablero usa los precios del
    sorteo m) y `R0 (N, N)`; `casas` (E,) la casa de cada plan; `q0` el día de hoy desde la salida (el mismo en los E). Hoy es el rezago 0:
    el día q desde la salida lee la fila `min(max(q − q0, 0), L − 1)` de los L tableros (antes de hoy y después del último, el más
    cercano), la misma para los E planes, así que es una vista y no una copia. Solo calcula las franjas ≥ `s_min`; las anteriores
    quedan en 0 (B3 no las lee)."""
    dev, N, Ns, smax, tau, dt = est.device, est.N, est.Ns, est.smax, est.tau, est.dt
    h = torch.as_tensor(casas, dtype=torch.long, device=dev)
    E, L, _, S, _ = tab["A"].shape
    R = COTIZACIONES_MAX_POR_NODO
    f, R0, nucleo = est.f, tab["R0"], est.nucleo
    jj = torch.arange(N, device=dev)
    ok_est, base, ok_rep = est.ok_est[h], est.base[h], est.ok_rep[h]            # (E, I, J)
    R0_T = R0.T.contiguous()[h]                                                 # (E, I): volver a casa vacío desde i
    fT = f.T[h]                                                                 # (E, I): f_ih
    casa = (jj[None, :] == h[:, None])[None, :, None, :]                        # (1, E, 1, J): j == h
    pasos = torch.arange(R + 1, device=dev) * tau                               # r·τ
    destino = jj[None, None, :]
    V = torch.zeros(E, N, Ns, device=dev)
    Etab = torch.zeros(Ns, E, N, device=dev)                                    # E(x) de cada franja x ya calculada
    for s in range(smax, s_min - 1, -1):
        # Mejor jugada sin carga en s (lee V en franjas > s): se guarda, la usan las franjas s − rτ.
        Vn = V[:, jj[None, :], torch.clamp(s + f, max=smax)]                                  # (E, I, J)
        rep = (R0[None] + Vn).masked_fill(~(ok_rep & (s + base <= smax)), _NEG)
        Etab[s] = torch.maximum(R0_T, rep.amax(dim=-1))
        ss = torch.clamp(s + pasos, max=smax)                                                 # (R + 1,): franja tras r rechazos
        Es = Etab[ss]                                                                         # (R + 1, E, I)
        Vns = V[:, destino, torch.clamp(ss[:R, None, None] + f[None], max=smax)]              # (E, R, I, J)
        C = torch.where(casa, 0.0, Vns.permute(1, 0, 2, 3)).contiguous()                      # (R, E, I, J), V(casa) = 0
        oks = ok_est[None] & (ss[:R, None, None, None] + base[None] <= smax)                  # (R, E, I, J)
        vuelve = ((s + pasos[1:])[:, None, None] + fT[None]) <= smax                          # (R, E, I): si se pierde, aún puede volver
        permitido = (oks | casa) & vuelve[..., None]
        dw = min(max(int((s * dt) // HORAS_DIA_MERCADO) - q0, 0), L - 1)                         # fila de tableros del día de la franja
        Rk_d, P_d, A_d = tab["Rk"][:, dw], tab["P"][:, dw], tab["A"][:, dw]
        B = Es[R][:, :, None, None].expand(E, N, S, 1).contiguous()                           # B_R = E
        for r in range(R - 1, -1, -1):
            B = nucleo(Rk_d, P_d, A_d, C[r][:, :, None, :], B, Es[r][:, :, None, None], r, permitido[r][:, :, None, :])
        V[:, :, s] = B[..., 0].mean(dim=-1)
    return V


def _tableros_del_plan(est: PlanEstatico, market, tab_pron):
    """Los tableros de un plan a partir del pronóstico sorteado (`TablerosPronostico`, L rezagos × S sorteos), en el dispositivo:
    `A (L, N, S, N) int8` (cargas cotizables, `min(cargas, COTIZACIONES_MAX_POR_NODO)`), `P (L, N, S, K) float32` (P_k de ganar con el LTR
    sorteado del origen y la aceptación CREÍDA del mercado) y `Rk (L, K, N, S, N) float32` (lane_reward cobrando el nivel k con carga; el
    sorteo m usa los precios del sorteo m en todos los orígenes)."""
    dev = est.device
    A = torch.clamp(torch.as_tensor(tab_pron.loads, device=dev), max=COTIZACIONES_MAX_POR_NODO).to(torch.int8).permute(0, 2, 1, 3).contiguous()
    a = ubicacion_aceptacion_t(torch.as_tensor(tab_pron.ltr, dtype=torch.float64, device=dev), market.ltr_ref, market.a0_creida,
                               market.gamma_creida)                                                          # (L, S, N)
    P = prob_ganar_t(est.u_niv, a[..., None], market.b_creida).float().permute(0, 2, 1, 3).contiguous()    # (L, N, S, K)
    precios = precios_niveles_t(torch.as_tensor(tab_pron.cuant, device=dev).double(), est.u_niv)             # (L, S, N, N, K)
    Rk = lane_reward_t(precios, torch.ones_like(precios), est.dist_t, est.diesel_t).float().permute(0, 4, 2, 1, 3)
    return A, P, Rk


def _tablero_medio(A, P, Rk):
    """Los tableros del plan colapsados en UN tablero medio (S = 1): cargas = la media sobre los sorteos redondeada al entero más cercano
    (una lane con menos de 0.5 cargas esperadas desaparece), P y Rk = la media. Es lo que mantiene `B3-tablero-medio`: la
    aceptación y los reintentos siguen siendo estocásticos, pero el futuro se planea sobre el mercado esperado y no sobre sus sorteos."""
    return (A.float().mean(dim=2, keepdim=True).round().to(torch.int8), P.mean(dim=2, keepdim=True), Rk.mean(dim=3, keepdim=True))


def valores_esperados(est: PlanEstatico, market, tab_pron) -> tuple:
    """`(ev, ev_casa)`, cada uno `(L, N, N)` float64: el valor esperado de un arco futuro i → j en cada uno de los L rezagos del pronóstico
    (`TablerosPronostico`, L rezagos × S sorteos), cotizando con la regla miope, y el del arco que cierra el ciclo (volver a casa).

    Con las S sorteos del rezago:
        f_a[i, j]  = fracción de sorteos en que la lane tiene a = min(cargas, COTIZACIONES_MAX_POR_NODO) cargas cotizables
        r̄_k[i, j]  = reward de cobrar el nivel k con carga, al precio medio de la lane (media de los cuantiles de los sorteos)
        P̄_k[i]     = media de σ(a_i − b·logit(u_k)) sobre los sorteos de LTR del origen, con la aceptación CREÍDA del mercado
        V_a        = valor de la lane con a intentos (pricing.valor_reintentos; perderlos todos vale 0, o −c si cierra el ciclo)
        ev         = Σ_{a ≥ 1} f_a · V_a − f_0 · c                  (sin carga el arco se recorre vacío)
    """
    dev = est.device
    cargas = torch.clamp(torch.as_tensor(tab_pron.loads, device=dev), max=COTIZACIONES_MAX_POR_NODO)          # (L, S, N, N)
    ltr = torch.as_tensor(tab_pron.ltr, dtype=torch.float64, device=dev)                                      # (L, S, N)
    a = ubicacion_aceptacion_t(ltr, market.ltr_ref, market.a0_creida, market.gamma_creida)
    P = prob_ganar_t(est.u_niv, a[..., None], market.b_creida).mean(dim=1)                                     # (L, N, K)
    q_medio = torch.as_tensor(tab_pron.cuant, device=dev).double().mean(dim=1)                                 # (L, N, N, 6)
    r = lane_reward_t(precios_niveles_t(q_medio, est.u_niv), torch.ones_like(q_medio[..., :1]), est.dist_t, est.diesel_t)   # (L, N, N, K)
    costo = lane_cost_t(est.dist_t[..., 0], est.diesel_t[..., 0])                                              # (N, N)
    frec = [(cargas == n).sum(dim=1).double() / cargas.shape[1] for n in range(COTIZACIONES_MAX_POR_NODO + 1)]   # (L, N, N) cada una
    salida = []
    for base in (torch.zeros_like(costo), -costo):
        V = valor_reintentos_t(P[:, :, None, :], r, base, COTIZACIONES_MAX_POR_NODO)                         # (R + 1, L, N, N)
        salida.append(-frec[0] * costo + sum(frec[n] * V[n] for n in range(1, COTIZACIONES_MAX_POR_NODO + 1)))
    return tuple(salida)


def calcular_planes_b2(est: PlanEstatico, ev: torch.Tensor, ev_casa: torch.Tensor, casas, q0: int, s_min: int = 0) -> torch.Tensor:
    """`V[e, nodo, franja]` (E, N, Ns) float32 del plan determinista de B2 de E episodios con una sola salida cada uno.

    `ev`, `ev_casa`: (E, L, N, N) float64 de `valores_esperados` (el rezago 0 es hoy); `casas` (E,); `q0` el día de hoy desde la salida
    (el mismo en los E). Desde i en la franja s se cierra el ciclo (ev_casa[i, casa]) o se sigue a otro nodo l ∉ {i, casa} desde el que
    todavía se puede volver (ev[i, l] + V(l, s + f_il)); el día q de la franja lee la fila `min(max(q − q0, 0), L − 1)`, como el plan de
    B3. Solo calcula las franjas ≥ `s_min`; las anteriores quedan en 0."""
    dev, N, Ns, smax, dt = est.device, est.N, est.Ns, est.smax, est.dt
    h = torch.as_tensor(casas, dtype=torch.long, device=dev)
    E, L = ev.shape[:2]
    f, ok_est, base = est.f, est.ok_est[h], est.base[h]                          # (N, N), (E, I, J), (E, I, J)
    jj = torch.arange(N, device=dev)
    V = torch.zeros((E, N, Ns), dtype=torch.float64, device=dev)
    for s in range(smax, s_min - 1, -1):
        dw = min(max(int((s * dt) // HORAS_DIA_MERCADO) - q0, 0), L - 1)
        cierre = ev_casa[:, dw][torch.arange(E, device=dev)[:, None], jj[None, :], h[:, None]]               # (E, I): ev_casa[i, casa]
        cont = V[:, jj[None, :].expand(N, N), torch.clamp(s + f, max=smax)]                                  # (E, I, J) = V[e, j, s + f_ij]
        cand = (ev[:, dw] + cont).masked_fill(~(ok_est & (s + base <= smax)), -float("inf"))
        V[:, :, s] = torch.maximum(cierre, cand.amax(dim=-1))
    return V.float()


def _cubeta(n: int, e_max: int) -> int:
    """Tamaño del lote en la GPU: n redondeado a 4, 16 o `e_max`. Cada tamaño distinto compila el núcleo una vez; los planes de relleno se descartan."""
    for b in sorted({min(4, e_max), min(16, e_max), e_max}):
        if n <= b:
            return b
    return e_max


def planes_de_episodios(modelo, est: PlanEstatico, market, estado, filas, casas, S: int, semilla_base: int, tipo: str = "b3",
                        lote: int = None, medio: bool = False, cache: CachePlanes = None) -> torch.Tensor:
    """`(len(filas), N, Ns)` float32: el plan de cada (fila, casa) de `estado`, `V[nodo, franja]` de la casa con una sola salida, de B3
    (`tipo="b3"`, `calcular_planes_b3`) o de B2 (`tipo="b2"`, `calcular_planes_b2`).

    Hoy es el día `q0 = estado.dia[fila]` desde la salida y quedan `L = MARKET_DIAS_EPISODIO − q0` tableros (el 0, hoy, exactamente el
    observado). El sorteo depende solo de (semilla_base, q0, casa, las cargas de hoy): el plan de una fila es el mismo en cualquier lote,
    posición u orden, y B2 y B3 ven el mismo pronóstico. Los episodios del mismo día `q0` forman lotes: de hasta `lote` planes de B3
    (B3_PLANES_LOTE, recortado a la memoria libre de la GPU) y todos juntos los de B2, que solo guardan los valores esperados. El estado
    se pasa a numpy una sola vez, solo las filas pedidas (la descomposición del tablero observado y la semilla).

    `medio=True` (solo B3; diagnóstico "B3-tablero-medio"): los S sorteos se colapsan en un tablero medio (`_tablero_medio`) y la DP
    corre sobre ese único tablero.

    `cache` (`cache_de`): los planes ya resueltos se leen de ahí y solo se calculan los que faltan. La clave de una fila es todo lo que
    determina su plan: el tipo, `medio`, S, la semilla base, la red (`est.huella`), la creencia del mercado, el día q0, la casa y el
    tablero de hoy (cargas, mediana, índice, día de la semana). El resultado es el mismo con y sin caché."""
    if tipo not in ("b2", "b3"):
        raise ValueError(f"tipo de plan desconocido: {tipo!r}")
    if medio and tipo != "b3":
        raise ValueError("el tablero medio es solo de B3")
    filas, casas = [int(x) for x in filas], [int(x) for x in casas]
    n = len(filas)
    if n == 0:
        return torch.zeros((0, est.N, est.Ns), dtype=torch.float32, device=est.device)
    sel = torch.as_tensor(filas, dtype=torch.long, device=estado.cargas.device)
    q0s = estado.dia[sel].cpu().numpy().astype(np.int64)
    est_np = SimpleNamespace(**{c: getattr(estado, c)[sel].cpu().numpy() for c in ("cargas", "p50", "indice", "dow")})
    semillas = [_semilla_plan(semilla_base, q0s[i], casas[i], est_np.cargas[i]) for i in range(n)]
    Ls = [max(MARKET_DIAS_EPISODIO - int(q), 1) for q in q0s]
    K, N, dev = est.u_niv.numel(), est.N, est.device
    out = torch.zeros((n, N, est.Ns), dtype=torch.float32, device=dev)

    # Los planes que el caché ya tiene se copian; solo se calculan los demás (`faltan`).
    faltan, claves = list(range(n)), None
    if cache is not None:
        base = (tipo, bool(medio), int(S), int(semilla_base), est.huella(), float(market.ltr_ref), float(market.a0_creida),
                float(market.b_creida), float(market.gamma_creida))
        claves = []
        for i in range(n):
            tablero = hashlib.sha1()
            for c in ("cargas", "p50", "indice"):
                tablero.update(np.ascontiguousarray(getattr(est_np, c)[i]).tobytes())
            claves.append(base + (int(q0s[i]), casas[i], int(est_np.dow[i]), tablero.digest()))
        previos = [cache.get(c) for c in claves]
        hechos = [i for i in range(n) if previos[i] is not None]
        if hechos:
            out[torch.as_tensor(hechos, device=dev)] = torch.stack([previos[i] for i in hechos]).to(dev)
        faltan = [i for i in range(n) if previos[i] is None]

    # Lotes: por día q0 (el barrido, la fila de tableros y s_min dependen de él), de hasta e_max planes.
    e_max = max(len(faltan), 1) if tipo == "b2" else max(1, int(lote or B3_PLANES_LOTE))
    if tipo == "b3" and dev.type == "cuda":
        por_plan = MARKET_DIAS_EPISODIO * (N * S * N * (1 + 4 * K) + N * S * K * 4)        # bytes de A, Rk y P de un plan (L máximo)
        e_max = max(1, min(e_max, int(FRAC_MEMORIA_LIBRE * memoria_libre(dev) // (1.6 * por_plan))))
    for q0 in sorted({int(q0s[i]) for i in faltan}):
        pos_q0 = [i for i in faltan if q0s[i] == q0]
        for k in range(0, len(pos_q0), e_max):
            pos = pos_q0[k:k + e_max]
            L, m = Ls[pos[0]], len(pos)
            s_min = max(est.por_dia * q0 - 2, 0)
            if tipo == "b2":
                ev = torch.zeros((m, L, N, N), dtype=torch.float64, device=dev)
                ev_casa = torch.zeros_like(ev)
                for e, i in enumerate(pos):
                    ev[e], ev_casa[e] = valores_esperados(est, market, modelo.tableros(est_np, i, L, S, semillas[i], dev))
                V = calcular_planes_b2(est, ev, ev_casa, [casas[i] for i in pos], q0, s_min=s_min)
            else:
                Ep = _cubeta(m, e_max) if dev.type == "cuda" else m
                Sd = 1 if medio else S                                                  # sorteos que entran a la DP
                tab = dict(A=torch.zeros((Ep, L, N, Sd, N), dtype=torch.int8, device=dev),
                           P=torch.zeros((Ep, L, N, Sd, K), dtype=torch.float32, device=dev),
                           Rk=torch.zeros((Ep, L, K, N, Sd, N), dtype=torch.float32, device=dev), R0=est.R0)
                for e, i in enumerate(pos):
                    t3 = _tableros_del_plan(est, market, modelo.tableros(est_np, i, L, S, semillas[i], dev))
                    tab["A"][e], tab["P"][e], tab["Rk"][e] = _tablero_medio(*t3) if medio else t3
                casas_lote = [casas[i] for i in pos] + [0] * (Ep - m)                   # los planes de relleno se descartan
                V = calcular_planes_b3(est, tab, casas_lote, q0, s_min=s_min)
                del tab
            pos_t = torch.as_tensor(pos, device=dev)
            out[pos_t] = V[:m]
            del V
            if cache is not None:
                nuevos = out[pos_t].cpu()                                               # una sola copia por lote
                for e, i in enumerate(pos):
                    cache.put(claves[i], nuevos[e].clone())
    return out
