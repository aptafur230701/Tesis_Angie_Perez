"""
baselines/plan_episodio.py
==========================
Plan de B3 con memoria para UNA casa: la misma recursión hacia atrás de `baselines/dp_relajada.py` (`_barrido`) pero sobre
los tableros del pronóstico del mercado de este episodio (uno por rezago) en lugar de los de cada día de la semana.

`PlanEstatico` (lo que no depende del episodio), `calcular_plan` (V[nodo, franja] de una casa), `rezago_del_plan` (qué fila
de tableros lee cada día desde la salida), `tab_del_pronostico` (los tableros sorteados del pronóstico en el formato de la DP) y
`plan_de_episodio` (todo junto: del estado de mercado de hoy al plan de una casa).
"""

import hashlib
from typing import Callable

import numpy as np
import torch

from config import COTIZACIONES_MAX_POR_NODO, MARKET_DIAS_EPISODIO, MAX_DURATION, UBDP_DT_HORAS
from baselines import dp_relajada as dpr
from pricing import U_NIVELES_ARR, lane_reward_t, precios_niveles_t, prob_ganar
from routing_env import vacio_permitido
from problem_data import lane_reward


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
        self.N, self.dt, self.device, self.dist, self.diesel = N, dt, dev, dist, diesel
        self.smax = int(np.floor(MAX_DURATION / dt + 1e-9))
        self.Ns = self.smax + 1
        self.tau = dpr.franjas_rechazo(dt)
        self.por_dia = int(round(dpr._DIA_HORAS / dt))               # franjas por día de mercado
        self.f = torch.from_numpy(f_np).to(dev)
        eye = torch.eye(N, dtype=torch.bool, device=dev)
        self.ok_est = (~eye)[None, :, :] & (~eye)[:, None, :]       # (H, I, J): j ≠ i y j ≠ h
        self.base = self.f[None, :, :] + self.f.T[:, None, :]        # (H, I, J) = f_ij + f_jh
        rep = torch.from_numpy(vacio_permitido(dist)).to(dev)
        self.ok_rep = rep[None] & self.ok_est
        self.R0 = torch.as_tensor(lane_reward(np.zeros_like(dist), 0, dist, diesel).astype(np.float32)).to(dev)
        self.nucleo = dpr._Nucleo(dev)


def rezago_del_plan(q0: int, L: int) -> Callable[[int], int]:
    """`dia_tab(q)`: la fila de tableros del día q desde la salida cuando hoy es el día q0 y hay L tableros (el 0 es hoy):
    antes de hoy y después del último, el más cercano. Siempre en [0, L − 1]."""
    return lambda q: min(max(int(q) - q0, 0), L - 1)


def calcular_plan(est: PlanEstatico, tab: dict, casa: int, dia_tab: Callable[[int], int]) -> torch.Tensor:
    """`V[nodo, franja]` (N, Ns) float32 de la casa `casa` con una sola salida (d0 = 0).

    `tab`: `A (L,N,S,N) int8`, `D (L,N,S) int64`, `Rk (L,Dmax,N,N,K) float32`, `P (L,N,S,K) float32` y `R0 (N,N)`, en el
    dispositivo de `est`, como los de `_sortear_tableros` con L = 7. `dia_tab(q)` dice qué fila de `tab` lee el día q desde la
    salida. Fija las globales `_R0`, `_R0_T`, `_BASE` del módulo de la DP con las filas de esta casa."""
    dev, h = est.device, int(casa)
    casas = torch.tensor([h], device=dev)
    dpr._R0[0], dpr._R0_T[0], dpr._BASE[0] = tab["R0"], tab["R0"].T.contiguous()[h:h + 1], est.base[h:h + 1]
    V = torch.zeros(1, 1, est.N, est.Ns, device=dev)
    reloj = dpr._Reloj(total=est.Ns, max_horas=None)
    dpr._barrido(V, tab, est.f, est.ok_est[h:h + 1], est.base[h:h + 1], est.smax, est.dt, est.tau, reloj, est.ok_rep[h:h + 1],
                 est.nucleo, casas=casas, dia_tab=lambda d0, q: dia_tab(q), d0s=[0])
    return V[0, 0]


def tab_del_pronostico(tab_pron, market, distance_arr, diesel_arr, device) -> dict:
    """Los tableros sorteados del pronóstico (`TablerosPronostico`, L rezagos × S sorteos) en el formato de `calcular_plan`, con
    L = `tab_pron.loads.shape[0]`: `A (L,N,S,N) int8` (cargas cotizables, `min(cargas, COTIZACIONES_MAX_POR_NODO)`), `D (L,N,S)`
    (el sorteo m usa los precios del sorteo m en todos los orígenes: `D[l, i, m] = m`), `Rk (L,S,N,N,K)` (lane_reward cobrando el
    nivel k con carga) y `P (L,N,S,K)` (P_k de ganar con el LTR sorteado del origen y la aceptación CREÍDA del mercado), `R0 (N,N)`."""
    dev = torch.device(device)
    L, S, N = tab_pron.loads.shape[:3]
    A = torch.as_tensor(np.minimum(tab_pron.loads, COTIZACIONES_MAX_POR_NODO).astype(np.int8)).permute(0, 2, 1, 3).contiguous().to(dev)
    D = torch.arange(S, dtype=torch.int64, device=dev)[None, None, :].expand(L, N, S).contiguous()
    dist = torch.as_tensor(np.asarray(distance_arr, dtype=np.float64), device=dev)[..., None]
    diesel = torch.as_tensor(np.asarray(diesel_arr, dtype=np.float64), device=dev)[..., None]
    u_niv = torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64, device=dev)
    precios = precios_niveles_t(torch.as_tensor(tab_pron.cuant, dtype=torch.float64, device=dev), u_niv)          # (L, S, N, N, K)
    Rk = lane_reward_t(precios, torch.ones_like(precios), dist, diesel).float()
    a = market.ubicacion(tab_pron.ltr)                                                                  # (L, S, N)
    P = prob_ganar(U_NIVELES_ARR, a[..., None], market.b_creida)                                         # (L, S, N, K)
    P = torch.as_tensor(P.astype(np.float32)).permute(0, 2, 1, 3).contiguous().to(dev)
    R0 = torch.as_tensor(lane_reward(np.zeros_like(np.asarray(distance_arr, dtype=float)), 0, np.asarray(distance_arr, dtype=float),
                                     np.asarray(diesel_arr, dtype=float)).astype(np.float32)).to(dev)
    return dict(A=A, D=D, Rk=Rk, P=P, R0=R0)


def plan_de_episodio(modelo, est: PlanEstatico, market, estado, fila: int, casa: int, S: int, semilla_base: int) -> torch.Tensor:
    """`V[nodo, franja]` (N, Ns) float32 de la casa `casa`: la DP sobre los tableros que el pronóstico espera desde el estado de
    mercado de hoy (`estado`, fila `fila`). Hoy es el día `q0 = estado.dia[fila]` desde la salida y quedan `L = MARKET_DIAS_EPISODIO − q0`
    tableros (el 0, hoy, exactamente el observado). El sorteo depende solo de (semilla_base, q0, casa, las cargas de hoy): el mismo
    estado da el mismo plan en cualquier fila o tamaño de lote. Calcula todas las franjas (las anteriores a hoy no se leen)."""
    q0 = int(estado.dia[fila])
    L = max(MARKET_DIAS_EPISODIO - q0, 1)
    huella = int.from_bytes(hashlib.sha1(np.ascontiguousarray(estado.cargas[fila].cpu().numpy()).tobytes()).digest()[:8], "little")
    semilla = int(np.random.SeedSequence([int(semilla_base), q0, int(casa), huella]).generate_state(1)[0])
    tab_pron = modelo.tableros(estado, fila, L, S, semilla)
    tab = tab_del_pronostico(tab_pron, market, est.dist, est.diesel, est.device)
    return calcular_plan(est, tab, casa, dia_tab=rezago_del_plan(q0, L))
