"""
baselines/ub_im.py
===================
UB-IM (ver evaluation.py): cota con información del mercado. Es una relajación parcial de información (Brown, Smith
y Sun, 2010): revela de antemano todo el mercado del episodio — las cargas publicadas, los precios por nivel, la
ubicación a de la aceptación de cada día — pero NO la oferta del competidor en cada carga, que es privada. Cada
cotización se gana con P_k = σ(a − b·logit(u_k)), como en el entorno. Resuelve, para MUCHOS escenarios a la vez en el dispositivo
(la GPU en el servidor), el valor esperado de la mejor política adaptativa que conoce ese mercado completo, mediante
una DP hacia atrás. Los demás baselines viven en baselines/politicas.py y baselines/dp_relajada.py.

Ninguna política causal conoce los tableros futuros, así que el valor esperado de toda política (DRL, B1–B3) en un
escenario es ≤ UB-IM de ese escenario. La cota es en valor esperado sobre los competidores: en un escenario concreto, con suerte en
las cotizaciones, una política puede quedar por encima; el promedio sobre muchos escenarios no.
"""

import numpy as np
import torch

from config import DEVICE, UBIM_DT_HORAS, COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO
from pricing import lane_reward_t
from routing_env import max_pasos, vacio_permitido

# ── Constantes de dominio ─────────────────────────────────────────────────────
from config import HORAS_DIA_MERCADO as _HDM   # [sim-corregido]
DAYS_PER_PERIOD = int(_HDM)            # día de mercado:  day_idx = start + int(t // 14)
_NEG = -1e18                     # "sin jugada" (finito: evita inf − inf en las sumas con P = 0)


def solve_ub_im_lote(
    start_nodes, time_matrix, precios, P, loads, distance_arr, diesel_arr, max_d, penalizacion,
    dt=UBIM_DT_HORAS, intentos=COTIZACIONES_MAX_POR_NODO, device=None, bloque: int = 256,
) -> np.ndarray:
    """UB-IM de M escenarios: valor esperado de la mejor política que conoce el mercado completo del episodio (no el
    competidor). DP hacia atrás con estado (nodo, franja, rechazos de la visita), vectorizada sobre los escenarios (en
    bloques de `bloque` escenarios).

    Las jugadas son las del entorno (routing_env.py):
      · cotizar la lane i→j con carga al nivel k: se gana con P_k[i] y el camión viaja a j cobrando
        round(p_k·d − c); si se pierde, se queda en i, el reloj avanza COTIZACION_HORAS y el tablero de la visita
        no cambia. Hasta `intentos` rechazos por visita; lejos de casa solo se cotiza si, al perder, aún se
        puede volver (la máscara del entorno);
      · VACÍO i→j a ≤ REPOSICION_MAX_MILLAS (reposicionamiento), o a casa desde un intermedio a cualquier distancia
        (reward −c). No hay acción de esperar.
    Volver a casa termina con valor 0. Si en casa, al empezar, no hay ninguna jugada, el camión no sale: valor 0
    (env.sin_salida). Si después se queda en casa sin jugadas (perdió las cotizaciones y no puede reposicionarse), el ciclo falla y vale
    `penalizacion`, como en el entorno.

    Relajaciones (cada una solo puede subir el valor, así que sigue siendo cota):
      · los tiempos de viaje se redondean hacia abajo a la franja;
      · el redondeo acumula hasta una franja por arco, así que la llegada real a una visita que la DP pone en la
        franja s puede caer hasta max_pasos franjas después, quizás en el día siguiente: cerca de una frontera de
        día el valor de la visita es el máximo de los valores con el tablero de cada uno de los dos días posibles;
      · tras un rechazo, cualquier lane con carga se puede volver a cotizar (el entorno solo deja recotizarla si le
        quedan cargas: cada una con un competidor independiente);
      · volver a casa desde un intermedio nunca se penaliza por tiempo.

    start_nodes : (M,) casa de cada escenario.
    precios : (M, D, N, N, K) USD/milla de cada nivel en cada día ; P : (M, D, N, K) probabilidad de
        ganar cada nivel en cada origen y día; loads : (M, D, N, N) cargas publicadas. Día 0 = día de salida; los
        días posteriores al último se recortan al último, como el entorno.
    penalizacion : USD de un ciclo fallido (PENALIZACION_USD).
    dt : franja de tiempo en horas; COTIZACION_HORAS debe ser múltiplo de dt.

    Retorna (M,) valores (USD).
    """
    starts = np.asarray(start_nodes, dtype=np.int64)
    M = len(starts)
    dev = torch.device(device) if device else DEVICE
    out = np.empty(M)
    for ini in range(0, M, bloque):
        sl = slice(ini, min(ini + bloque, M))
        out[sl] = _lote(starts[sl], time_matrix, _t(precios, sl, dev), _t(P, sl, dev), _t(loads, sl, dev),
                        distance_arr, diesel_arr, max_d, penalizacion, dt, intentos, dev)
    return out


def _t(x, sl, dev):
    x = x[sl]
    return x.to(dev) if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x), device=dev)


def _lote(starts, time_matrix, precios, P, loads, distance_arr, diesel_arr, max_d, penalizacion, dt, intentos,
          dev) -> np.ndarray:
    T = np.asarray(time_matrix, dtype=float)
    N = T.shape[0]
    Mw = len(starts)
    h = torch.as_tensor(starts, device=dev)
    w = torch.arange(Mw, device=dev)
    jj = torch.arange(N, device=dev)
    f64 = torch.float64

    f_np = np.floor(T / dt + 1e-9).astype(np.int64)                    # franjas de viaje, redondeo hacia abajo
    if f_np[~np.eye(N, dtype=bool)].min() < 1:
        raise ValueError("Hay tiempos de viaje menores a una franja: la recursión no estaría bien fundada. Reduce dt.")
    tau = COTIZACION_HORAS / dt
    if abs(tau - round(tau)) > 1e-6 or round(tau) < 1:
        raise ValueError(f"COTIZACION_HORAS / dt = {tau} no es un entero ≥ 1")
    tau = int(round(tau))
    f = torch.as_tensor(f_np, device=dev)
    smax = int(np.floor(max_d / dt + 1e-9))
    Ns = smax + 1                                                         # la franja Ns es un centinela (−∞)

    precios = precios.to(f64)
    P = P.to(f64)
    D = loads.shape[1]
    dist = torch.as_tensor(np.asarray(distance_arr, dtype=float), device=dev)
    diesel = torch.as_tensor(np.asarray(diesel_arr, dtype=float), device=dev)
    Rk = lane_reward_t(precios, torch.ones_like(precios), dist[None, None, :, :, None],
                       diesel[None, None, :, :, None])                                    # (Mw, D, N, N, K)
    A = loads > 0                                                                          # (Mw, D, N, N)
    R0 = lane_reward_t(torch.zeros_like(dist), torch.zeros_like(dist), dist, diesel)      # (N, N) vacío
    repos = torch.as_tensor(vacio_permitido(np.asarray(distance_arr, dtype=float)), device=dev)
    eye = torch.eye(N, dtype=torch.bool, device=dev)

    es_h = jj[None, :] == h[:, None]                                       # (Mw, N): la fila de casa
    f_h = f[:, h].T                                                        # (Mw, N) f[i, h]
    ret0 = torch.where(es_h, torch.full_like(f_h, _NEG, dtype=f64), R0[:, h].T)   # (Mw, N) volver vacío a casa
    vacio_ok = repos[None] & ~eye[None] & ~es_h[:, None, :]                # (Mw, i, j) reposicionar a j ≠ casa
    destino_ok = ~eye[None] & (~es_h[:, None, :] | ~es_h[:, :, None])      # (Mw, i, j): j ≠ i; de casa no a casa
    pen = torch.tensor(penalizacion, dtype=f64, device=dev)

    def dia_de(franja):
        return min(int(np.floor(franja * dt / DAYS_PER_PERIOD + 1e-9)), D - 1)

    deriva = max_pasos(T, max_d)                                           # franjas que el redondeo puede acumular

    # X[s]: (Mw, N) valor de empezar una visita (llegada) en i en la franja s. La fila de casa (i = h) es el camión
    # que todavía no salió.
    X = torch.full((Ns + 1, Mw, N), _NEG, dtype=f64, device=dev)

    def piso_casa(v):
        """En casa sin jugadas, después de haber tenido alguna: el ciclo falla (penalización)."""
        return torch.where(es_h & (v <= _NEG / 2), pen, v)

    for s in range(smax, -1, -1):
        mejor = None
        for d in sorted({dia_de(s), dia_de(s + deriva)}):
            R_d, A_d, P_d = Rk[:, d], A[:, d], P[:, d]
            B = None
            for r in range(intentos, -1, -1):                              # r = rechazos ya sufridos en la visita
                t = s + r * tau
                if t > smax:                                               # (solo tras rechazos) sin tiempo
                    B = torch.where(es_h, pen, ret0)
                    continue
                sn = (t + f).clamp(max=Ns)                                 # (i, j) franja de llegada
                cont = X[sn, :, jj[None, :].expand(N, N)].permute(2, 0, 1)                 # (Mw, i, j)
                cont = torch.where(es_h[:, None, :], torch.zeros_like(cont), cont)        # llegar a casa: 0
                a_tiempo = (sn[None] + f_h[:, None, :] <= smax) | es_h[:, None, :]
                # Sin carga: volver vacío o reposicionar.
                vac = torch.where(vacio_ok & a_tiempo, R0[None] + cont, torch.full_like(cont, _NEG))
                E = torch.maximum(ret0, vac.amax(dim=2))
                if r == intentos:
                    B = E
                    continue
                # Cotizar: P·(cobro + continuar en j) + (1 − P)·(lo que vale la visita con un rechazo más).
                pierde_ok = es_h | (t + tau + f_h <= smax)                                 # (Mw, i)
                ok = A_d & destino_ok & a_tiempo & pierde_ok[:, :, None]
                fallback = piso_casa(B)
                G = R_d + cont[..., None]                                                  # (Mw, i, j, K)
                Pk = P_d[:, :, None, :]
                q = Pk * G + (1.0 - Pk) * fallback[:, :, None, None]
                q = torch.where(ok[..., None], q, torch.full_like(q, _NEG)).amax(dim=(2, 3))
                B = torch.maximum(E, q)
            mejor = B if mejor is None else torch.maximum(mejor, B)
        X[s] = mejor

    valor = X[0][w, h]
    return torch.where(valor > _NEG / 2, valor, torch.zeros_like(valor)).cpu().numpy()   # no sale: valor 0
