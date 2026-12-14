"""
test_baselines.py
=================
Baselines (baselines/), todos en lote en el dispositivo:

  · UB-IM (DP hacia atrás en lote): coincide con una recursión escalar con las mismas reglas (rechazos, revisitas); usa el mercado y
    no el competidor.
  · En el arnés con días reales ("datos"): corren el DRL, B1 y la cota (B2 y B3 planifican con el pronóstico del generador y se
    prueban en test_b2_b3_memoria.py); las políticas respetan la máscara y son deterministas; UB-IM ≥ el margen medio de cada una.
"""


import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pytest

import evaluation as ev
from baselines.ub_im import solve_ub_im_lote
from config import COTIZACION_HORAS, PENALIZACION_USD
from conftest import agente_chico, escenarios_sim, np_
from mercado.market_process import MarketProcess, asegurar_parametros
from problem_data import lane_reward, load_matrices
from routing_env import max_pasos, vacio_permitido

N = 10


# ─────────────────────────────────────────────────────────────────────────────
# UB-IM (información del mercado) contra una recursión escalar
# ─────────────────────────────────────────────────────────────────────────────

def _ub_im_escalar(h, loads, precios, P, T, dist, diesel, max_d, dt, intentos, pen=PENALIZACION_USD):
    """UB-IM de un escenario con una recursión escalar memoizada, escrita aparte de solve_ub_im_lote con las mismas reglas
    y la misma discretización: franjas de dt con tiempos redondeados hacia abajo; una visita (llegada)
    a i en la franja s vale el máximo, sobre los días floor(s·dt/14) y floor((s + max_pasos)·dt/14), del valor con el
    tablero de ese día. En la visita, tras r rechazos (reloj s + r·τ): volver vacío a casa (desde un intermedio),
    reposicionarse vacío (≤ 300 mi) o cotizar la lane i→j con carga a un nivel k:
    P_k·(reward + continuar) + (1 − P_k)·(la visita con un rechazo más). En casa sin jugadas tras haber tenido
    alguna: penalización; sin ninguna al empezar: 0."""
    import functools
    import sys
    sys.setrecursionlimit(100000)
    n, D = T.shape[0], loads.shape[0]
    f = np.floor(T / dt + 1e-9).astype(int)
    smax = int(np.floor(max_d / dt + 1e-9))
    tau = int(round(COTIZACION_HORAS / dt))
    deriva = max_pasos(T, max_d)
    rep = vacio_permitido(dist)
    r0 = lane_reward(np.zeros_like(dist), 0, dist, diesel)
    rk = np.stack([[lane_reward(precios[d, i].T, 1, dist[i], diesel[i]).T for i in range(n)] for d in range(D)])
    dia = lambda s: min(int(np.floor(s * dt / 14 + 1e-9)), D - 1)
    NEG = -np.inf

    @functools.lru_cache(maxsize=None)
    def visita(i, s, en_casa):
        return max(B(i, s, en_casa, d, 0) for d in {dia(s), dia(s + deriva)})

    @functools.lru_cache(maxsize=None)
    def B(i, s, en_casa, d, r):
        t = s + r * tau
        if t > smax:
            return pen if en_casa else r0[i, h]
        E = NEG if en_casa else r0[i, h]
        for j in range(n):
            if j not in (i, h) and rep[i, j] and t + f[i, j] + f[j, h] <= smax:
                E = max(E, r0[i, j] + visita(j, t + f[i, j], False))
        if r == intentos:
            return E
        fb = B(i, s, en_casa, d, r + 1)
        fb = pen if (en_casa and fb == NEG) else fb
        q = NEG
        if en_casa or t + tau + f[i, h] <= smax:
            for j in range(n):
                if j == i or (en_casa and j == h) or loads[d, i, j] <= 0:
                    continue
                if j == h:
                    cont = 0.0
                elif t + f[i, j] + f[j, h] <= smax:
                    cont = visita(j, t + f[i, j], False)
                else:
                    continue
                for kk in range(P.shape[-1]):
                    q = max(q, P[d, i, kk] * (rk[d, i, j, kk] + cont) + (1 - P[d, i, kk]) * fb)
        return max(E, q)

    v = visita(h, 0, True)
    return 0.0 if v == NEG else v


@pytest.fixture(scope="module")
def escenario_chico():
    """6 nodos con viajes cortos (6-12 h: caben varias revisitas) y un escenario simulado por casa (loads, precios y P
    de evaluation.escenarios_ub_im)."""
    asegurar_parametros()
    n = 6
    _, _, _, dist, diesel, *_ = load_matrices(n)
    T = np.random.default_rng(5).uniform(6.0, 12.0, size=(n, n))
    np.fill_diagonal(T, 0.0)
    market = MarketProcess(n)
    escenarios = escenarios_sim(market, n, semilla=11)
    loads, precios, P = (np_(x) for x in ev.escenarios_ub_im(market, escenarios))
    return dict(n=n, T=T, dist=dist, diesel=diesel, loads=loads, precios=precios, P=P, casas=np.arange(n))


@pytest.mark.lento
def test_ub_im_coincide_con_calculo_con_loops(escenario_chico):
    m = escenario_chico
    max_d = 40.0
    v = solve_ub_im_lote(m["casas"], m["T"], m["precios"], m["P"], m["loads"], m["dist"], m["diesel"], max_d,
                         PENALIZACION_USD, dt=0.25, intentos=2)
    for w, h in enumerate(m["casas"]):
        esperado = _ub_im_escalar(h, m["loads"][w], m["precios"][w], m["P"][w], m["T"], m["dist"], m["diesel"],
                                  max_d, 0.25, intentos=2)
        assert v[w] == pytest.approx(esperado, abs=1e-6), (w, h)


# ─────────────────────────────────────────────────────────────────────────────
# En el arnés
# ─────────────────────────────────────────────────────────────────────────────

class _Vigilada:
    """Una política del arnés que verifica que cada (destino, opción) esté entre las opciones válidas."""

    def __init__(self, p):
        self.p, self.nombre, self.precio = p, p.nombre, getattr(p, "precio", None)
        self.decisiones = 0

    def decidir(self, env, masks, activo):
        a, o = self.p.decidir(env, masks, activo)
        ok = env.opciones_validas[torch.arange(env.B, device=env.device), a, o]
        assert bool(ok[activo].all()), f"{self.nombre}: decisión fuera de la máscara"
        self.decisiones += int(activo.sum())
        return a, o


def test_con_dias_reales_corren_el_drl_y_b1_y_ningun_metodo_supera_la_cota(d10):
    ctx = ev.ContextoEval(agente_chico(N), d10.market, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95)
    assert set(ctx.politicas) == {"B1"}                  # sin el banco del generador no hay pronóstico: B2 y B3 no corren
    with pytest.raises(ValueError):
        ev.PoliticaDRL(ctx, "dp")                        # el precio del plan de B3 necesita a B3
    escenarios = escenarios_sim(d10.market, 24, semilla=9)
    nodos = np.arange(24) % N
    for nombre in ("DRL", "B1", "DRL-dest+mediana", "DRL-dest+miope"):
        pol = _Vigilada(ctx.politica(nombre))
        r1 = ev.ejecutar_lote(pol, ctx.env, escenarios, nodos, d10.dist)
        r2 = ev.ejecutar_lote(ctx.politica(nombre), ctx.env, escenarios, nodos, d10.dist)
        assert pol.decisiones > 0
        for a, b in zip(r1, r2):
            assert a["margen"] == b["margen"] and a["ruta"] == b["ruta"] and a["niveles"] == b["niveles"]
    sim = ev.evaluar_escenarios_simulados(agente_chico(N), d10.market, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95,
                                          M=40, verbose=False)
    assert set(sim["metodo"]) == {"DRL", "B1"} and sim["ub_im"].notna().all()
    medias = sim.groupby("metodo")[["margen", "ub_im"]].mean()
    assert (medias["margen"] <= medias["ub_im"]).all()
    assert "ub_dp" not in sim.columns
