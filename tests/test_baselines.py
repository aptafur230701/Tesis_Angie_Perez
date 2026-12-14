"""
test_baselines.py
=================
Baselines (baselines/), todos en lote en el dispositivo:

  · Tabla de B3 (DP): la tabla V vectorizada coincide con una enumeración ingenua (intentos de cotización sobre el
    mismo tablero).
  · UB-IM (DP hacia atrás en lote): coincide con una recursión escalar con las mismas reglas (rechazos,
    revisitas); usa el mercado y no el competidor.
  · B2 y B3 (tablas) dependen de la creencia, no del mundo; UB-IM usa el mundo.
  · En el arnés: todas las políticas respetan la máscara y son deterministas; UB-IM ≥ el margen medio de cada
    política en los escenarios de prueba.
"""


import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pytest

import evaluation as ev
from baselines.dp_relajada import (calcular_tabla, franjas_rechazo, _firma, _sortear_tableros,
                                   PENALIZACION_USD)
from baselines.politicas import ObsLote, calcular_ev_esperado
from baselines.ub_im import solve_ub_im_lote
from config import COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO, DEVICE, MAX_DURATION, UBDP_DT_HORAS, UBDP_SEED
from conftest import accion_al_azar, agente_chico, escenarios_sim, np_
from mercado.market_process import MarketProcess, asegurar_parametros
from config import UBDP_VARIANTES_PRECIO
from pricing import U_NIVELES_ARR
from problem_data import lane_reward, load_matrices
from routing_env import max_pasos, vacio_permitido

N = 10


@pytest.fixture(scope="module")
def sim10(d10, tabla10):
    return ev.evaluar_escenarios_simulados(agente_chico(N), d10.market, tabla10, d10.tm, d10.dist, d10.diesel, N,
                                       d10.avail, d10.p95, M=100, verbose=False)


def _estados(d, B=60, pasos=1, semilla=0):
    """ObsLote de B episodios reales avanzados `pasos` pasos con acciones válidas al azar, con la máscara del
    entorno."""
    env = d.env()
    escenarios = escenarios_sim(d.market, B, semilla=semilla)
    nodos = np.random.default_rng(semilla).integers(0, d.n, size=B)
    masks = env.reset(escenarios, nodos)
    gen = torch.Generator(device=DEVICE).manual_seed(semilla)
    for _ in range(pasos):
        a, o = accion_al_azar(env, gen)
        _, _, masks = env.step(a, o)
    return env, ObsLote.del_entorno(env, masks)


# ─────────────────────────────────────────────────────────────────────────────
# Tabla V de B3
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.lento
def test_b3_tabla_dp_coincide_con_calculo_con_loops():
    """Instancia chica (4 nodos, viajes de 6-10 h, franjas de 15 min, S = 4) donde sí hay revisitas y rechazos.

    La enumeración es la ecuación del docstring de baselines/dp_relajada.py escrita con loops: por cada
    tablero y r rechazos, la mejor de E (la mejor jugada sin carga: casa vacío o reposicionarse ≤ 300 mi)
    y (cotizar j al nivel k, si la lane tiene más de r cargas; si se pierde, lo mismo con r + 1). En casa sin haber salido (H): sin "volver"; sin ninguna jugada, 0 en s = 0 y la penalización
    después."""
    asegurar_parametros()
    n, S, dt = 4, 4, 0.25
    _, _, _, dist, diesel, *_ = load_matrices(n)
    market = MarketProcess(n)
    rng = np.random.default_rng(3)
    T = rng.uniform(6.0, 10.0, size=(n, n))
    np.fill_diagonal(T, 0.0)
    tabla = calcular_tabla(market, T, dist, diesel, S=S, dt=dt, seed=11, device=torch.device("cpu"),
                           max_horas=None)

    tab = _sortear_tableros(market, dist, diesel, S, 11)
    A, D, Rk, P, R0 = tab["A"], tab["D"], tab["Rk"], tab["P"], tab["R0"]
    f = np.floor(T / dt + 1e-9).astype(int)
    smax = int(np.floor(MAX_DURATION / dt + 1e-9))
    tau = franjas_rechazo(dt)
    assert tau == 1
    C = COTIZACIONES_MAX_POR_NODO
    rep = vacio_permitido(dist)
    niveles = range(Rk.shape[-1])
    memo, memo_h = {}, {}
    vuelta = f + f.T
    np.fill_diagonal(vuelta, smax + 1)

    def E_de(d0, h, i, t):
        """La mejor jugada sin carga desde el intermedio i en la franja t."""
        e = float(R0[i, h])
        for j in range(n):
            if rep[i, j] and j not in (i, h) and t + f[i, j] + f[j, h] <= smax:
                e = max(e, float(R0[i, j]) + V(d0, h, j, t + f[i, j]))
        return e

    def V(d0, h, i, s):
        clave = (d0, h, i, s)
        if clave in memo:
            return memo[clave]
        dw = (d0 + int((s * dt) // 14)) % 7
        ts = [min(s + r * tau, smax) for r in range(C + 1)]
        Es = [E_de(d0, h, i, t) for t in ts]
        vals = []
        for m in range(S):
            d = D[dw, i, m]

            def valido(j, t, r):
                if A[dw, i, m, j] <= r:
                    return False
                if t + tau + f[i, h] > smax:                        # si se pierde, no alcanza a volver
                    return False
                if j == h:
                    return True
                return j != i and t + f[i, j] + f[j, h] <= smax

            def G(j, lvl, t):
                cont = 0.0 if j == h else V(d0, h, j, t + f[i, j])
                return float(Rk[dw, d, i, j, lvl]) + cont

            def intento(j, t, respaldo):
                return max(P[dw, i, m, l] * G(j, l, t) + (1 - P[dw, i, m, l]) * respaldo for l in niveles)

            b = Es[C]
            for r in range(C - 1, -1, -1):
                b = max([Es[r]] + [intento(j, ts[r], b) for j in range(n) if valido(j, ts[r], r)])
            vals.append(b)
        memo[clave] = float(np.mean(vals))
        return memo[clave]

    def H(d0, h, s):
        """Valor en casa sin haber salido, en la franja s."""
        clave = (d0, h, s)
        if clave in memo_h:
            return memo_h[clave]
        dw = (d0 + int((s * dt) // 14)) % 7
        ok = lambda j, t: j != h and t + f[h, j] + f[j, h] <= smax

        def sin_carga(t):
            e = -np.inf
            for j in range(n):
                if rep[h, j] and ok(j, t):
                    e = max(e, float(R0[h, j]) + V(d0, h, j, t + f[h, j]))
            return e

        ts = [min(s + r * tau, smax) for r in range(C + 1)]
        Es = [sin_carga(t) for t in ts]
        falla = lambda x: x if np.isfinite(x) else PENALIZACION_USD   # después de perder, sin jugadas: falla
        vals = []
        for m in range(S):
            d = D[dw, h, m]
            G = lambda j, l, t: float(Rk[dw, d, h, j, l]) + V(d0, h, j, t + f[h, j])
            intento = lambda j, t, resp: max(P[dw, h, m, l] * G(j, l, t) + (1 - P[dw, h, m, l]) * resp
                                             for l in niveles)
            mejor = falla(Es[C])
            for r in range(C - 1, -1, -1):
                mejor = max([Es[r]] + [intento(j, ts[r], mejor) for j in range(n)
                                       if A[dw, h, m, j] > r and ok(j, ts[r])])
                if r > 0:
                    mejor = falla(mejor)
            if not np.isfinite(mejor):
                mejor = 0.0 if s == 0 else PENALIZACION_USD        # no sale (s = 0) o falla (después)
            vals.append(mejor)
        memo_h[clave] = float(np.mean(vals))
        return memo_h[clave]

    for d0, h in ((0, 0), (3, 2), (5, 1)):
        assert tabla.ub_dp(h, d0) == pytest.approx(H(d0, h, 0), rel=1e-4, abs=1e-2)
    for d0, h, i, s in ((0, 0, 1, 150), (2, 1, 3, 80), (5, 2, 0, 0), (4, 3, 2, 120), (1, 0, 2, 60), (6, 2, 1, 160)):
        assert float(tabla.V[d0, h, i, s]) == pytest.approx(V(d0, h, i, s), rel=1e-4, abs=1e-2)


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


def test_b2_b3_tablas_dependen_de_la_creencia_no_del_mundo(d10):
    """Con la creencia fija, otro mundo no cambia la tabla de B3 (ni su clave de caché) ni la de B2; cambiar la
    creencia sí. Así el barrido usa una única tabla de B3, la del caso base."""
    mp = d10.market
    mundo0 = (mp.a0, mp.b, mp.gamma)
    T = np.ones((N, N))
    firma = lambda: _firma(mp, T, T, T, 5, UBDP_DT_HORAS, UBDP_SEED)
    P = lambda: _sortear_tableros(mp, d10.dist, d10.diesel, S=5, seed=0)["P"]
    ev_b2 = lambda: calcular_ev_esperado(mp, d10.dist, d10.diesel)
    try:
        mp.fijar_creencia(*mundo0)
        P0, ev0, f0 = P(), ev_b2(), firma()
        mp.a0, mp.b, mp.gamma = 0.5, 2.0, 1.5
        np.testing.assert_array_equal(P(), P0)
        np.testing.assert_array_equal(ev_b2(), ev0)
        assert firma() == f0
        mp.fijar_creencia(0.5, 2.0, 1.5)
        assert not np.allclose(P(), P0) and not np.allclose(ev_b2(), ev0) and firma() != f0
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0

    # Sin creencia fijada, la P por (día, nodo, nivel) de la DP de B3 es prob_ganar con la a del día y la b del mundo.
    tab = _sortear_tableros(mp, d10.dist, d10.diesel, S=5, seed=0)
    for dow in (0, 3):
        for n_d in (0, len(tab["dias"][dow]) - 1):
            d = int(tab["dias"][dow][n_d])
            filas = tab["D"][dow] // UBDP_VARIANTES_PRECIO == n_d                         # (N, S) tableros que sortearon ese día
            assert tab["P"].shape == (7, N, 5, len(U_NIVELES_ARR)) and (d == tab["dias"][dow][n_d])
            assert ((tab["P"][dow][filas] > 0) & (tab["P"][dow][filas] < 1)).all()
    b0 = mp.b
    try:
        mp.b = 2.0 * b0
        otra = _sortear_tableros(mp, d10.dist, d10.diesel, S=5, seed=0)
    finally:
        mp.b = b0
    assert not np.allclose(otra["P"], tab["P"])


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


@pytest.mark.lento
def test_politicas_validas_y_margen_bajo_la_cota_ub_im(d10, tabla10, sim10):
    _politicas_respetan_mascara_y_son_deterministas(d10, tabla10)
    _ub_im_mayor_o_igual_que_el_margen_medio_de_cada_politica(sim10)


def _politicas_respetan_mascara_y_son_deterministas(d10, tabla10):
    ctx = ev.ContextoEval(agente_chico(N), d10.market, tabla10, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95)
    metodos = ev._METODOS
    assert set(metodos) == {"DRL", "B1", "B2", "B3"}
    escenarios = escenarios_sim(d10.market, 24, semilla=9)
    nodos = np.arange(24) % N
    for nombre in metodos + ("DRL-dest+mediana", "DRL-dest+miope", "DRL-dest+dp"):    # las usa validate_pricing
        pol = _Vigilada(ctx.politica(nombre))
        r1 = ev.ejecutar_lote(pol, ctx.env, escenarios, nodos, d10.dist)
        r2 = ev.ejecutar_lote(ctx.politica(nombre), ctx.env, escenarios, nodos, d10.dist)
        assert pol.decisiones > 0
        for a, b in zip(r1, r2):
            assert a["margen"] == b["margen"] and a["ruta"] == b["ruta"] and a["niveles"] == b["niveles"]
    sin_tabla = ev.ContextoEval(None, d10.market, None, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95)
    assert "B3" not in sin_tabla.politicas
    with pytest.raises(ValueError):
        ev.PoliticaDRL(sin_tabla, "dp")


def _ub_im_mayor_o_igual_que_el_margen_medio_de_cada_politica(sim10):
    assert sim10["ub_im"].notna().all()
    medias = sim10.groupby("metodo")[["margen", "ub_im"]].mean()
    assert (medias["margen"] <= medias["ub_im"]).all()
    assert set(sim10["metodo"]) == set(ev._METODOS)
    assert "ub_dp" not in sim10.columns
