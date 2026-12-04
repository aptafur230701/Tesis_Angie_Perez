"""
test_baselines.py
=================
Baselines (baselines/), todos en lote en el dispositivo:

  · Tabla de B3 (DP): la tabla V vectorizada coincide con una enumeración ingenua (intentos de cotización sobre el
    mismo tablero).
  · UB-IM (DP hacia atrás en lote): coincide con una recursión escalar con las mismas reglas (rechazos,
    revisitas); usa el mercado y no el competidor.
  · B1 desempata por el índice menor.
  · Reglas de precio: en la vuelta a casa perder es volver vacío.
  · En el arnés: todas las políticas respetan la máscara y son deterministas; UB-IM ≥ el margen medio de cada
    política en los escenarios de prueba.
  · Estadística (Holm, comparación pareada, notas).
"""

from dataclasses import replace
from types import SimpleNamespace

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pandas as pd
import pytest

import evaluation as ev
import stats_analysis as st
from baselines import dp_relajada as dpr
from baselines.dp_relajada import (calcular_tabla, franjas_rechazo, _firma, _sortear_tableros,
                                   PENALIZACION_USD)
from baselines.politicas import (ObsLote, PoliticaB1, _Estatico,
                                 calcular_ev_esperado, cotizar_regla, valor_inmediato)
from baselines.ub_im import solve_ub_im_lote
from config import (COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO, DEVICE, MAX_DURATION, MARKET_SEED_EVAL,
                    MARKET_SEED_TRAIN, TRAIN_DAYS, ACEPTACION_A0, ACEPTACION_B, UBDP_DT_HORAS, UBDP_SEED)
from conftest import accion_al_azar, agente_chico, escenarios_sim
from mercado.market_process import MarketProcess, asegurar_parametros
from config import UBDP_VARIANTES_PRECIO
from pricing import N_NIVELES, U_NIVELES_ARR, lane_cost_row, nivel_regla, prob_ganar, ubicacion_aceptacion, precios_niveles
from problem_data import lane_reward, load_matrices
from routing_env import OPCION_VACIO, max_pasos, vacio_permitido

N = 10


def np_(x):
    return x.detach().cpu().numpy()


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


def _obs(nodo, casa, n, precios, opciones, a=ACEPTACION_A0, b=ACEPTACION_B, tiempo=0.0, intentos=None, dow0=0):
    """ObsLote sintética de una fila."""
    t = lambda x, **kw: torch.as_tensor(x, device=DEVICE, **kw)
    opciones = np.asarray(opciones, dtype=bool)
    return ObsLote(
        nodo=t([nodo]), casa=t([casa]), tiempo=t([tiempo], dtype=torch.float64),
        mascara=t(opciones.any(-1)[None]),
        precios=t(np.asarray(precios, dtype=float)[None]), a=t([a], dtype=torch.float64),
        b=torch.tensor(b, dtype=torch.float64, device=DEVICE), opciones=t(opciones[None]),
        dow0=t([dow0]),
        n_rech=t([0]), intentos=t((np.ones(n, dtype=np.int64) if intentos is None else np.asarray(intentos))[None]),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tabla V de B3
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.lento
def test_tabla_dp_coincide_con_enumeracion_ingenua_de_los_intentos():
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


def test_la_tabla_de_b3_se_calcula_en_cualquier_tamano_y_sin_tope(tmp_path, monkeypatch):
    n, pedidos = 194, []

    def falsa(market, *args, **kw):
        pedidos.append(args[6])                                                  # max_horas
        return dpr.TablaDP(np.zeros((2, 2)), *(np.zeros(1) for _ in range(3)))

    monkeypatch.setattr(dpr, "calcular_tabla", falsa)
    monkeypatch.setattr(dpr, "_firma", lambda *a: "f")
    market, ruta = SimpleNamespace(num_nodes=n), str(tmp_path / "t.npz")
    assert not dpr.tabla_vigente(market, None, None, None, path=ruta)
    assert dpr.cargar_o_calcular_tabla(market, np.zeros((2, 2)), None, None, path=ruta, verbose=False) is not None
    assert pedidos == [None]


def test_sin_memoria_la_tabla_de_b3_no_queda_vetada(tmp_path, monkeypatch):
    """Quedarse sin memoria deja sin B3 esa corrida, pero la siguiente (otra GPU) lo vuelve a intentar."""
    def sin_memoria(*a, **kw):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(dpr, "calcular_tabla", sin_memoria)
    monkeypatch.setattr(dpr, "_firma", lambda *a: "f")
    market, ruta = SimpleNamespace(num_nodes=194), str(tmp_path / "t.npz")
    assert dpr.cargar_o_calcular_tabla(market, None, None, None, path=ruta, verbose=False) is None
    assert not list(tmp_path.iterdir())
    assert not dpr.tabla_vigente(market, None, None, None, path=ruta)


def test_la_memoria_libre_cuenta_la_del_driver_y_la_del_cache_de_pytorch(monkeypatch):
    assert dpr.memoria_libre(torch.device("cpu")) is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (10_000, 16_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 3_000)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 1_000)
    assert dpr.memoria_libre(torch.device("cuda:0")) == 12_000


def test_el_bloque_de_casas_de_b3_sale_de_la_memoria_libre():
    por_casa = 5 * 100 * 5000 * 100 * 4                          # 1 GB a 100 nodos con S = 5000
    assert dpr._h_chunk(100, 5000, libre=16 * por_casa) == int(16 * dpr.FRAC_MEMORIA_LIBRE)
    assert dpr._h_chunk(100, 5000, libre=48 * por_casa) == int(48 * dpr.FRAC_MEMORIA_LIBRE)
    assert dpr._h_chunk(100, 5000, libre=1000 * por_casa) == 100                # nunca más que N
    assert dpr._h_chunk(100, 5000, libre=0) == 1
    assert dpr._h_chunk(100, 5000, libre=None) == 1                             # en CPU: presupuesto fijo


@pytest.mark.lento
def test_la_tabla_de_b3_parte_el_bloque_de_casas_si_no_cabe(monkeypatch):
    asegurar_parametros()
    n = 4
    _, _, _, dist, diesel, *_ = load_matrices(n)
    market = MarketProcess(n)
    monkeypatch.setattr(dpr, "MAX_DURATION", 10.0)               # horizonte corto: el costo crece con las franjas
    T = np.random.default_rng(3).uniform(2.0, 3.0, size=(n, n))
    np.fill_diagonal(T, 0.0)
    calcular = lambda: calcular_tabla(market, T, dist, diesel, S=2, seed=11, device=torch.device("cpu"),
                                      max_horas=None)
    entera = calcular()
    assert not np.allclose(entera.V[:, :2], entera.V[:, 2:])     # los dos bloques difieren: cruzarlos se notaría
    original, vistos = dpr._max_jugadas, []

    def con_poca_memoria(*args):
        casas = args[4].shape[0]                                 # C (bloque, I, 1, J)
        if casas > 2:
            raise RuntimeError("CUDA out of memory")
        vistos.append(casas)
        return original(*args)

    monkeypatch.setattr(dpr, "_max_jugadas", con_poca_memoria)
    partida = calcular()
    assert 2 in vistos                                           # la tabla se armó en dos bloques de 2 casas
    np.testing.assert_allclose(partida.V, entera.V, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(partida.V0, entera.V0, rtol=1e-6, atol=1e-3)


def test_sin_memoria_el_nucleo_de_la_dp_no_deja_de_compilar(monkeypatch):
    def compilada(*args):
        raise RuntimeError("CUDA out of memory")

    nucleo = dpr._Nucleo(torch.device("cpu"))
    nucleo.f = compilada
    monkeypatch.setattr(dpr, "_max_jugadas", lambda *a: torch.zeros(1))
    with pytest.raises(RuntimeError, match="out of memory"):
        nucleo(*(torch.zeros(1) for _ in range(7)), 0, torch.zeros(1))
    assert nucleo.f is compilada


def test_el_bloque_de_ub_im_sale_de_la_memoria_libre():
    assert ev.bloque_ub_im(20, 6, device="cpu") == 256
    chica, grande = (ev.bloque_ub_im(20, 6, libre=g * 2**30) for g in (16, 48))
    assert chica > 1000                                          # a 20 nodos caben los 1000 escenarios de una vez
    assert grande == pytest.approx(3 * chica, rel=0.01)
    assert 1 <= ev.bloque_ub_im(194, 6, libre=16 * 2**30) < 256  # a 194 nodos el bloque baja para caber en 16 GiB
    assert ev.bloque_ub_im(194, 6, libre=0) == 1


def test_ub_im_parte_el_bloque_si_no_cabe_en_memoria(monkeypatch):
    bloques = []

    def resolver(casas, *args, **kw):
        if len(casas) > 3:
            raise RuntimeError("CUDA out of memory")
        bloques.append(len(casas))
        return np.asarray(casas, dtype=float)

    esc = SimpleNamespace(B=10, loads=torch.zeros(10), tomar=lambda idx: idx)
    monkeypatch.setattr(ev, "solve_ub_im_lote", resolver)
    monkeypatch.setattr(ev, "escenarios_ub_im", lambda m, e: (None, None, None))
    v = ev.ub_im(None, esc, np.zeros((2, 2)), None, None, np.arange(10), bloque=8)
    np.testing.assert_array_equal(v, np.arange(10))
    assert max(bloques) <= 3 and sum(bloques) == 10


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
def test_ub_im_coincide_con_la_recursion_escalar(escenario_chico):
    m = escenario_chico
    max_d = 40.0
    v = solve_ub_im_lote(m["casas"], m["T"], m["precios"], m["P"], m["loads"], m["dist"], m["diesel"], max_d,
                         PENALIZACION_USD, dt=0.25, intentos=2)
    for w, h in enumerate(m["casas"]):
        esperado = _ub_im_escalar(h, m["loads"][w], m["precios"][w], m["P"][w], m["T"], m["dist"], m["diesel"],
                                  max_d, 0.25, intentos=2)
        assert v[w] == pytest.approx(esperado, abs=1e-6), (w, h)


def test_las_tablas_de_las_politicas_usan_la_creencia(d10):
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


def test_las_politicas_observan_la_creencia_y_ub_im_usa_el_mundo(d10):
    """La miope y B1–B3 leen `ObsLote`, que trae la creencia; UB-IM es una cota del proceso verdadero."""
    mp = d10.market
    mundo0 = (mp.a0, mp.b, mp.gamma)
    escenarios = escenarios_sim(mp, 6, semilla=3)
    try:
        mp.fijar_creencia(*mundo0)
        mp.a0, mp.b = 0.5, 2.0
        env = d10.env()
        obs = ObsLote.del_entorno(env, env.reset(escenarios, np.arange(6) % N))
        tab = mp.tensores(DEVICE)
        assert torch.equal(obs.a, env.ubicacion) and float(obs.b) == mundo0[1]
        assert not torch.allclose(obs.a, env.ubicacion_real)
        P = np_(ev.escenarios_ub_im(mp, escenarios)[2])
        a = ubicacion_aceptacion(np_(escenarios.ltr[0, 0]), mp.ltr_ref, 0.5, mp.gamma)
        np.testing.assert_allclose(P[0, 0], prob_ganar(U_NIVELES_ARR[None, :], a[:, None], 2.0))
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0

    # Los precios de UB-IM son los de cada nivel y P la del origen ese día; el competidor no entra.
    loads, precios, P = (np_(x) for x in ev.escenarios_ub_im(mp, escenarios))
    tab = mp.tensores(DEVICE)
    for b in range(6):
        for d in (0, 3):
            dia = min(int(escenarios.dia0[b]) + d, escenarios.dia_max)
            np.testing.assert_array_equal(loads[b, d], np_(escenarios.loads[b, d]))
            np.testing.assert_allclose(precios[b, d], precios_niveles(np_(escenarios.cuant[b, d]).astype(np.float64)), rtol=1e-6)
            a = ubicacion_aceptacion(np_(escenarios.ltr[b, d]), mp.ltr_ref, mp.a0, mp.gamma)
            np.testing.assert_allclose(P[b, d], prob_ganar(U_NIVELES_ARR[None, :], a[:, None], float(tab["b"])))
    otro = replace(escenarios, clave=escenarios.clave + 1)                                 # otros competidores
    for x, y in zip(ev.escenarios_ub_im(mp, escenarios), ev.escenarios_ub_im(mp, otro)):
        assert torch.equal(x, y)


# ─────────────────────────────────────────────────────────────────────────────
# B1, B2, B3
# ─────────────────────────────────────────────────────────────────────────────

def test_b1_es_el_mejor_valor_inmediato_y_desempata_por_indice_menor(d10):
    env, obs = _estados(d10, semilla=1)
    pol = PoliticaB1(d10.T, d10.dist, d10.diesel)
    a, o = pol.decidir(obs)
    v = np_(valor_inmediato(obs, pol._est(DEVICE)))
    mask = np_(obs.mascara)
    for b in range(obs.B):
        if mask[b].any():
            esperado = np.flatnonzero(mask[b])[np.argmax(v[b][mask[b]])]
            assert int(a[b]) == esperado
            assert np_(obs.opciones)[b, int(a[b]), int(o[b])]
    # todo empata (sin cargas, costos iguales): el índice menor
    n = 4
    op = np.zeros((n, N_NIVELES + 1), dtype=bool)
    op[[2, 3], OPCION_VACIO] = True
    plano = PoliticaB1(np.full((n, n), 10.0) - 10.0 * np.eye(n), np.ones((n, n)), np.ones((n, n)))
    a, o = plano.decidir(_obs(0, 0, n, np.ones((n, N_NIVELES)), op, intentos=np.zeros(n)))
    assert int(a[0]) == 2 and int(o[0]) == OPCION_VACIO


def test_precio_de_la_vuelta_cuenta_volver_vacio():
    """En la vuelta a casa todas las reglas maximizan el ingreso esperado P·p (el costo se paga igual); en los
    demás tramos cada regla usa su nivel."""
    n = 3
    T, dist, diesel = np.full((n, n), 10.0) - 10.0 * np.eye(n), np.full((n, n), 500.0), np.full((n, n), 2.5)
    est = _Estatico(T, dist, diesel, DEVICE)
    precios = np.full((n, 1), 2.0) * (0.7 + 0.6 * U_NIVELES_ARR)
    op = np.zeros((n, N_NIVELES + 1), dtype=bool)
    op[[0, 2], :N_NIVELES] = True
    op[0, OPCION_VACIO] = True                                     # desde el intermedio 1 se puede volver vacío a 0
    obs = _obs(1, 0, n, precios, op)
    costo = float(lane_cost_row(dist[1, 0], diesel[1, 0]))
    P = prob_ganar(U_NIVELES_ARR, ACEPTACION_A0, ACEPTACION_B)
    for regla in ("mediana", "miope"):
        assert int(cotizar_regla(obs, torch.tensor([0], device=DEVICE), est, regla)[0]) == int(np.argmax(P * precios[0]))
        assert int(cotizar_regla(obs, torch.tensor([2], device=DEVICE), est, regla)[0]) == \
            int(nivel_regla(regla, precios[2], 500.0, costo, ACEPTACION_A0, ACEPTACION_B))
    v = np_(valor_inmediato(obs, est, cierre=True))[0]                                 # B2
    assert v[0] == pytest.approx(float((P * precios[0] * 500.0).max() - costo))
    v1 = np_(valor_inmediato(obs, est))[0]                                              # B1: contra no moverse
    assert v1[0] == pytest.approx(float((P * (precios[0] * 500.0 - costo)).max()))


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
def test_politicas_respetan_mascara_y_son_deterministas(d10, tabla10):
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


@pytest.mark.lento
def test_ub_im_mayor_o_igual_que_el_margen_medio_de_cada_politica(sim10):
    assert sim10["ub_im"].notna().all()
    medias = sim10.groupby("metodo")[["margen", "ub_im"]].mean()
    assert (medias["margen"] <= medias["ub_im"]).all()
    assert set(sim10["metodo"]) == set(ev._METODOS)
    assert "ub_dp" not in sim10.columns


def test_diseno_de_escenarios_balanceado_y_conjuntos_disjuntos(d10):
    n, M, mp = N, 100, d10.market
    dis = ev.disenar_escenarios(n, M, mp)
    cn, cd = np.bincount(dis["nodo"], minlength=n), np.bincount(dis["dow"], minlength=7)
    assert cn.min() >= M // n and cn.max() <= -(-M // n) and cd.min() >= M // 7 and cd.max() <= -(-M // 7)
    assert (mp.dia_semana(dis["start_day"]) == dis["dow"]).all()
    ini, fin = mp.periodo("test")                                       # los escenarios de evaluación salen en octubre
    assert (dis["start_day"] >= ini).all() and (dis["start_day"] <= fin - ev.MARKET_DIAS_EPISODIO).all()
    assert dis["dia_max"] == fin - 1 and ini >= TRAIN_DAYS
    otra = ev.disenar_escenarios(n, M, mp)
    assert all(np.array_equal(dis[k], otra[k]) for k in dis)
    assert len(set(zip(dis["nodo"], dis["dow"]))) > n                  # el día no queda atado al nodo
    assert MARKET_SEED_EVAL != MARKET_SEED_TRAIN
    a = ev.escenarios_eval(mp, dis["start_day"], dis["dia_max"], MARKET_SEED_EVAL)
    c = ev.escenarios_eval(mp, dis["start_day"], dis["dia_max"], MARKET_SEED_EVAL)
    assert torch.equal(a.clave, c.clave) and torch.equal(a.loads, c.loads)


# ─────────────────────────────────────────────────────────────────────────────
# Estadística
# ─────────────────────────────────────────────────────────────────────────────

def test_holm_y_comparacion_pareada():
    p = np.array([0.01, 0.04, 0.03])
    assert st.holm(p) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    base = rng.normal(1000, 100, size=60)
    filas = []
    for i, b in enumerate(base):
        filas.append(dict(modo="simulado", escenario=i, metodo="DRL", margen=b + 50 + rng.normal(0, 20)))
        filas.append(dict(modo="simulado", escenario=i, metodo="B1", margen=b))
        filas.append(dict(modo="simulado", escenario=i, metodo="B3", margen=b + 100))
        filas.append(dict(modo="simulado", escenario=i, metodo="B2", margen=b + 20))
    df = pd.DataFrame(filas)
    tabla = st.comparar_con_baselines(df, B=2000)
    assert set(tabla["comparacion"]) == {"DRL − B1", "DRL − B2", "DRL − B3"}
    assert len(tabla) == 3
    assert set(tabla.loc[tabla["familia"] == "ruteo", "comparacion"]) == {"DRL − B1", "DRL − B2", "DRL − B3"}
    fila = tabla[tabla["comparacion"] == "DRL − B1"].iloc[0]
    assert fila["ic95_inf"] < fila["dif_media_usd"] < fila["ic95_sup"]
    assert fila["p_una_cola"] < 0.001 and fila["p_holm"] >= fila["p_una_cola"]
    assert tabla[tabla["comparacion"] == "DRL − B3"]["dif_media_usd"].max() < 0       # B3 le gana
    pd.testing.assert_frame_equal(tabla, st.comparar_con_baselines(df, B=2000))        # semilla fija

def test_resumen_con_ub_im_como_unica_cota():
    filas = []
    for i in range(10):
        for metodo, m in (("DRL", 50.0), ("B3", 60.0)):
            filas.append(dict(modo="simulado", escenario=i, metodo=metodo, margen=m, violacion=False,
                              frac_millas_cargadas=1.0, millas_totales=500.0, millas_cargadas=500.0, n_cargas=2,
                              duracion=50.0, ms_decision=1.0, ruta=[0, 1, 0], n_cotizaciones=3, n_ganadas=2,
                              horas_rechazo=0.25, niveles=[1, 4, 2],
                              n_bajo_be=1, ub_im=100.0))
    df = pd.DataFrame(filas)
    res = ev.resumen_metodos(df)
    assert res["nota"].isna().all()
    # El gap es contra UB-IM; la cota aparece como fila separada.
    b3 = res[res["metodo"] == "B3"].iloc[0]
    assert b3["gap_ub_im_pct"] == pytest.approx((100 - 60) / 100 * 100)
    assert "gap_ub_dp_pct" not in res.columns
    assert "UB-IM" in set(res["metodo"]) and not {"UB-DP", "UB-PI"} & set(res["metodo"])
    # IC bootstrap de la media: contiene la media y es reproducible (semilla fija).
    f = res[res["metodo"] == "B3"].iloc[0]
    assert f["margen_ic95_low"] <= f["margen_medio"] <= f["margen_ic95_high"]
    pd.testing.assert_frame_equal(res, ev.resumen_metodos(df))
    rng = np.random.default_rng(1)
    x = rng.normal(500, 100, size=200)
    lo, hi = st.ic_bootstrap_media(x)
    assert lo < x.mean() < hi and hi - lo == pytest.approx(2 * 1.96 * 100 / np.sqrt(200), rel=0.25)
