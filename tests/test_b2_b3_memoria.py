"""
Tests de B2 y B3 (con memoria del mercado): estado de mercado, descomposición del exceso, ajuste y muestreo del pronóstico, plan del
episodio (DP exacta en un juguete de 3 nodos; valores esperados y recursión de B2 contra loops) y su integración en el arnés de
evaluación.
"""

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np
import pytest

from baselines.estado_mercado import EstadoMercado
from config import DEVICE, MARKET_DIAS_EPISODIO, MAX_DURATION
from conftest import accion_al_azar, agente_chico, escenarios_sim, generador
from model.encoder import build_continuation_features_batch

# Columnas del bloque de continuación (la lista de model/encoder.py: regimen_red y regimen_j).
COL_REGIMEN_RED, COL_REGIMEN_J = 12, 13


def _entorno_avanzado(d, B=8, pasos=2, semilla=5):
    """Entorno de d.n nodos con B episodios reales avanzados `pasos` pasos con acciones válidas al azar."""
    env = d.env()
    escenarios = escenarios_sim(d.market, B, semilla=semilla)
    nodos = np.random.default_rng(semilla).integers(0, d.n, size=B)
    masks = env.reset(escenarios, nodos)
    gen = generador(semilla)
    for _ in range(pasos):
        a, o = accion_al_azar(env, gen)
        _, _, masks = env.step(a, o)
    return env, masks


def test_estado_mercado_es_lo_que_publica_el_entorno(d10):
    env, _ = _entorno_avanzado(d10)
    estado = EstadoMercado.del_entorno(env)
    N = d10.n
    assert torch.equal(estado.cargas, env.cargas_hoy.long())
    assert torch.equal(estado.indice, env.market_index.double())
    assert torch.equal(estado.dow, env.current_dow)
    assert torch.equal(estado.dia, env.dias_desde_salida)
    margen = estado.p50 * env.dist[None] - env.costo[None]
    assert torch.allclose(margen, env.margen_hoy, atol=1e-9)        # incluida la diagonal: i → i es una lane con cargas
    assert estado.cargas.shape == (env.B, N, N) and estado.p50.shape == (env.B, N, N)
    assert int(estado.cargas.diagonal(dim1=1, dim2=2).sum()) > 0    # pin: las cargas locales (diagonal) existen


def test_las_features_de_regimen_del_drl_salen_del_mismo_estado(d10):
    """El DRL lee `cargas_hoy` y `margen_hoy` del entorno; B3 lee `EstadoMercado`. Con el margen reconstruido
    del estado (p50 · dist − costo) y sus cargas, el encoder da exactamente las mismas columnas."""
    env, _ = _entorno_avanzado(d10, B=12, pasos=3, semilla=9)
    estado = EstadoMercado.del_entorno(env)
    T = torch.as_tensor(d10.T, device=DEVICE)
    est = d10.est.a(DEVICE)

    def features(cargas, margen):
        return build_continuation_features_batch(
            env.current_node, env.start_node, env.time_elapsed.double(), env.start_dow, T, est, MAX_DURATION,
            float(d10.p95), cargas, margen, env.current_dow)

    f_env = features(env.cargas_hoy, env.margen_hoy)
    margen_estado = estado.p50 * env.dist[None] - env.costo[None]
    f_estado = features(estado.cargas, margen_estado)
    assert (f_env[..., COL_REGIMEN_RED] != 0).any() and (f_env[..., COL_REGIMEN_J] != 0).any()
    torch.testing.assert_close(f_estado[..., [COL_REGIMEN_RED, COL_REGIMEN_J]],
                               f_env[..., [COL_REGIMEN_RED, COL_REGIMEN_J]], atol=1e-6, rtol=0)
    torch.testing.assert_close(f_estado, f_env, atol=1e-5, rtol=0)


# ─────────────────────────────────────────────────────────────────────────────
# descomposición del exceso (red, origen, destino, propio)
# ─────────────────────────────────────────────────────────────────────────────

def test_descomponer_recupera_un_exceso_exactamente_aditivo():
    from baselines.pronostico_mercado import descomponer, recomponer
    rng = np.random.default_rng(0)
    D, N = 30, 8
    n, h, g = rng.normal(size=(D,)), rng.normal(size=(D, N)), rng.normal(size=(D, N))
    E = n[:, None, None] + h[:, :, None] + g[:, None, :]
    presente = np.ones((D, N, N), dtype=bool)                       # todas las lanes, diagonal incluida
    comp = descomponer(E, presente)
    np.testing.assert_allclose(recomponer(**comp), E, atol=1e-9)
    np.testing.assert_allclose(comp["o"], 0.0, atol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# ajuste del pronóstico y su archivo
# ─────────────────────────────────────────────────────────────────────────────

def banco_sintetico(n=600, D=30, N=8, semilla=0):
    """Banco con un proceso conocido: log-cargas y log-precio = media + red + origen + destino + propio, cada uno AR(1);
    presencia de cada lane con cadena de dos estados (0,93 / 0,17); índice = componente de origen del precio, sin la media de la red, + ruido."""
    from types import SimpleNamespace
    rng = np.random.default_rng(semilla)

    def ar1(forma, phi, sd):
        x = np.empty((n, D) + forma)
        x[:, 0] = rng.normal(0, sd, size=(n,) + forma)
        for t in range(1, D):
            x[:, t] = phi * x[:, t - 1] + rng.normal(0, sd * np.sqrt(1 - phi ** 2), size=(n,) + forma)
        return x

    def log_nivel(mu, phis, sds):
        pn, ph, pg, po = phis
        sn, sh, sg, so = sds
        h, g = ar1((N,), ph, sh), ar1((N,), pg, sg)
        total = (mu + ar1((), pn, sn)[:, :, None, None] + h[:, :, :, None] + g[:, :, None, :] + ar1((N, N), po, so))
        return total, h

    dow = ((rng.integers(0, 7, size=(n, 1)) + np.arange(D)[None, :]) % 7).astype(np.int64)
    mu_y = 3.0 + 0.2 * np.sin(dow)[:, :, None, None] + rng.normal(0, 0.1, size=(N, N))
    y, _ = log_nivel(mu_y, (0.9, 0.8, 0.7, 0.5), (0.5, 0.25, 0.2, 0.1))
    w, h_w = log_nivel(1.0, (0.85, 0.8, 0.7, 0.5), (0.2, 0.15, 0.1, 0.04))
    z = np.empty((n, D, N, N), dtype=bool)
    z[:, 0] = rng.random((n, N, N)) < 0.708
    for t in range(1, D):
        z[:, t] = rng.random((n, N, N)) < np.where(z[:, t - 1], 0.93, 0.17)
    loads = np.where(z, np.maximum(1, np.round(np.exp(y))), 0).astype(np.int32)
    forma = np.array([-0.4, -0.2, 0.0, 0.2, 0.4, 0.7]) + rng.normal(0, 0.03, size=(n, D, N, N, 6))
    cuant = np.sort((np.exp(w)[..., None] * np.exp(forma)).astype(np.float32), axis=-1)
    cuant = np.where((z | (rng.random((n, D, N, N)) < 0.5))[..., None], cuant, 0.0).astype(np.float32)
    indice = h_w - h_w.mean(axis=-1, keepdims=True) + rng.normal(0, 0.03, size=(n, D, N))   # como el real: sin la media de la red
    return SimpleNamespace(loads=loads, cuant=cuant, ltr=np.zeros((n, D, N)), indice=indice, dow=dow, n=n, dias=D,
                           num_nodes=N, ruta="sintetico", regimen="entrenamiento")


@pytest.fixture(scope="module")
def ajuste_sintetico():
    from baselines.pronostico_mercado import ajustar_pronostico
    banco = banco_sintetico()
    return banco, ajustar_pronostico(banco)


def test_el_ajuste_recupera_las_memorias_y_la_presencia_del_proceso_sintetico(ajuste_sintetico):
    _, p = ajuste_sintetico
    for l in range(1, 5):
        assert abs(p.phi_n["y"][l] - 0.9 ** l) < 0.05
        assert abs(p.phi_h["y"][l].mean() - 0.8 ** l) < 0.05
        assert abs(p.phi_g["y"][l].mean() - 0.7 ** l) < 0.05
        assert abs(p.phi_o["y"][l] - 0.5 ** l) < 0.05
    pi = float(p.pi.mean())                                             # presencia: P(1|1) = pi + (1-pi)·lam, P(1|0) = pi·(1-lam)
    assert abs(pi + (1 - pi) * p.lam[1] - 0.93) < 0.03 and abs(pi * (1 - p.lam[1]) - 0.17) < 0.03


# ─────────────────────────────────────────────────────────────────────────────
# muestreo del pronóstico
# ─────────────────────────────────────────────────────────────────────────────

def _tablas_ref(N, R=70):
    """Días de referencia mínimos para el LTR: `ltr (R, N)` y `dias_por_dow` (10 días por día de la semana)."""
    from types import SimpleNamespace
    ltr = np.random.default_rng(3).uniform(0.5, 3.0, size=(R, N))
    return SimpleNamespace(ltr=ltr, dias_por_dow=[np.arange(10 * k, 10 * k + 10) for k in range(7)])


def _estado_del_banco(banco, s, t):
    """El estado observado (un tablero) que B3 vería en el escenario `s`, día `t` del banco (tensores, como el del entorno)."""
    T = torch.as_tensor
    return EstadoMercado(cargas=T(banco.loads[s, t][None].astype(np.int64)), p50=T(banco.cuant[s, t][..., 2][None].astype(np.float64)),
                         indice=T(banco.indice[s, t][None].astype(np.float64)), dow=T(np.array([banco.dow[s, t]])), dia=T(np.array([0])))


def _modelo(params, N=8):
    from baselines.pronostico_mercado import ModeloPronostico
    return ModeloPronostico(params, _tablas_ref(N))


def test_pronostico_a_un_dia_reproduce_la_presencia_medida(ajuste_sintetico):
    banco, p = ajuste_sintetico
    m = _modelo(p)
    antes, despues = [], []
    for s in range(300):
        est = _estado_del_banco(banco, s, 2)
        antes.append(est.cargas[0].numpy() > 0)
        despues.append(m.tableros(est, 0, 2, 4, s, "cpu").loads[1].numpy() > 0)     # (4, N, N)
    antes, despues = np.array(antes), np.array(despues)
    dado1 = despues[np.broadcast_to(antes[:, None], despues.shape)]
    dado0 = despues[~np.broadcast_to(antes[:, None], despues.shape)]
    assert abs(dado1.mean() - 0.93) < 0.03 and abs(dado0.mean() - 0.17) < 0.03


def test_pronostico_hoy_es_lo_observado_y_los_tableros_salen_ordenados_y_deterministas(ajuste_sintetico):
    """El rezago 0 es exactamente lo observado; los cuantiles salen ordenados con la mediana en la columna 2; el LTR es el de algún día de
    referencia; el mismo estado y semilla dan los mismos tableros y otra semilla, otros. (La distribución a l días la mide la calibración.)"""
    banco, p = ajuste_sintetico
    m = _modelo(p)
    est = _estado_del_banco(banco, 3, 2)
    S, L = 400, 3
    b = m.tableros(est, 0, L, S, 1, "cpu")
    bl, bc, bt = b.loads.numpy(), b.cuant.numpy(), b.ltr.numpy()
    assert bl.dtype == np.int32 and bc.dtype == np.float32 and bl.shape == (L, S) + est.cargas.shape[1:] and bc.shape == bl.shape + (6,)
    assert (bl[0] == est.cargas[0].numpy()).all() and (bc[0][..., 2] == est.p50[0].numpy().astype(np.float32)).all()      # hoy es lo observado
    assert (bl >= 0).all() and (np.diff(bc, axis=-1) >= 0).all()
    ref = np.asarray(m.tablas.ltr)
    for l in range(L):
        for s in (0, S // 2, S - 1):
            assert (np.abs(ref - bt[l, s]).max(axis=1) == 0).any()                                  # el LTR es el de un día de referencia
    for l in (1, 2):                                                                                # mañana: hay lanes con y sin cargas, y cargas ≥ 1
        assert 0.3 < (bl[l] > 0).mean() < 0.95 and bl[l][bl[l] > 0].min() >= 1
    again = m.tableros(est, 0, L, S, 1, "cpu")
    assert (again.loads == b.loads).all() and (again.cuant == b.cuant).all() and (again.ltr == b.ltr).all()   # determinista
    assert not (m.tableros(est, 0, L, S, 2, "cpu").loads == b.loads).all()


# ─────────────────────────────────────────────────────────────────────────────
# calibración contra pares reales (t, t + l)
# ─────────────────────────────────────────────────────────────────────────────

def _pares(banco, l, t_max=None):
    """Estado en t y tablero real en t + l de todos los escenarios y días del banco (estados como lote de B filas)."""
    ts = np.arange(0, (banco.dias if t_max is None else t_max) - l)
    s, t = np.repeat(np.arange(banco.n), len(ts)), np.tile(ts, banco.n)
    T = torch.as_tensor
    est = EstadoMercado(cargas=T(banco.loads[s, t].astype(np.int64)), p50=T(banco.cuant[s, t][..., 2].astype(np.float64)),
                        indice=T(banco.indice[s, t].astype(np.float64)), dow=T(banco.dow[s, t]), dia=T(t))
    return est, banco.loads[s, t + l], banco.cuant[s, t + l], banco.dow[s, t + l]


def test_comparar_estadisticos_aprueba_con_el_proceso_sintetico_y_detecta_un_parametro_estropeado(ajuste_sintetico):
    import dataclasses
    from baselines.pronostico_mercado import ModeloPronostico, comparar_estadisticos, estadisticos_de_pares
    _, p = ajuste_sintetico
    val = banco_sintetico(n=300, semilla=7)
    l = 2

    def contra(params):
        est, L, C, dw = _pares(val, l)
        m = ModeloPronostico(params, _tablas_ref(8))
        filas = [m.tableros(EstadoMercado(*(x[b:b + 1] for x in (est.cargas, est.p50, est.indice, est.dow, est.dia))), 0, l + 1, 1, b, "cpu")
                 for b in range(len(L))]
        Lp = np.concatenate([f.loads[l].numpy() for f in filas])
        Cp = np.concatenate([f.cuant[l].numpy() for f in filas])
        return comparar_estadisticos(estadisticos_de_pares(p, est, L, C, dw, l), estadisticos_de_pares(p, est, Lp, Cp, dw, l), l)

    assert all(ok for _, _, _, ok in contra(p))
    malo = dataclasses.replace(p, phi_n={x: np.zeros_like(v) for x, v in p.phi_n.items()})
    assert not all(ok for _, _, _, ok in contra(malo))


# ─────────────────────────────────────────────────────────────────────────────
# tableros del pronóstico → planes del episodio, y el juguete de 3 nodos con DP exacta
# ─────────────────────────────────────────────────────────────────────────────


def _matrices(N, semilla=3):
    """Tiempos de viaje (6 a 10 h), distancias (100 a 900 mi) y diésel de N nodos para los tests del plan."""
    rng = np.random.default_rng(semilla)
    T = rng.uniform(6.0, 10.0, size=(N, N))
    np.fill_diagonal(T, 0.0)
    dist = rng.uniform(100.0, 900.0, size=(N, N))
    np.fill_diagonal(dist, 0.0)
    return T, dist, np.full((N, N), 4.0)


def _tableros_al_azar(rng, E, L, N, S, K=9):
    """Tableros de E planes en el formato de `calcular_planes_b3`: A (E, L, N, S, N) int8, P (E, L, N, S, K) y Rk (E, L, K, N, S, N) float32."""
    return dict(A=rng.integers(0, 4, (E, L, N, S, N)).astype(np.int8), P=rng.uniform(0.05, 0.95, (E, L, N, S, K)).astype(np.float32),
                Rk=np.sort(rng.uniform(-300, 900, (E, L, K, N, S, N)), axis=2).astype(np.float32))


def _en_torch(tabs, R0, sel=slice(None)):
    return dict({k: torch.as_tensor(v[sel]) for k, v in tabs.items()}, R0=torch.as_tensor(R0))


@pytest.mark.parametrize("q0", [0, 1])
def test_los_planes_coinciden_con_la_enumeracion_exacta_con_tableros_distintos_por_rezago(q0):
    """Dos planes (casas y tableros distintos) en un lote dan el valor de la enumeración exacta (`tests/enumeracion_dp.py`) en pares
    (nodo, franja) repartidos en el horizonte; hoy es el día q0: el día q lee el tablero min(max(q − q0, 0), L − 1)."""
    from baselines.plan_episodio import PlanEstatico, calcular_planes_b3
    from enumeracion_dp import EnumeracionDP
    T, dist, diesel = _matrices(4)
    rng = np.random.default_rng(5)
    L, N, S = 3, 4, 4
    casas = [1, 3]
    tabs = _tableros_al_azar(rng, len(casas), L, N, S)
    R0 = -rng.uniform(100, 400, (N, N)).astype(np.float32)
    est = PlanEstatico(T, dist, diesel, torch.device("cpu"))
    V = calcular_planes_b3(est, _en_torch(tabs, R0), casas, q0).numpy()
    dia_tab = lambda q: min(max(q - q0, 0), L - 1)
    for e, h in enumerate(casas):
        # La enumeración lee el formato de la DP por día de la semana: el sorteo m usa los precios del sorteo m (D[l, i, m] = m).
        Rk = np.ascontiguousarray(tabs["Rk"][e].transpose(0, 3, 2, 4, 1))                       # (L, S, I, J, K) desde (L, K, I, S, J)
        tab = dict(A=tabs["A"][e], D=np.broadcast_to(np.arange(S, dtype=np.int64), (L, N, S)).copy(), Rk=Rk, P=tabs["P"][e], R0=R0)
        ref = EnumeracionDP(tab, T, dist, 0.25, h, dia_tab)
        for nodo, s in ((0, 0), (2, 40), (3, 100), (0, 150), (2, 260), (3, 300)):
            if nodo != h:
                assert V[e, nodo, s] == pytest.approx(ref.V(nodo, s), abs=1e-3), (h, nodo, s)


@pytest.mark.parametrize("q0", [0, 1])
def test_un_plan_es_el_mismo_solo_que_en_un_lote_y_no_calcula_las_franjas_de_antes_de_hoy(q0):
    from baselines.plan_episodio import PlanEstatico, calcular_planes_b3
    T, dist, diesel = _matrices(4)
    rng = np.random.default_rng(11)
    L, N, S = 3, 4, 4
    casas = [0, 2, 3]
    est = PlanEstatico(T, dist, diesel, torch.device("cpu"))
    R0 = -rng.uniform(100, 400, (N, N)).astype(np.float32)
    tabs = _tableros_al_azar(rng, len(casas), L, N, S)
    s_min = est.por_dia * q0
    V = calcular_planes_b3(est, _en_torch(tabs, R0), casas, q0, s_min=s_min)
    assert V.shape == (len(casas), N, est.Ns) and (V[..., :s_min] == 0).all()
    for e, h in enumerate(casas):
        solo = calcular_planes_b3(est, _en_torch(tabs, R0, slice(e, e + 1)), [h], q0, s_min=s_min)
        torch.testing.assert_close(V[e], solo[0], rtol=1e-5, atol=1e-3)


# ── B2: valores esperados y recursión determinista, contra loops ─────────────────────────────────────────

def _pronostico_al_azar(rng, L, S, N):
    """Un `TablerosPronostico` al azar: loads (L, S, N, N) int32, ltr (L, S, N) float64 y cuant (L, S, N, N, 6) float32 ordenados."""
    from types import SimpleNamespace
    return SimpleNamespace(loads=torch.as_tensor(rng.integers(0, 5, (L, S, N, N)).astype(np.int32)),
                           ltr=torch.as_tensor(rng.uniform(0.3, 3.0, (L, S, N))),
                           cuant=torch.as_tensor(np.sort(rng.uniform(1.5, 4.5, (L, S, N, N, 6)), axis=-1).astype(np.float32)))


def test_valores_esperados_coinciden_con_el_calculo_con_loops():
    """ev[i, j] = Σ_{a ≥ 1} f_a · V_a − f_0 · c con las cargas, el precio medio y la probabilidad media de los sorteos de cada rezago
    (`pricing.valor_reintentos`, con base 0; ev_casa con base −c): el cálculo por lane en numpy."""
    from types import SimpleNamespace
    from baselines.plan_episodio import PlanEstatico, valores_esperados
    from config import COTIZACIONES_MAX_POR_NODO as C
    from pricing import U_NIVELES_ARR, lane_cost_row, precios_niveles, prob_ganar, ubicacion_aceptacion, valor_reintentos
    from problem_data import lane_reward
    T, dist, diesel = _matrices(4)
    L, S, N = 2, 9, 4
    market = SimpleNamespace(ltr_ref=1.0, a0_creida=0.3, gamma_creida=0.8, b_creida=1.2)
    tp = _pronostico_al_azar(np.random.default_rng(2), L, S, N)
    ev, ev_casa = valores_esperados(PlanEstatico(T, dist, diesel, torch.device("cpu")), market, tp)
    assert ev.shape == ev_casa.shape == (L, N, N)
    costo = lane_cost_row(dist, diesel)
    loads, ltr, cuant = (np.asarray(x) for x in (tp.loads, tp.ltr, tp.cuant))
    for l in range(L):
        for i in range(N):
            a = ubicacion_aceptacion(ltr[l, :, i], 1.0, 0.3, 0.8)                                    # (S,)
            P = prob_ganar(U_NIVELES_ARR[None, :], a[:, None], 1.2).mean(axis=0)                     # (K,)
            for j in range(N):
                if i == j:
                    continue
                r = lane_reward(precios_niveles(cuant[l, :, i, j].astype(np.float64).mean(axis=0), U_NIVELES_ARR), 1, dist[i, j], diesel[i, j])
                n = np.minimum(loads[l, :, i, j], C)
                for resultado, base in ((ev, 0.0), (ev_casa, -costo[i, j])):
                    V, _ = valor_reintentos(P, r, base, C)
                    esperado = -(n <= 0).mean() * costo[i, j] + sum((n == k).mean() * V[k] for k in range(1, C + 1))
                    assert float(resultado[l, i, j]) == pytest.approx(esperado, rel=1e-9, abs=1e-6), (l, i, j)


def _plan_b2_con_loops(ev, ev_casa, f, h, smax, dt, q0):
    """V[i, s] de B2 con loops: cerrar el ciclo desde i (ev_casa[i, h]) o seguir a l ∉ {i, h} con tiempo de volver (ev[i, l] + V[l, s + f_il])."""
    L, N = ev.shape[0], f.shape[0]
    V = np.zeros((N, smax + 1))
    for s in range(smax, -1, -1):
        dw = min(max(int(s * dt // 14.0) - q0, 0), L - 1)
        for i in range(N):
            mejor = ev_casa[dw, i, h]
            for l in range(N):
                if l not in (i, h) and s + f[i, l] + f[l, h] <= smax:
                    mejor = max(mejor, ev[dw, i, l] + V[l, min(s + f[i, l], smax)])
            V[i, s] = mejor
    return V


@pytest.mark.parametrize("q0", [0, 1])
def test_el_plan_de_b2_coincide_con_la_recursion_con_loops(q0):
    """Dos planes (casas y valores esperados distintos) en un lote dan la recursión con loops en todas las franjas desde `s_min`
    (las anteriores quedan en 0); hoy es el día q0: el día q lee la fila min(max(q − q0, 0), L − 1)."""
    from baselines.plan_episodio import PlanEstatico, calcular_planes_b2
    T, dist, diesel = _matrices(5)
    rng = np.random.default_rng(8)
    L, N, casas = 3, 5, [1, 4]
    ev = rng.uniform(-300, 900, (len(casas), L, N, N))
    ev_casa = rng.uniform(-300, 900, (len(casas), L, N, N))
    est = PlanEstatico(T, dist, diesel, torch.device("cpu"))
    s_min = est.por_dia * q0
    V = calcular_planes_b2(est, torch.as_tensor(ev), torch.as_tensor(ev_casa), casas, q0, s_min=s_min).numpy()
    assert V.shape == (len(casas), N, est.Ns) and (V[..., :s_min] == 0).all()
    f = np.floor(T / 0.25 + 1e-9).astype(int)
    for e, h in enumerate(casas):
        ref = _plan_b2_con_loops(ev[e], ev_casa[e], f, h, est.smax, 0.25, q0)
        np.testing.assert_allclose(V[e][:, s_min:], ref[:, s_min:], rtol=1e-5, atol=1e-2)


@pytest.mark.parametrize("tipo", ["b2", "b3"])
def test_planes_de_episodios_no_dependen_del_lote_ni_del_orden(tipo):
    """Filas de días distintos, partidas en bloques de 2, dan el mismo plan que cada fila sola (desde su franja 56·q0, las anteriores no se
    calculan), con las reglas reducidas del juguete (40 h, 2 rechazos)."""
    from baselines.plan_episodio import PlanEstatico, planes_de_episodios
    from dp_exacto_mercado import DIST, DIESEL, MercadoJuguete, ModeloJuguete, _reglas_del_juguete
    mj = MercadoJuguete(phi_red=0.8, horas=40.0, rechazos=2)
    modelo = ModeloJuguete(mj)
    estados, q0s, casa, S, semilla = [3, 77, 100, 20, 64], [0, 0, 0, 1, 2], 0, 8, 5
    e = [mj.estado(m, q) for m, q in zip(estados, q0s)]
    estado = EstadoMercado(*(torch.cat([getattr(x, c) for x in e]) for c in ("cargas", "p50", "indice", "dow", "dia")))
    with _reglas_del_juguete(mj):
        est = PlanEstatico(T_JUGUETE, DIST, DIESEL, torch.device("cpu"), dt=DT_JUGUETE)
        orden = [4, 0, 1, 3, 2]
        lote = planes_de_episodios(modelo, est, mj.market, estado, orden, [casa] * 5, S, semilla, tipo=tipo, lote=2)
        assert lote.shape == (5, N_J, est.Ns)
        assert torch.isfinite(lote).all() and (lote[:, 1:, est.por_dia * 2:] != 0).any()
        for pos, fila in enumerate(orden):
            solo = planes_de_episodios(modelo, est, mj.market, estado, [fila], [casa], S, semilla, tipo=tipo)
            s0 = est.por_dia * q0s[fila]
            torch.testing.assert_close(lote[pos, :, s0:], solo[0, :, s0:], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("tipo", ["b2", "b3"])
def test_planes_con_el_pronostico_del_modelo_no_dependen_del_lote(ajuste_sintetico, tipo):
    """Con el pronóstico sorteado por `ModeloPronostico` (un generador por plan) el plan de una fila es el mismo solo, en un lote y en otro orden."""
    from types import SimpleNamespace
    from baselines.plan_episodio import PlanEstatico, planes_de_episodios
    banco, p = ajuste_sintetico
    m, N = _modelo(p), 8
    T, dist, diesel = _matrices(N)
    market = SimpleNamespace(ltr_ref=1.0, a0_creida=0.0, gamma_creida=1.0, b_creida=1.0)
    st, tt, q0s = [1, 3, 5], [2, 2, 4], [3, 3, 4]
    TT = torch.as_tensor
    estado = EstadoMercado(cargas=TT(np.stack([banco.loads[s, t] for s, t in zip(st, tt)]).astype(np.int64)),
                           p50=TT(np.stack([banco.cuant[s, t][..., 2] for s, t in zip(st, tt)]).astype(np.float64)),
                           indice=TT(np.stack([banco.indice[s, t] for s, t in zip(st, tt)]).astype(np.float64)),
                           dow=TT(np.array([banco.dow[s, t] for s, t in zip(st, tt)])), dia=TT(np.array(q0s)))
    est = PlanEstatico(T, dist, diesel, torch.device("cpu"))
    args = (m, est, market, estado)
    lote = planes_de_episodios(*args, [0, 1, 2], [1, 2, 3], 6, 7, tipo=tipo, lote=2)
    otro = planes_de_episodios(*args, [2, 0, 1], [3, 1, 2], 6, 7, tipo=tipo, lote=2)
    solo = planes_de_episodios(*args, [1], [2], 6, 7, tipo=tipo)
    torch.testing.assert_close(otro[[1, 2, 0]], lote, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(solo[0], lote[1], rtol=1e-5, atol=1e-3)
    assert torch.isfinite(lote).all() and (lote[:, :, est.por_dia * 4:] != 0).any()


@pytest.mark.parametrize("tipo", ["b2", "b3"])
def test_cache_de_planes_da_los_mismos_planes_y_no_recalcula(ajuste_sintetico, tipo):
    """Con el caché de planes: el resultado es el de siempre, un plan ya resuelto no se vuelve a sortear ni a resolver (aunque lo pida otro
    lote u otro orden), y cambiar la casa o la creencia es otro plan."""
    from types import SimpleNamespace
    from baselines.plan_episodio import CachePlanes, PlanEstatico, planes_de_episodios
    banco, p = ajuste_sintetico
    m, N = _modelo(p), 8
    T, dist, diesel = _matrices(N)
    market = SimpleNamespace(ltr_ref=1.0, a0_creida=0.0, gamma_creida=1.0, b_creida=1.0)
    st, tt, q0s = [1, 3, 5], [2, 2, 4], [3, 3, 4]
    TT = torch.as_tensor
    estado = EstadoMercado(cargas=TT(np.stack([banco.loads[s, t] for s, t in zip(st, tt)]).astype(np.int64)),
                           p50=TT(np.stack([banco.cuant[s, t][..., 2] for s, t in zip(st, tt)]).astype(np.float64)),
                           indice=TT(np.stack([banco.indice[s, t] for s, t in zip(st, tt)]).astype(np.float64)),
                           dow=TT(np.array([banco.dow[s, t] for s, t in zip(st, tt)])), dia=TT(np.array(q0s)))
    est = PlanEstatico(T, dist, diesel, torch.device("cpu"))
    args = (m, est, market, estado)
    sin = planes_de_episodios(*args, [0, 1, 2], [1, 2, 3], 6, 7, tipo=tipo, lote=2)

    cache = CachePlanes(1e9)
    con = planes_de_episodios(*args, [0, 1, 2], [1, 2, 3], 6, 7, tipo=tipo, lote=2, cache=cache)
    torch.testing.assert_close(con, sin, rtol=1e-5, atol=1e-3)
    assert (cache.aciertos, cache.fallos) == (0, 3)

    sorteos, original = [], m.tableros
    m.tableros = lambda *a, **k: (sorteos.append(1), original(*a, **k))[1]
    otro = planes_de_episodios(*args, [2, 0, 1], [3, 1, 2], 6, 7, tipo=tipo, lote=1, cache=cache)
    assert sorteos == [] and cache.aciertos == 3                       # todo salió del caché: ni pronóstico ni DP
    torch.testing.assert_close(otro[[1, 2, 0]], sin, rtol=1e-5, atol=1e-3)

    planes_de_episodios(*args, [0], [2], 6, 7, tipo=tipo, cache=cache)                  # otra casa: otro plan
    assert len(sorteos) == 1
    market.a0_creida = -1.0                                                           # otra creencia: otro plan
    planes_de_episodios(*args, [0], [1], 6, 7, tipo=tipo, cache=cache)
    assert len(sorteos) == 2


def test_cache_de_planes_respeta_el_tope_de_bytes():
    from baselines.plan_episodio import CachePlanes
    plan = lambda: torch.zeros(4, 5)                                  # 80 bytes
    c = CachePlanes(200)
    for k in range(5):
        c.put(("k", k), plan())
    assert c.bytes == 160 and c.get(("k", 0)) is None and c.get(("k", 4)) is not None     # sale el más viejo
    c.put(("grande",), torch.zeros(100))                              # más grande que el tope: no entra
    assert c.get(("grande",)) is None and c.bytes == 160


def _tab_numpy(mj, s):
    t = mj._tab[s]
    return dict(A=t["A"][None, :, None, :], D=np.zeros((1, N_J, 1), dtype=np.int64), Rk=t["Rk"][None, None], P=t["P"][None, :, None, :], R0=t["R0"])


N_J = 3
T_JUGUETE = np.array([[0.0, 7.0, 9.0], [7.5, 0.0, 6.5], [9.5, 6.0, 0.0]])
DT_JUGUETE = 0.25


def test_dp_exacta_con_mercado_fijo_coincide_con_la_enumeracion():
    from dp_exacto_mercado import DIST, MercadoJuguete, valor_optimo
    from enumeracion_dp import EnumeracionDP
    mj = MercadoJuguete(phi_red=1.0, p11=1.0, p01=0.0)               # el mercado no cambia nunca: transición = identidad
    assert (mj.matriz_transicion() == np.eye(mj.M)).all()
    s0 = 64 + 0b110111                                               # red en 1 y 5 de las 6 lanes presentes
    V = valor_optimo(mj, T_JUGUETE, DT_JUGUETE)[s0]
    ref = EnumeracionDP(_tab_numpy(mj, s0), T_JUGUETE, DIST, DT_JUGUETE, 0, lambda q: 0)
    for nodo, s in ((1, 0), (2, 0), (1, 60), (2, 130), (1, 200), (2, 290)):
        assert V[nodo, s] == pytest.approx(ref.V(nodo, s), abs=1e-3), (nodo, s)


# El juguete con las reglas reducidas (horizonte de 40 h = 3 días de mercado, 2 rechazos por visita): el plan de cada uno de los
# 128 estados × 3 días tarda ~0,5 s en CPU; con las reglas de producción (77 h, 20 rechazos) serían ~16 s por plan.
@pytest.mark.lento
def test_b3_no_supera_el_optimo_exacto():
    from dp_exacto_mercado import MercadoJuguete, valor_de_b3, valor_optimo
    mj = MercadoJuguete(phi_red=0.8, horas=40.0, rechazos=2)
    opt, b3 = valor_optimo(mj, T_JUGUETE, DT_JUGUETE), valor_de_b3(mj, T_JUGUETE, DT_JUGUETE, S=64, semilla=7)
    assert opt.shape == b3.shape == (128, 3, 161)
    assert (b3 - opt)[:, 1:, :].max() <= 1e-6                   # los nodos 1 y 2 (el 0 es la casa) en los 128 estados y todas las franjas
    assert opt[:, 1:, :].max() > 500 and (opt[:, 1:, 0].std() > 100)         # el juguete no es trivial: el mercado importa


# ─────────────────────────────────────────────────────────────────────────────
# B2, B3 y el arnés de evaluación (10 nodos, fuente "generador", CPU)
# ─────────────────────────────────────────────────────────────────────────────

from test_fuente_generador import con_generador  # noqa: E402,F401  (fixture: el mercado de 10 nodos leyendo bancos sintéticos)


def _contexto(d, market, agente=None):
    import evaluation as ev
    return ev.ContextoEval(agente, market, d.tm, d.dist, d.diesel, d.n, d.avail, d.p95)


@pytest.fixture()
def gen10(d10, con_generador, tmp_path, monkeypatch):
    """Mercado de 10 nodos con la fuente y las tablas del generador; el archivo del pronóstico va a `tmp_path` (no al repo)."""
    import baselines.pronostico_mercado as pm
    monkeypatch.setattr(pm, "pronostico_path", lambda n: str(tmp_path / f"pronostico_{n}nodos.npz"))
    return con_generador("entrenamiento")


def _plan_falso(est, estado, fila, casa):
    """Un plan que depende solo del tablero de hoy y de la casa (como el verdadero, pero sin el costo de la DP)."""
    g = torch.Generator().manual_seed(int(estado.cargas[fila].sum()) * 7 + int(casa))
    return (60.0 * torch.rand(est.N, est.Ns, generator=g)).to(est.device)


@pytest.fixture()
def planes_falsos(monkeypatch):
    """Sustituye el plan de B2 y B3 por `_plan_falso` y devuelve la lista de llamadas (fila, día de mercado, casa)."""
    import baselines.b2_b3_memoria as bm
    llamadas = []

    def planes(modelo, est, market, estado, filas, casas, S, semilla_base, **kw):
        for fila, casa in zip(filas, casas):
            llamadas.append((int(fila), int(estado.dia[fila]), int(casa)))
        return torch.stack([_plan_falso(est, estado, fila, casa) for fila, casa in zip(filas, casas)])

    monkeypatch.setattr(bm, "planes_de_episodios", planes)
    return llamadas


def _escenarios_val(market, B, semilla=1):
    return market.episodios("val", np.zeros(B, dtype=np.int64), MARKET_DIAS_EPISODIO, 0, generador(semilla))


class _Registro:
    """Envuelve una política del arnés y anota, en cada decisión, el día de mercado de cada fila, quién estaba activa y lo que decidió."""

    def __init__(self, politica, vigilar_mascara=True):
        self.p, self.nombre, self.vigilar = politica, politica.nombre, vigilar_mascara
        self.pasos = []

    def decidir(self, env, masks, activo):
        a, o = self.p.decidir(env, masks, activo)
        if self.vigilar:
            ok = env.opciones_validas[torch.arange(env.B, device=env.device), a, o]
            assert bool(ok[activo].all()), f"{self.nombre}: decisión fuera de la máscara"
        self.pasos.append(dict(dia=env.dias_desde_salida.cpu().numpy().copy(), activo=activo.cpu().numpy().copy(),
                               a=a.cpu().numpy().copy(), o=o.cpu().numpy().copy()))
        return a, o


def test_b2_y_b3_deciden_jugadas_validas_y_son_deterministas(d10, gen10, planes_falsos):
    """B2, B3 y "DRL-dest+dp" (que le pide el precio a B3): ninguna acción viola la máscara y dos corridas sobre los mismos escenarios
    dan las mismas rutas y márgenes."""
    import evaluation as ev
    ctx = _contexto(d10, gen10, agente_chico(d10.n))
    B = 6
    escenarios, nodos = _escenarios_val(gen10, B), np.arange(B) % d10.n
    for nombre in ("B2", "B3", "DRL-dest+dp"):
        reg = _Registro(ctx.politica(nombre))
        r1 = ev.ejecutar_lote(reg, ctx.env, escenarios, nodos, d10.dist)
        r2 = ev.ejecutar_lote(ctx.politica(nombre), ctx.env, escenarios, nodos, d10.dist)
        assert len(reg.pasos) > 0 and all(np.isfinite(x["margen"]) for x in r1)
        for a, b in zip(r1, r2):
            assert a["margen"] == b["margen"] and a["ruta"] == b["ruta"] and a["niveles"] == b["niveles"]


@pytest.mark.parametrize("nombre", ["B2", "B3"])
def test_replanifica_al_cambiar_de_dia_de_mercado_y_no_antes(d10, gen10, planes_falsos, nombre):
    """Cada fila hace un plan por cada día de mercado distinto que pisa (el del día 0 incluido) y ninguno más: los rechazos dentro de
    la visita, que avanzan el reloj, no replanifican."""
    import evaluation as ev
    ctx = _contexto(d10, gen10)
    B = 8
    reg = _Registro(ctx.politica(nombre))
    ev.ejecutar_lote(reg, ctx.env, _escenarios_val(gen10, B, semilla=2), np.arange(B) % d10.n, d10.dist)
    cruzo = False
    for b in range(B):
        dias = [int(p["dia"][b]) for p in reg.pasos if p["activo"][b]]
        planes = [q for fila, q, _ in planes_falsos if fila == b]
        assert planes == sorted(set(dias)), (b, dias, planes)
        cruzo |= len(set(dias)) > 1
    assert cruzo                                                                      # el test sí cruza días de mercado


@pytest.mark.parametrize("nombre", ["B2", "B3"])
def test_filas_inactivas_no_se_planifican(d10, gen10, planes_falsos, nombre):
    from baselines.b2_b3_memoria import PoliticaB2, PoliticaB3
    from baselines.politicas import ObsLote
    ctx = _contexto(d10, gen10)
    b3 = ctx.politicas[nombre]
    env, B = ctx.env, 4
    masks = env.reset(_escenarios_val(gen10, B), np.arange(B) % d10.n)
    obs = ObsLote.del_entorno(env, masks, con_mercado=True)
    b3.decidir(obs, torch.tensor([True, False, True, False], device=env.device))
    assert sorted(f for f, _, _ in planes_falsos) == [0, 2]
    planes_falsos.clear()
    b3.decidir(obs, torch.zeros(B, dtype=torch.bool, device=env.device))                # todo terminado: no falla ni planifica
    assert planes_falsos == []
    assert isinstance(b3, {"B2": PoliticaB2, "B3": PoliticaB3}[nombre])


@pytest.mark.parametrize("nombre", ["B2", "B3"])
def test_b2_y_b3_no_usan_el_mercado_futuro_del_entorno(d10, gen10, planes_falsos, nombre):
    """No-fuga: si se cambia el mercado de los días POSTERIORES al de una decisión, esa decisión no cambia. B2 y B3 solo leen el
    `EstadoMercado` de hoy y el tablero del nodo actual: no saben más que el DRL."""
    import evaluation as ev
    from dataclasses import replace
    ctx = _contexto(d10, gen10)
    B = 6
    esc, nodos = _escenarios_val(gen10, B, semilla=5), np.arange(B) % d10.n

    def correr(escenarios):
        reg = _Registro(ctx.politica(nombre))
        ev.ejecutar_lote(reg, ctx.env, escenarios, nodos, d10.dist)
        return reg.pasos

    def sin_futuro(k):
        """El mismo escenario con otro mercado (el de otro episodio) en los días > k."""
        cambios = {}
        for c in ("loads", "cuant", "ltr", "indice"):
            x = getattr(esc, c)
            y = x.clone()
            y[:, k + 1:] = x.roll(1, dims=0)[:, k + 1:]
            cambios[c] = y
        return replace(esc, **cambios)

    base = correr(esc)
    for k in (0, 1):
        otro = correr(sin_futuro(k))
        comparadas = 0
        for p, q in zip(base, otro):
            for b in range(B):
                if p["activo"][b] and p["dia"][b] <= k:
                    assert (p["a"][b], p["o"][b]) == (q["a"][b], q["o"][b]), (k, b)
                    comparadas += 1
        assert comparadas > 0


def test_b2_y_b3_solo_corren_con_las_tablas_del_generador_y_comparten_el_pronostico(gen10, d10):
    """Con las tablas del generador el arnés arma B1, B2 y B3 (los dos últimos con el MISMO pronóstico, la misma semilla y los mismos
    sorteos); con los días reales no hay banco del que estimar el pronóstico y solo queda B1. La huella del caché cambia con los sorteos."""
    import evaluation as ev
    from baselines.b2_b3_memoria import PoliticaB2, PoliticaB3
    from mercado.fuente_generador import adjuntar_fuente
    ctx = _contexto(d10, gen10)
    assert ctx.baselines == ("B1", "B2", "B3")
    b2, b3 = ctx.politicas["B2"], ctx.politicas["B3"]
    assert isinstance(b2, PoliticaB2) and isinstance(b3, PoliticaB3) and b2.modelo is b3.modelo
    assert (b2.S, b2.semilla) == (b3.S, b3.semilla) and b2.firma_memoria() == b3.firma_memoria()
    f = ev._firma_cache(ctx, "val", 5)
    assert f == ev._firma_cache(ctx, "val", 5) and f != ev._firma_cache(ctx, "val", 6)
    b3.S += 1
    assert ev._firma_cache(ctx, "val", 5) != f
    adjuntar_fuente(gen10, "datos")
    assert _contexto(d10, gen10).baselines == ("B1",)


@pytest.mark.lento
def test_b2_y_b3_con_planes_reales_son_validos_deterministas_y_quedan_bajo_la_cota(d10, gen10, s_chico):
    """El arnés completo con los planes de verdad (S = 20 sorteos): las cuatro políticas respetan la máscara, repetir da lo mismo y el
    margen medio de cada método queda bajo UB-IM."""
    import evaluation as ev
    ctx = _contexto(d10, gen10, agente_chico(d10.n))
    escenarios = _escenarios_val(gen10, 8, semilla=9)
    nodos = np.arange(8) % d10.n
    for nombre in ("B2", "B3", "DRL-dest+dp"):
        reg = _Registro(ctx.politica(nombre))
        r1 = ev.ejecutar_lote(reg, ctx.env, escenarios, nodos, d10.dist)
        r2 = ev.ejecutar_lote(ctx.politica(nombre), ctx.env, escenarios, nodos, d10.dist)
        assert len(reg.pasos) > 0 and all(np.isfinite(x["margen"]) for x in r1)
        for a, b in zip(r1, r2):
            assert a["margen"] == b["margen"] and a["ruta"] == b["ruta"]
    df = ev.evaluar_escenarios_simulados(agente_chico(d10.n), gen10, d10.tm, d10.dist, d10.diesel, d10.n, d10.avail, d10.p95,
                                         M=16, verbose=False)
    assert set(df["metodo"]) == set(ev._METODOS) and df["ub_im"].notna().all()
    medias = df.groupby("metodo")[["margen", "ub_im"]].mean()
    assert (medias["margen"] <= medias["ub_im"]).all()
