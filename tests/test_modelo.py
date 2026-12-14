"""
test_modelo.py
==============
Entradas y salidas del agente (model/, greedy_rollout.py), en tensores:

  · features por nodo (B, N, N_NODE_FEATURES) finitas y en rango; las de continuación (6–13) y las del tablero de hoy
    (14–17) coinciden con una referencia con loops; el conjunto factible excluye lanes sin vuelta
  · decoder: la cabeza de precio respeta las opciones; log π(j, o) = log π(j) + log π(o | j); nunca muestrea lo enmascarado
  · greedy_rollout: cierra en casa o falla (el tiempo manda si la política nunca vuelve), el margen es Σ lane_reward
  · entradas de regreso a casa recalculadas con loops; penalización cuando el puntero queda atrapado
"""

import numpy as np
import pytest
import torch

from config import (MAX_DURATION, LOADS_EXPECTED_CLIP, COTIZACIONES_MAX_POR_NODO, REWARD_SCALE_FACTOR,
                    TIME_VIOLATION_PENALTY, DEVICE, ACEPTACION_A_MAX, COTIZACION_HORAS)
from conftest import agente_chico, escenario_sintetico, escenarios_sim, np_
from greedy_rollout import EntradasAgente, construir_features, contexto_agente, greedy_rollout
from mercado.market_process import EstadisticasLane
from model.encoder import COT_COLS, N_EDGE_FEATURES, build_continuation_features_batch
from pricing import U_NIVELES_ARR
from problem_data import lane_reward
from routing_env import OPCION_VACIO, VectorRoutingEnv

N = 10
CONT = slice(6, 14)
HOY = slice(14, 18)


def _estados(d, B=60, pasos=2, semilla=0):
    """Entorno con B episodios avanzados `pasos` pasos con acciones válidas al azar."""
    env = d.env()
    escenarios = escenarios_sim(d.market, B, semilla=semilla)
    nodos = np.random.default_rng(semilla).integers(0, N, size=B)
    env.reset(escenarios, nodos)
    gen = torch.Generator(device=DEVICE).manual_seed(semilla)
    from conftest import accion_al_azar
    activo = env.active.clone()
    for _ in range(pasos):
        a, o = accion_al_azar(env, gen)
        _, term, _ = env.step(a, o)
        activo &= ~term
    feats = construir_features(env, d.entradas(env))
    return env, np.flatnonzero(np_(activo)), feats


def _referencia(d, env, b):
    """Columnas 6–13 de la fila b con loops de Python (definición literal del docstring del encoder)."""
    T, est, p95 = d.T, d.est, d.p95
    i, h, t = int(env.current_node[b]), int(env.start_node[b]), float(env.time_elapsed[b])
    dow0 = int(env.start_dow[b])
    clip = LOADS_EXPECTED_CLIP
    out = np.zeros((N, 8))
    for j in range(N):
        espera = j == i
        termina = j == h and not espera
        tj = t + T[i, j]
        Tjh = 0.0 if j == h else T[j, h]
        dow_j = (dow0 + int(tj // 14)) % 7
        out[j, 0] = Tjh / MAX_DURATION
        out[j, 1] = np.clip((MAX_DURATION - tj - Tjh) / MAX_DURATION, 0, 1)
        if j != h:
            out[j, 2] = np.clip(est.G[dow_j, j, h] / p95, -1, 1)
            out[j, 3] = min(est.L[dow_j, j, h], clip) / clip
        if termina:
            continue
        F = [l for l in range(N) if l not in (i, j, h) and tj + T[j, l] + T[l, h] <= MAX_DURATION]
        if F:
            out[j, 4] = np.clip(max(est.P1[dow_j, j, l] * est.G[dow_j, j, l] for l in F) / p95, -1, 1)
            out[j, 5] = np.mean([min(est.L[dow_j, j, l], clip) / clip for l in F])
        out[j, 6] = len(F) / N
        out[j, 7] = est.A[dow_j, j] / ACEPTACION_A_MAX
    return out


# ── Features por nodo ────────────────────────────────────────────────────────


def test_features_del_modelo_coinciden_con_calculo_con_loops(d10):
    _columnas_de_continuacion_coinciden_con_referencia_con_loops(d10)
    _aristas_coinciden_con_referencia_con_loops(d10)
    _columnas_del_tablero_de_hoy_coinciden_con_referencia_con_loops(d10)


def _columnas_de_continuacion_coinciden_con_referencia_con_loops(d10):
    env, activas, f = _estados(d10, pasos=2, semilla=2)
    assert len(activas) > 0
    for b in activas[:15]:
        np.testing.assert_allclose(np_(f["node_feats"][b, :, CONT]), _referencia(d10, env, b), atol=1e-6)


def _referencia_hoy(d, env, b):
    """Columnas 14–17 (tablero de hoy) de la fila b con loops, leyendo el escenario y las tablas por día directamente."""
    T, p95, clip = d.T, d.p95, LOADS_EXPECTED_CLIP
    i, h, t = int(env.current_node[b]), int(env.start_node[b]), float(env.time_elapsed[b])
    dia = int(env.current_day[b])
    cargas = np_(env.escenarios.loads[b, dia - int(env.escenarios.dia0[b])])
    p50 = np_(env.escenarios.cuant[b, dia - int(env.escenarios.dia0[b]), :, :, 2]).astype(np.float64)
    G = p50 * d.dist - np_(env.costo)
    out = np.zeros((N, 4))
    for j in range(N):
        espera = j == i
        if j != h:
            out[j, 2] = min(cargas[j, h], clip) / clip
            out[j, 3] = np.clip(G[j, h] / p95, -1, 1)
        if j == h and not espera:
            continue
        tj = t + T[i, j]
        F = [l for l in range(N) if l not in (i, j, h) and tj + T[j, l] + T[l, h] <= MAX_DURATION]
        if F:
            out[j, 0] = np.mean([min(cargas[j, l], clip) / clip for l in F])
            con = [G[j, l] for l in F if cargas[j, l] > 0]
            out[j, 1] = np.clip(max(con) / p95, -1, 1) if con else 0.0
    return out


def _referencia_aristas(d, env, b):
    """Features de arista (build_edge_features_batch) de la fila b con loops, leyendo el escenario directamente."""
    T, est, p95, clip = d.T, d.est, d.p95, LOADS_EXPECTED_CLIP
    i, h, t = int(env.current_node[b]), int(env.start_node[b]), float(env.time_elapsed[b])
    dow0 = int(env.start_dow[b])
    dia = int(env.current_day[b])
    cargas = np_(env.escenarios.loads[b, dia - int(env.escenarios.dia0[b])])
    G_hoy = np_(env.escenarios.cuant[b, dia - int(env.escenarios.dia0[b]), :, :, 2]).astype(np.float64) * d.dist - np_(env.costo)
    out = np.zeros((N, N, N_EDGE_FEATURES))
    for j in range(N):
        tj = t + T[i, j]
        dow_j = (dow0 + int(tj // 14)) % 7
        for l in range(N):
            out[j, l, 5] = float(l == h)
            if j == l:
                continue
            Tlh = 0.0 if l == h else T[l, h]
            out[j, l, 0] = T[j, l] / MAX_DURATION
            out[j, l, 1] = float(tj + T[j, l] + Tlh <= MAX_DURATION)
            out[j, l, 2] = min(cargas[j, l], clip) / clip
            out[j, l, 3] = np.clip(G_hoy[j, l] / p95, -1, 1)
            out[j, l, 4] = np.clip(est.P1[dow_j, j, l] * est.G[dow_j, j, l] / p95, -1, 1)
    return out


def _aristas_coinciden_con_referencia_con_loops(d10):
    env, activas, f = _estados(d10, pasos=2, semilla=22)
    ar = f["aristas"]
    assert ar.shape == (60, N, N, N_EDGE_FEATURES) and torch.isfinite(ar).all()
    for b in activas[:8]:
        np.testing.assert_allclose(np_(ar[b]), _referencia_aristas(d10, env, b), atol=1e-5)


def _columnas_del_tablero_de_hoy_coinciden_con_referencia_con_loops(d10):
    env, activas, f = _estados(d10, pasos=2, semilla=12)
    assert len(activas) > 0
    hoy = np_(f["node_feats"][:, :, HOY])
    assert hoy[..., [0, 2]].min() >= 0 and hoy[..., [0, 2]].max() <= 1
    assert hoy[..., [1, 3]].min() >= -1 and hoy[..., [1, 3]].max() <= 1
    assert (hoy[..., 0] > 0).any() and (hoy[..., 1] != 0).any()
    for b in activas[:15]:
        np.testing.assert_allclose(hoy[b], _referencia_hoy(d10, env, b), atol=1e-5)


def test_lanes_sin_regreso_posible_quedan_fuera_del_conjunto_factible():
    """Con N = 4: ir de j a l = 2 y volver a casa pasa del tiempo máximo, así que su valor (enorme) no cuenta."""
    T = np.full((4, 4), 10.0)
    np.fill_diagonal(T, 0.0)
    T[2, 0] = 70.0
    G = np.zeros((7, 4, 4))
    G[:, 1, 2], G[:, 1, 3] = 100.0, 20.0
    est = EstadisticasLane(L=np.full((7, 4, 4), 5.0), P1=np.ones((7, 4, 4)), G=G, A=np.full((7, 4), -3.0)).a(DEVICE)
    z = torch.zeros(1, dtype=torch.long, device=DEVICE)
    cargas = torch.zeros(1, 4, 4, dtype=torch.int32, device=DEVICE)
    cargas[0, 1, 2], cargas[0, 1, 3], cargas[0, 1, 0] = 9, 3, 7                 # hoy: 1→2 (sin vuelta), 1→3, 1→casa
    margen = torch.zeros(1, 4, 4, dtype=torch.float64, device=DEVICE)
    margen[0, 1, 2], margen[0, 1, 3], margen[0, 1, 0] = 500.0, 30.0, -40.0
    f = np_(build_continuation_features_batch(z, z, torch.zeros(1, device=DEVICE), z,
                                              torch.as_tensor(T, device=DEVICE), est, MAX_DURATION, 100.0,
                                              cargas, margen, z)[0])
    assert f[1, 4] == pytest.approx(0.2) and f[1, 6] == pytest.approx(1 / 4)
    assert f[1, 5] == pytest.approx(5.0 / LOADS_EXPECTED_CLIP)
    assert f[1, 7] == pytest.approx(-3.0 / ACEPTACION_A_MAX)                      # ubicación negativa: feature negativo
    assert f[1, 8] == pytest.approx(3.0 / LOADS_EXPECTED_CLIP) and f[1, 9] == pytest.approx(0.3)   # solo F_1 = {3}
    assert f[1, 10] == pytest.approx(7.0 / LOADS_EXPECTED_CLIP) and f[1, 11] == pytest.approx(-0.4)
    assert (f[0, 10:12] == 0).all()                                               # casa: sin lane de regreso
    # Régimen de hoy (L = 5 en las 16 lanes, 19 cargas en total, todas saliendo de 1).
    assert f[0, 12] == pytest.approx(np.log(20.0 / 81.0) / 2, abs=1e-6) and (f[:, 12] == f[0, 12]).all()
    assert f[1, 13] == pytest.approx(np.log(20.0 / 21.0) / 2, abs=1e-6)
    assert f[1, 14] == pytest.approx(5.0 * 20.0 / 21.0 / LOADS_EXPECTED_CLIP, abs=1e-6)


# ── Decoder ──────────────────────────────────────────────────────────────────

def _decisiones(d):
    agent = agente_chico(N)
    env, _, f = _estados(d, B=32, pasos=0, semilla=2)
    with torch.no_grad():
        h, emb = contexto_agente(agent, f)
    mask = env.opciones_validas.any(-1)
    return agent, h, emb, mask, f["opciones"], f["node_feats"][..., COT_COLS]


def test_act_respeta_las_opciones_validas_y_logprob_es_la_suma(d10):
    agent, h, emb, mask, op, cot = _decisiones(d10)
    B = h.shape[0]
    filas = torch.arange(B, device=DEVICE)
    with torch.no_grad():
        j, o, lp, h_j, h_o = agent.decoder.act_cotizacion(h, emb, mask, op, cot)
        assert op[filas, j, o].all()
        lp2, _, _, wl, _ = agent.decoder.evaluate_cotizacion(h, emb, mask, op, cot, j, o)
        assert wl.shape == (B, 2)
        torch.testing.assert_close(lp, lp2)
        logits, glimpse = agent.decoder._logits_y_glimpse(h, emb, ~mask)
        lp_j = torch.log_softmax(logits, -1)[filas, j]
        lp_o = agent.decoder._dist_precio(h, glimpse, emb, j, op, cot).log_prob(o)
        torch.testing.assert_close(lp, lp_j + lp_o, atol=1e-5, rtol=1e-5)
        assert (h_j >= 0).all() and (h_o >= 0).all()
        jg, og = agent.decoder.greedy_cotizacion(h, emb, mask, op, cot)
        assert op[filas, jg, og].all()
        # con una sola opción válida, log π(o | j) = 0
        solo = torch.zeros_like(op)
        jj = mask.float().argmax(dim=-1)
        solo[filas, jj, OPCION_VACIO] = True
        lp_o = agent.decoder._dist_precio(h, glimpse, emb, jj, solo, cot).log_prob(
            torch.full((B,), OPCION_VACIO, device=DEVICE))
        torch.testing.assert_close(lp_o, torch.zeros(B, device=DEVICE), atol=1e-6, rtol=0)


# ── Rollout greedy (escenario sintético: 1 h por arco) ───────────────────────

NS, MAX_SYN = 9, 30.0


@pytest.fixture(scope="module")
def sint():
    s = escenario_sintetico(NS, precio=5.0, dist=10.0, a=0.0, b=1.0)
    r = np.random.RandomState(0)
    s["est"] = EstadisticasLane(L=r.uniform(0, 30, (7, NS, NS)), P1=r.uniform(0, 1, (7, NS, NS)),
                                G=r.uniform(-50, 200, (7, NS, NS)), A=r.uniform(-3, 3, (7, NS)))
    s["agent"] = agente_chico(NS)
    return s


def _rollout(s, registrar=True):
    env = VectorRoutingEnv(s["T"], s["dist"], s["diesel"], s["mercado"], device=DEVICE, max_duration=MAX_SYN)
    entradas = EntradasAgente.crear(env, None, s["est"], 1.0, max_duration=MAX_SYN)
    escenarios = s["mercado"].escenarios(s["loads"], NS, semilla=100, u_min=0.25)          # con a = 0 y b = 1, u_comp = U ≥ 0.25 > 0.1: p10 gana siempre
    return greedy_rollout(s["agent"], env, escenarios, np.arange(NS), entradas, registrar=registrar)


def _nunca_vuelve_antes(agent):
    """Cotiza p10 en una lane que no vaya a casa mientras haya una; si no, vuelve: obliga a que el tiempo cierre el ciclo."""
    starts = torch.arange(NS, device=DEVICE)

    def pick(h_t, embeddings, mask_t, opciones_t, cot_t):
        rows = torch.arange(mask_t.shape[0], device=DEVICE)
        cotizable = opciones_t[:, :, :-1].any(dim=-1) & mask_t.bool()
        cotizable[rows, starts] = False
        casa = torch.zeros_like(cotizable)
        casa[rows, starts] = True
        j = torch.where(cotizable.any(dim=1, keepdim=True), cotizable, casa & mask_t.bool()).float().argmax(dim=1)
        return j, opciones_t[rows, j].float().argmax(dim=1)
    return pick


def test_greedy_cierra_el_ciclo_o_falla_en_caso_sintetico(sint):
    _greedy_cierra_o_falla(sint)
    with pytest.MonkeyPatch.context() as mp2:
        _si_la_politica_nunca_quiere_volver_cierra_el_tiempo_y_el_margen_es_la_suma(sint, mp2)


def _greedy_cierra_o_falla(sint):
    res = _rollout(sint)
    assert bool(res.valid.any())
    for s, r, ok, e, raw in zip(range(NS), res.rutas(), np_(res.valid), np_(res.env_reward), np_(res.raw_reward)):
        if ok:
            assert r[0] == r[-1] == s
        else:                                                   # margen recorrido + la penalización
            assert e == pytest.approx(raw / REWARD_SCALE_FACTOR + TIME_VIOLATION_PENALTY, abs=1e-4)
    assert (res.n_ganadas <= res.n_cotizaciones).all()


def _si_la_politica_nunca_quiere_volver_cierra_el_tiempo_y_el_margen_es_la_suma(sint, monkeypatch):
    monkeypatch.setattr(sint["agent"].decoder, "greedy_cotizacion", _nunca_vuelve_antes(sint["agent"]))
    d, c, p = sint["dist"], sint["diesel"], 5.0 * (1.0 + U_NIVELES_ARR[0])
    res = _rollout(sint)
    assert bool(res.valid.all()) and all(len(r) - 1 > NS and r[0] == r[-1] for r in res.rutas())
    assert torch.equal(res.n_ganadas, res.n_cotizaciones)
    viajo, opciones = np_(res.pasos["viajo"]), np_(res.pasos["opciones"])
    for e, (r, raw) in enumerate(zip(res.rutas(), np_(res.raw_reward))):
        con_carga = opciones[viajo[:, e], e] != OPCION_VACIO       # al límite de tiempo la vuelta puede ir vacía
        assert con_carga[:-1].all()
        assert raw == pytest.approx(sum(float(lane_reward(p, int(g), d[a, b], c[a, b]))
                                        for a, b, g in zip(r[:-1], r[1:], con_carga)))


# ── Entradas de regreso a casa (config.FEATURES_REGRESO) ─────────────────────

def _referencia_regreso(d, env, b, t):
    """Con loops: por destino j ≠ casa, (cotizaciones del regreso j→casa que caben / máximo por visita, probabilidad de
    conseguir carga de vuelta con ellas cotizando la mediana)."""
    T, est = d.T, d.est
    i, h = int(env.current_node[b]), int(env.start_node[b])
    dow0 = int(env.start_dow[b])
    cargas = np_(env.cargas_hoy[b])
    out = np.zeros((N, 2))
    for j in range(N):
        if j == h:
            continue
        tj = t + T[i, j]
        n = int(np.clip(np.floor((MAX_DURATION - tj - T[j, h]) / COTIZACION_HORAS + 1e-6), 0, COTIZACIONES_MAX_POR_NODO))
        dow_j = (dow0 + int(tj // 14)) % 7
        p = 1.0 / (1.0 + np.exp(-est.A[dow_j, j]))
        if int(tj // 14) == int(t // 14):                        # mismo día de mercado: el tablero de hoy
            P = 1.0 - (1.0 - p) ** min(n, cargas[j, h])
        else:                                                     # otro día: P(hay cargas) y cargas dado que hay
            p1 = est.P1[dow_j, j, h]
            P = p1 * (1.0 - (1.0 - p) ** min(n, est.L[dow_j, j, h] / p1)) if p1 > 0 else 0.0
        out[j] = n / COTIZACIONES_MAX_POR_NODO, P
    return out


def _regreso(d, env, t):
    from model.encoder import build_return_features_batch
    return np_(build_return_features_batch(env.current_node, env.start_node, t, env.start_dow, env.T,
                                           d.entradas(env).est, MAX_DURATION, env.cargas_hoy))


def test_entradas_de_regreso_a_casa_coinciden_con_calculo_con_loops(d10):
    _entradas_de_regreso_coinciden_con_referencia_con_loops(d10)
    _entradas_de_regreso_distinguen_cuartos_de_hora(d10)


def _entradas_de_regreso_coinciden_con_referencia_con_loops(d10):
    env, activas, _ = _estados(d10, pasos=2, semilla=41)
    horas = np.random.default_rng(41).uniform(0, MAX_DURATION, size=env.B)       # tiempos variados: con y sin holgura
    horas[::3] = np_(env.time_elapsed)[::3]
    t = torch.as_tensor(horas, dtype=torch.float64, device=DEVICE)
    got = _regreso(d10, env, t)
    assert got.shape == (env.B, N, 2) and got.min() >= 0 and got.max() <= 1
    ref = np.stack([_referencia_regreso(d10, env, b, float(horas[b])) for b in range(env.B)])
    np.testing.assert_allclose(got, ref, atol=1e-6)
    assert (ref[..., 0] == 0).any() and ((ref[..., 0] > 0) & (ref[..., 0] < 1)).any() and ref[..., 1].max() > 0.5


def _entradas_de_regreso_distinguen_cuartos_de_hora(d10):
    env, _, _ = _estados(d10, pasos=0, semilla=42)
    i, h = int(env.current_node[0]), int(env.start_node[0])
    j = next(x for x in range(N) if x not in (i, h))
    justo = MAX_DURATION - d10.T[i, j] - d10.T[j, h]
    for holgura, caben in ((0.24, 0), (0.25, 1), (0.74, 2), (4.99, 19), (5.0, 20), (30.0, 20)):
        t = torch.full((env.B,), justo - holgura, dtype=torch.float64, device=DEVICE)
        assert _regreso(d10, env, t)[0, j, 0] == pytest.approx(caben / COTIZACIONES_MAX_POR_NODO), holgura


# ── Puntero atrapado (saturación del tanh) ───────────────────────────────────


def test_penalizacion_cuando_el_puntero_queda_atrapado(d10):
    _penalizacion_de_atasco_solo_con_todos_los_validos_saturados_del_mismo_lado()
    with pytest.MonkeyPatch.context() as mp2:
        _con_el_puntero_atrapado_la_politica_no_da_gradiente_y_la_penalizacion_si(d10, mp2)


def _penalizacion_de_atasco_solo_con_todos_los_validos_saturados_del_mismo_lado():
    from model.decoder import penalizacion_atasco
    s = torch.tensor([[8.0, 7.0, -9.0],       # válidos 0 y 1, los dos arriba: atrapada
                      [-8.0, -7.0, 9.0],      # válidos 0 y 1, los dos abajo: atrapada
                      [8.0, -7.0, 0.0],       # saturados de lados distintos: sana
                      [8.0, 1.0, 8.0],        # uno en la zona viva: sana
                      [8.0, 9.0, 9.0]],       # un solo válido: no hay nada que decidir
                     requires_grad=True)
    validos = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    pen = penalizacion_atasco(s, validos, 3.0)
    torch.testing.assert_close(pen.detach(), torch.tensor([(25.0 + 16.0) / 2, (25.0 + 16.0) / 2, 0.0, 0.0, 0.0]))
    pen.sum().backward()
    assert (s.grad[0, :2] > 0).all() and (s.grad[1, :2] < 0).all()        # el descenso los trae hacia el umbral
    assert s.grad[0, 2] == 0 and (s.grad[2:] == 0).all()                  # los inválidos y las filas sanas, nada


def _con_el_puntero_atrapado_la_politica_no_da_gradiente_y_la_penalizacion_si(d10, monkeypatch):
    agent, h, emb, mask, op, cot = _decisiones(d10)
    B = h.shape[0]
    with torch.no_grad():
        j, o, *_ = agent.decoder.act_cotizacion(h, emb, mask, op, cot)
    original = agent.decoder.pointer.puntajes
    monkeypatch.setattr(agent.decoder.pointer, "puntajes", lambda c, e: original(c, e) * 1e-3 + 40.0)
    W = agent.decoder.pointer.W_q.weight
    lp, h_j, _, _, atasco = agent.decoder.evaluate_cotizacion(h, emb, mask, op, cot, j, o)
    varias = mask.sum(-1) >= 2
    assert atasco.shape == (B,) and varias.any() and (atasco[varias] > 0).all() and (atasco[~varias] == 0).all()
    g_politica = torch.autograd.grad(lp.sum() + h_j.sum(), W, retain_graph=True, allow_unused=True)[0]
    assert g_politica is None or float(g_politica.abs().max()) == 0.0
    assert float(torch.autograd.grad(atasco.sum(), W)[0].abs().max()) > 0
