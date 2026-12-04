"""
test_env.py
===========
VectorRoutingEnv (routing_env.py) con cotización y reposicionamiento (no hay acción de esperar), en tensores:

  · máscara = opciones_validas.any(-1); niveles solo en lanes j ≠ i con carga cotizable; VACÍO a j ≠ i solo
    para reposicionarse (≤ REPOSICION_MAX_MILLAS) o volver a casa desde un intermedio; el self-loop (j = i) nunca es una jugada
  · ganar con el nivel k ⇔ u_k < u_comp
  · un rechazo avanza COTIZACION_HORAS, no mueve el camión, deja el tablero igual y pierde UNA carga
    (la siguiente tiene su propio competidor); con COTIZACIONES_MAX_POR_NODO rechazos solo quedan VACÍO
  · sin jugadas en reset() ⇒ no sale (margen 0, válido); sin jugadas después ⇒ el ciclo falla
  · margen = Σ lane_reward con el precio cotizado; todos los episodios terminan
  · el tablero es el del escenario (no depende de las acciones): índice, día de la semana, margen a la mediana
  · revisitas: un intermedio ya recorrido sigue disponible
"""

import numpy as np
import pytest
import torch

from config import (COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO, MAX_DURATION,
                    TIME_VIOLATION_PENALTY, DEVICE)
from conftest import (EscenariosFijos, accion_al_azar, correr_al_azar, escenario_sintetico, escenarios_sim,
                      primera_opcion, uniformes)
from pricing import N_NIVELES, U_NIVELES_ARR, percentil_competidor, ubicacion_aceptacion
from problem_data import lane_reward
from routing_env import OPCION_VACIO, VectorRoutingEnv

N = 10
B = 64
U = torch.as_tensor(U_NIVELES_ARR, device=DEVICE)


def np_(x):
    return x.detach().cpu().numpy()


def _reset(d, B=B, semilla=0, nodos=None):
    env = d.env()
    escenarios = escenarios_sim(d.market, B, semilla=semilla)
    nodos = np.arange(B) % N if nodos is None else nodos
    masks = env.reset(escenarios, nodos)
    return env, escenarios, masks


def _nivel_que_gana(env, b, j):
    """El nivel más bajo que gana la lane j de la fila b (conociendo el competidor), o None."""
    ok = np_(env.opciones_validas[b, j, :N_NIVELES]) & (U_NIVELES_ARR < float(env.u_comp_row[b, j]))
    return int(np.flatnonzero(ok)[0]) if ok.any() else None


def _alejarse_de_casa(env, T):
    """Un paso en que cada fila que puede gana una lane a un intermedio (la más cercana donde algún nivel gana).
    Devuelve las filas que quedaron en un intermedio."""
    a, o = (np_(x).copy() for x in primera_opcion(env))
    op = np_(env.opciones_validas)
    cur, casa = np_(env.current_node), np_(env.start_node)
    for b in range(env.B):
        i = cur[b]
        for j in np.argsort(T[i]):
            if j != casa[b] and (k := _nivel_que_gana(env, b, j)) is not None:
                a[b], o[b] = j, k
                break
    env.step(torch.as_tensor(a, device=DEVICE), torch.as_tensor(o, device=DEVICE))
    fuera = np.flatnonzero(np_(env.active) & (np_(env.current_node) != casa))
    assert len(fuera) > env.B // 4, "pocas filas llegaron a un nodo intermedio"
    return fuera


def _lane_rechazable(env, b):
    """Destino j ≠ i con cotización válida donde el nivel más alto pierde, o None."""
    op, u = np_(env.opciones_validas[b]), np_(env.u_comp_row[b])
    i = int(env.current_node[b])
    for j in range(env.num_nodes):
        if j != i and op[j, N_NIVELES - 1] and u[j] <= U_NIVELES_ARR[-1]:
            return j
    return None


def _paso_rechazando(env, filas=None):
    """Un step() donde cada fila (de `filas`, o activa) con una lane rechazable cotiza ahí el nivel más alto (y
    pierde); el resto toma su primera opción válida. Devuelve (casos, estado previo, salida)."""
    a, o = (np_(x).copy() for x in primera_opcion(env))
    casos = []
    for b in (np.flatnonzero(np_(env.active)) if filas is None else filas):
        j = _lane_rechazable(env, b)
        if j is not None:
            a[b], o[b] = j, N_NIVELES - 1
            casos.append((b, j))
    antes = dict(nodo=np_(env.current_node).copy(), t=np_(env.time_elapsed).copy(),
                 precios=np_(env.precios_row).copy(), loads=np_(env.current_loads_row).copy(),
                 perdidas=np_(env.perdidas).copy())
    salida = env.step(torch.as_tensor(a, device=DEVICE), torch.as_tensor(o, device=DEVICE))
    return casos, antes, salida


# ── Máscara y opciones ───────────────────────────────────────────────────────

def test_mascara_es_alguna_opcion_valida(d10):
    env, _, masks = _reset(d10)
    op, act = np_(env.opciones_validas), np_(env.active)
    assert op.shape == (B, N, N_NIVELES + 1) and masks.dtype == torch.bool
    np.testing.assert_array_equal(np_(masks)[act], op[act].any(axis=-1))
    filas, i = np.arange(B), np_(env.current_node)
    assert not (op[:, :, :N_NIVELES].any(-1) & ~(np_(env.current_loads_row) > 0))[act].any()   # niveles: con carga
    assert not op[filas, i, :N_NIVELES].any()                                                  # ni en el self-loop
    assert not op[filas, i, OPCION_VACIO][act].any()       # ni VACÍO en el self-loop: no hay acción de esperar
    vacio_otro = op[:, :, OPCION_VACIO]
    assert not vacio_otro[act].any()                       # en casa, VACÍO a otro nodo solo para reposicionarse…
    assert not np_(env._reposicion).any()                  # …y a 10 nodos ningún par está a ≤ 300 mi


def test_sin_salida_es_exogeno_y_valido(d10):
    """La casa 9 a 10 nodos (ida y vuelta mínima 72.7 h): sin carga cotizable no tiene ninguna jugada."""
    env, _, _ = _reset(d10, B=200, nodos=np.full(200, 9), semilla=5)
    sin, act = np_(env.sin_salida), np_(env.active)
    assert sin.any() and not sin.all()
    assert not act[sin].any() and act[~sin].all() and not np_(env.last_time_violation).any()


def test_en_nodo_intermedio_vacio_solo_hacia_casa(d10):
    env, _, _ = _reset(d10)
    fuera = _alejarse_de_casa(env, d10.T)
    op = np_(env.opciones_validas)
    for b in fuera:
        h, i = int(env.start_node[b]), int(env.current_node[b])
        vacio = set(np.flatnonzero(op[b, :, OPCION_VACIO]))
        assert h in vacio and vacio <= {h}


# ── Ganar y perder ───────────────────────────────────────────────────────────

def test_gana_si_y_solo_si_queda_bajo_el_competidor(d10):
    env, _, _ = _reset(d10)
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    a, o = accion_al_azar(env, gen)
    u_comp = env.u_comp_row[torch.arange(B, device=DEVICE), a].clone()
    act = env.active.clone()
    env.step(a, o)
    cot = act & (o < N_NIVELES)
    assert cot.any()
    esperado = U[o.clamp(max=N_NIVELES - 1)] < u_comp
    assert torch.equal(env.last_gano[cot], esperado[cot]) and torch.equal(env.last_cotizo[act], cot[act])


def _verificar_rechazo(env, T, casos, antes, salida):
    rewards, terminated, _ = (np_(x) for x in salida)
    op = np_(env.opciones_validas)
    for b, j in casos:
        assert env.last_cotizo[b] and not env.last_gano[b]
        assert int(env.current_node[b]) == antes["nodo"][b]                                  # no se mueve
        assert float(env.time_elapsed[b]) == pytest.approx(antes["t"][b] + COTIZACION_HORAS)
        assert float(env.last_raw_reward[b]) == 0.0
        if terminated[b]:
            continue
        assert rewards[b] == 0.0
        np.testing.assert_array_equal(np_(env.precios_row[b]), antes["precios"][b])          # mismo tablero
        np.testing.assert_array_equal(np_(env.current_loads_row[b]), antes["loads"][b])
        assert int(env.perdidas[b, j]) == antes["perdidas"][b, j] + 1                       # se pierde UNA carga
        if antes["loads"][b, j] <= int(env.perdidas[b, j]) or int(env.n_rechazos[b]) >= COTIZACIONES_MAX_POR_NODO:
            assert not op[b, j, :N_NIVELES].any()
        i, h = antes["nodo"][b], int(env.start_node[b])
        assert op[b, j, OPCION_VACIO] == (j == h and i != h)                                 # sin reposicionar a 10 nodos


def test_rechazo_en_casa_y_en_nodo_intermedio(d10):
    env, _, _ = _reset(d10)
    casos, antes, salida = _paso_rechazando(env)
    assert len(casos) > B // 4
    _verificar_rechazo(env, d10.T, casos, antes, salida)
    assert all(int(env.n_rechazos[b]) == 1 for b, _ in casos if env.active[b])
    # la carga siguiente de la lane tiene su propio competidor
    vistos = 0
    for b, j in casos:
        if not env.active[b]:
            continue
        assert float(env.u_comp_row[b, j]) == float(env.u_comp_cargas[b, j, 1])
        vistos += float(env.u_comp_cargas[b, j, 0]) != float(env.u_comp_cargas[b, j, 1])
        assert int(env.intentos[b, j]) == min(antes["loads"][b, j] - 1, COTIZACIONES_MAX_POR_NODO - 1)
    assert vistos
    env, _, _ = _reset(d10, semilla=1)
    fuera = _alejarse_de_casa(env, d10.T)
    casos, antes, salida = _paso_rechazando(env, fuera)
    assert casos, "ninguna fila tiene una lane donde el nivel más alto pierda"
    _verificar_rechazo(env, d10.T, casos, antes, salida)


def test_tope_de_cotizaciones_en_nodo_intermedio(d10):
    env, _, _ = _reset(d10)
    fuera = _alejarse_de_casa(env, d10.T)
    env._n_rechazos[torch.as_tensor(fuera, device=DEVICE)] = COTIZACIONES_MAX_POR_NODO
    masks = env._compute_masks()
    for b in fuera:
        op, h = np_(env.opciones_validas[b]), int(env.start_node[b])
        assert not op[:, :N_NIVELES].any() and op[h, OPCION_VACIO] and masks[b, h]


# ── Fallar ───────────────────────────────────────────────────────────────────

def test_quedarse_sin_jugadas_despues_es_falla(d10):
    """Casa 9 (ida y vuelta mínima 72.7 h): si tenía carga cotizable y la pierde, no puede esperar ni
    reposicionarse: el ciclo falla con la penalización (no es 'no sale')."""
    env, _, _ = _reset(d10, B=200, nodos=np.full(200, 9), semilla=5)
    filas = [b for b in np.flatnonzero(np_(env.active)) if _lane_rechazable(env, b) is not None]
    assert filas
    fallan = []
    for _ in range(COTIZACIONES_MAX_POR_NODO):
        casos, _, (rewards, terminated, _) = _paso_rechazando(env, [b for b in filas if env.active[b]])
        for b, _j in casos:
            if terminated[b] and int(env.step_count[b]) == 0:
                assert env.last_time_violation[b] and not env.sin_salida[b]
                assert float(rewards[b]) == pytest.approx(TIME_VIOLATION_PENALTY)
                fallan.append(b)
    assert fallan


# ── Episodios completos ──────────────────────────────────────────────────────

def _episodio_al_azar(d, env, escenarios, nodos, semilla=11):
    """Corre episodios al azar; devuelve (margen por fila, margen recalculado a mano, filas activas al final)."""
    n = escenarios.B
    margen, a_mano = np.zeros(n), np.zeros(n)

    def al_paso(env, a, o, activo):
        al_paso.previo = (np_(env.current_node).copy(), np_(env.precios_row).copy(), np_(a), np_(o), np_(activo))

    def despues():
        i_, p_, a_, o_, act = al_paso.previo
        margen[act] += np_(env.last_raw_reward)[act]
        for b in np.flatnonzero(act):
            i, j, o = i_[b], a_[b], o_[b]
            if o == OPCION_VACIO and i != j:
                a_mano[b] += lane_reward(0.0, 0, d.dist[i, j], d.diesel[i, j])
            elif o < OPCION_VACIO and env.last_gano[b]:
                a_mano[b] += lane_reward(p_[b, j, o], 1, d.dist[i, j], d.diesel[i, j])

    env.reset(escenarios, nodos)
    gen = torch.Generator(device=DEVICE).manual_seed(semilla)
    activo = env.active.clone()
    for _ in range(env.max_steps):
        if not bool(activo.any()):
            break
        a, o = accion_al_azar(env, gen)
        al_paso(env, a, o, activo)
        _, term, _ = env.step(a, o)
        despues()
        activo &= ~term
    return margen, a_mano, activo


def test_margen_es_suma_de_lane_reward_y_todos_terminan(d10):
    env = d10.env()
    escenarios = escenarios_sim(d10.market, B, semilla=2)
    margen, a_mano, activo = _episodio_al_azar(d10, env, escenarios, np.arange(B) % N)
    np.testing.assert_allclose(margen, a_mano)
    assert not activo.any() and (np_(env.time_elapsed) <= MAX_DURATION + 24).all()


def test_el_tablero_es_el_del_escenario_y_no_depende_de_las_acciones(d10):
    """En cada llegada el entorno lee la fila [b, día − dia0, i] del escenario: cargas y competidores (u → u_comp con el a
    del día y el b del mercado), el índice y el LTR del día y el margen a la mediana; dos políticas distintas ven lo mismo. El día es el
    de la visita, aunque los rechazos hayan pasado el reloj al día siguiente."""
    mp, tab = d10.market, d10.market.tensores(DEVICE)
    escenarios = escenarios_sim(mp, 30, semilla=6)
    for semilla in (1, 2):
        def al_paso(env, a, o, activo):
            for b in np.flatnonzero(np_(activo))[:10]:
                dia, i = int(env.current_day[b]), int(env.current_node[b])
                slot = dia - int(escenarios.dia0[b])
                np.testing.assert_array_equal(np_(env.current_loads_row[b]), np_(escenarios.loads[b, slot, i]))
                ltr = float(escenarios.ltr[b, slot, i])
                a_dia, b_mercado = float(ubicacion_aceptacion(ltr, mp.ltr_ref, mp.a0, mp.gamma)), float(tab["b"])
                assert float(env.ltr_actual[b]) == pytest.approx(ltr)
                np.testing.assert_allclose(np_(env.u_comp_cargas[b]),
                                           percentil_competidor(uniformes(escenarios, b, slot, i), a_dia, b_mercado))
                np.testing.assert_array_equal(np_(env.market_index[b]), np_(tab["indice"][dia]))
                assert float(env.ubicacion[b]) == pytest.approx(a_dia) and float(env.pendiente) == b_mercado
                esperado = lane_reward(np_(env.rate_row_obs[b]), np_(env.current_loads_row[b]), d10.dist[i],
                                       d10.diesel[i]).astype(np.float32)
                esperado[i] = 0.0                                                # self-loop (no es una jugada): margen 0
                np.testing.assert_array_equal(np_(env.reward_rows[b]), esperado)
                avance = int(env.dias_desde_salida[b])                       # el día de la visita, no el del reloj
                assert avance <= int(float(env.time_elapsed[b]) // 14) and dia == min(int(escenarios.dia0[b]) + avance,
                                                                                    escenarios.dia_max)
                assert int(env.current_dow[b]) == (int(tab["dow"][int(escenarios.dia0[b])]) + avance) % 7
        correr_al_azar(d10.env(), escenarios, np.arange(30) % N, semilla=semilla, al_paso=al_paso)


def test_el_sorteo_usa_el_mundo_y_el_agente_observa_la_creencia(d10):
    """Con la creencia fija en el caso base y otro mundo: ganar (u_comp) y el precio del competidor salen del mundo;
    `ubicacion` y `pendiente`, lo que leen las features y las políticas, son los de la creencia."""
    mp = d10.market
    mundo0 = (mp.a0, mp.b, mp.gamma)
    escenarios = escenarios_sim(mp, 8, semilla=3)
    try:
        mp.fijar_creencia(*mundo0)
        mp.a0, mp.b = 0.5, 2.0
        env = d10.env()
        env.reset(escenarios, np.arange(8) % N)
        tab = mp.tensores(DEVICE)
        for b in range(8):
            dia, i = int(env.current_day[b]), int(env.current_node[b])
            slot = dia - int(escenarios.dia0[b])
            u = uniformes(escenarios, b, slot, i)
            a_mundo = float(ubicacion_aceptacion(float(escenarios.ltr[b, slot, i]), mp.ltr_ref, 0.5, mp.gamma))
            np.testing.assert_allclose(np_(env.u_comp_cargas[b]), percentil_competidor(u, a_mundo, 2.0))   # el mundo
            creida = float(ubicacion_aceptacion(float(escenarios.ltr[b, slot, i]), mp.ltr_ref, mundo0[0], mundo0[2]))
            assert float(env.ubicacion[b]) == pytest.approx(creida) and creida != float(env.ubicacion_real[b])
            assert float(env.ubicacion_real[b]) == pytest.approx(a_mundo)
        assert float(env.pendiente) == mundo0[1] and float(env.pendiente_real) == 2.0
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0

    # Con el entorno ya creado, cambiar market.b (el barrido) se ve en `pendiente` y en el sorteo del próximo tablero.
    env = d10.env()
    env.reset(escenarios, np.arange(8) % N)
    b0 = mp.b
    try:
        mp.b = 2.0 * b0
        assert float(env.pendiente) == 2.0 * b0
        env._revelar_tablero(torch.ones(8, dtype=torch.bool, device=DEVICE))
        tab = mp.tensores(DEVICE)
        for b in range(8):
            dia, i = int(env.current_day[b]), int(env.current_node[b])
            slot = dia - int(escenarios.dia0[b])
            np.testing.assert_allclose(np_(env.u_comp_cargas[b]),
                                       percentil_competidor(uniformes(escenarios, b, slot, i),
                                                            float(env.ubicacion_real[b]), 2.0 * b0))
    finally:
        mp.b = b0


def test_cotizacion_perdida_que_cruza_de_dia_no_cambia_el_dia_de_la_visita():
    """El camión llega a 1 a las 13.9 h (día 0) y pierde una cotización: el reloj pasa a 14.15 h (día 1), pero el
    tablero, el día, el día de la semana, el índice, el LTR y el tablero de la red siguen siendo los del día 0. Al
    viajar al nodo siguiente se revela el día nuevo."""
    n, D, C = 3, 6, COTIZACIONES_MAX_POR_NODO
    s = escenario_sintetico(n)
    T = np.full((n, n), 13.9)
    np.fill_diagonal(T, 0.0)
    mercado = s["mercado"]
    env = VectorRoutingEnv(T, s["dist"], s["diesel"], mercado, device=DEVICE)
    loads = torch.zeros((1, D, n, n), dtype=torch.int32, device=DEVICE)
    for d in range(D):
        loads[0, d] = d + 1                                                   # cada día, otro número de cargas
    loads[0, :, torch.arange(n), torch.arange(n)] = 0
    u = torch.zeros((1, D, n, n, C), device=DEVICE)                           # competidor u = 0: toda cotización pierde
    escenarios = EscenariosFijos(loads=loads, u_fijo=u, clave=torch.zeros((1, 2), dtype=torch.long, device=DEVICE), ltr=torch.full((1, D, n), 10.0, dtype=torch.float64, device=DEVICE),
                    cuant=mercado.tensores(DEVICE)["cuant"][:D].float()[None].contiguous(),
                    dia0=torch.zeros(1, dtype=torch.long, device=DEVICE), dia_max=D - 1)
    env.reset(escenarios, [0])
    tab = mercado.tensores(DEVICE)
    a = lambda x: torch.tensor([x], device=DEVICE)
    env.step(a(1), a(OPCION_VACIO))                                           # vacío a 1: llega a las 13.9 h
    assert float(env.time_elapsed[0]) == pytest.approx(13.9) and int(env.current_day[0]) == 0
    antes = dict(cargas=np_(env.current_loads_row[0]).copy(), hoy=np_(env.cargas_hoy[0]).copy(),
                 indice=np_(env.market_index[0]).copy(), dow=int(env.current_dow[0]), ltr=float(env.ltr_actual[0]))
    env.step(a(2), a(0))                                                      # cotiza 1→2 y pierde
    assert env.last_cotizo[0] and not env.last_gano[0]
    assert float(env.time_elapsed[0]) == pytest.approx(13.9 + COTIZACION_HORAS)   # el reloj ya está en el día 1
    assert int(env.current_day[0]) == 0 and int(env.dias_desde_salida[0]) == 0
    np.testing.assert_array_equal(np_(env.current_loads_row[0])[[0]], antes["cargas"][[0]])   # lane no cotizada igual
    np.testing.assert_array_equal(np_(env.cargas_hoy[0]), antes["hoy"])
    np.testing.assert_array_equal(np_(env.cargas_hoy[0]), np_(loads[0, 0]))
    np.testing.assert_array_equal(np_(env.market_index[0]), np_(tab["indice"][0]))
    np.testing.assert_array_equal(np_(env.market_index[0]), antes["indice"])
    assert int(env.current_dow[0]) == antes["dow"] and float(env.ltr_actual[0]) == antes["ltr"]
    env.step(a(2), a(OPCION_VACIO))                                           # vacío a 2: tablero del día nuevo
    assert float(env.time_elapsed[0]) == pytest.approx(13.9 + COTIZACION_HORAS + 13.9) and int(env.current_day[0]) == 2
    np.testing.assert_array_equal(np_(env.current_loads_row[0]), np_(loads[0, 2, 2]))
    np.testing.assert_array_equal(np_(env.cargas_hoy[0]), np_(loads[0, 2]))


# ── Revisitas (escenario sintético: 1 h por arco) ──

NS, MAX_SYN = 5, 30.0


@pytest.fixture(scope="module")
def sintetico():
    return escenario_sintetico(NS)


def _env_sint(s):
    return VectorRoutingEnv(s["T"], s["dist"], s["diesel"], s["mercado"], device=DEVICE, max_duration=MAX_SYN)


def _paso(env, a):
    """Viaja a `a` cotizando p10 (con u_min = 0.15 gana siempre)."""
    return env.step(torch.tensor([a], device=DEVICE), torch.tensor([0], device=DEVICE))


def test_mascara_permite_un_intermedio_ya_visitado(sintetico):
    s = sintetico
    env = _env_sint(s)
    m = env.reset(s["mercado"].escenarios(s["loads"], 1, u_min=0.15), [0])[0]
    assert not m[0] and m.any() and not env.opciones_validas[0, 0].any()                       # en casa: sin self-loop
    for a in (1, 2, 1, 3):                                         # 1 se recorre dos veces
        _, term, masks = _paso(env, a)
        assert not term[0] and env.last_gano[0]
        assert not masks[0, a]                                     # self-loop: no hay acción de esperar
        assert masks[0, 0]                                         # el retorno siempre disponible
        if a == 2:
            assert masks[0, 1]                                     # 1 ya fue recorrido y sigue disponible
    _, term, _ = _paso(env, 0)
    assert term[0]


def test_reset_con_copias_igual_que_repetir_los_escenarios(d10):
    """env.reset(..., copias=2): 2B filas sobre B escenarios sin duplicar sus tensores (rollout muestreado + greedy):
    la fila r usa el escenario r mod B y ve y recibe lo mismo que con los escenarios repetidos."""
    from conftest import accion_al_azar, escenarios_sim
    B = 8
    esc = escenarios_sim(d10.market, B, semilla=11)
    nodos = np.concatenate([np.arange(B) % 10, (np.arange(B) + 3) % 10])
    a, b = d10.env(), d10.env()
    ma = a.reset(esc.tomar(np.tile(np.arange(B), 2)), nodos)
    mb = b.reset(esc, nodos, copias=2)
    assert b.B == 2 * B and torch.equal(ma, mb) and b.escenarios.loads is esc.loads and b.escenarios.clave is esc.clave
    gen = torch.Generator(device=a.device).manual_seed(0)
    campos = ("cargas_hoy", "margen_hoy", "current_dow", "start_dow", "current_day", "market_index", "ltr_actual",
              "precios_row", "u_comp_cargas", "opciones_validas", "active")
    for _ in range(a.max_steps):
        if not bool(a.active.any()):
            break
        for c in campos:
            assert torch.equal(getattr(a, c), getattr(b, c)), c
        act, op = accion_al_azar(a, gen)
        ra, ta, _ = a.step(act, op)
        rb, tb, _ = b.step(act, op)
        assert torch.equal(ra, rb) and torch.equal(ta, tb)
    assert not bool(a.active.any())
