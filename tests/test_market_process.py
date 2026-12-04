"""
test_market_process.py
======================
Proceso exógeno de cargas y tarifas (market_process.py) y su ajuste:

  · Escenarios sorteados en el dispositivo: formas, tipos, reproducibles con la semilla del generador
  · cargas Gamma-Poisson (= NegBin): P(al menos una) = la de las estadísticas del agente
  · tablas por día: precios dentro de los cuantiles del día usado, niveles monótonos, ubicación a y pendiente b de la aceptación
  · a0, b y γ del mercado: actualizan las tablas ya creadas en el sitio y entran a la firma
  · estadísticas por lane del agente: solo días de entrenamiento, parámetros de aceptación de config
  · firma y parámetros guardados del ajuste
  · media m: promedio de los 7 días anteriores ajustado por día de la semana
  · split temporal: la media m y el día más cercano con cargas no cruzan entre entrenamiento, validación y prueba;
    el ajuste guardado es de los TRAIN_DAYS actuales
"""

import copy

import torch  # noqa: F401
import numpy as np
import pytest

from config import (TRAIN_START, TRAIN_DAYS, TEST_START, MARKET_DIAS_EPISODIO, MARKET_VENTANA_M,
                    COTIZACIONES_MAX_POR_NODO, DEVICE, periodos, ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA,
                    ACEPTACION_A_MIN, ACEPTACION_A_MAX)
from conftest import generador, escenarios_sim
from mercado.fit_market_process import estimar_m, params_path
from mercado.market_process import MarketProcess, asegurar_parametros, _CLAVES_AJUSTE
from problem_data import cargar_dias_mercado
from pricing import N_NIVELES, indice_nivel, lane_cost_row, precios_niveles, ubicacion_aceptacion

N = 10


# ── Escenarios simulados ─────────────────────────────────────────────────────────

def test_escenarios_formas_tipos_y_reproducibles(d10):
    mp = d10.market
    a = escenarios_sim(mp, 40, semilla=3)
    b = escenarios_sim(mp, 40, semilla=3)
    c = escenarios_sim(mp, 40, semilla=4)
    D, C = MARKET_DIAS_EPISODIO, COTIZACIONES_MAX_POR_NODO
    assert a.loads.shape == (40, D, N, N) and a.loads.dtype == torch.int32 and int(a.loads.min()) >= 0
    assert a.clave.shape == (40, 2) and a.clave.dtype == torch.long and 0 <= int(a.clave.min()) and int(a.clave.max()) < 2**32
    assert a.dia_max == TRAIN_DAYS - 1
    for x, y in ((a.loads, b.loads), (a.clave, b.clave)):
        assert torch.equal(x, y)
    assert not torch.equal(a.clave, c.clave)
    sub = a.tomar(np.array([3, 3, 0]))
    assert sub.B == 3 and torch.equal(sub.loads[0], sub.loads[1]) and torch.equal(sub.clave[2], a.clave[0])


def test_p1_del_agente_es_la_frecuencia_del_generador(d10):
    """P(al menos una carga) de las estadísticas del agente es la que producen los escenarios simulados."""
    mp, est = d10.market, d10.est
    k = 2
    dias = mp.dias_train_por_dow(k)
    reps = 400
    m = mp.sortear_escenarios(np.repeat(dias, reps), 1, TRAIN_DAYS - 1, generador(7))
    freq = (m.loads[:, 0] > 0).double().mean(dim=0).cpu().numpy()
    np.testing.assert_allclose(est.P1[k], freq, atol=0.03)


# ── Oferta de los competidores: generador por contador ───────────────────────

def test_threefry_reproduce_los_vectores_de_random123():
    """Vectores de prueba publicados de threefry2x32 con 20 rondas (Random123, kat_vectors; el generador de jax)."""
    from mercado.market_process import threefry2x32
    casos = [((0, 0, 0, 0), (0x6b200159, 0x99ba4efe)),
             ((0xffffffff,) * 4, (0x1cb996fc, 0xbb002be7)),
             ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xc4923a9c, 0x483df7a0))]
    for entrada, salida in casos:
        x = threefry2x32(*(torch.tensor([v], dtype=torch.long, device=DEVICE) for v in entrada))
        assert (int(x[0]), int(x[1])) == salida


def test_uniformes_de_los_competidores(d10):
    """El uniforme de cada competidor es una función de la clave del escenario y de (paso, origen, destino, carga):
    uniforme en [0, 1), distinto al cambiar cualquiera de los cinco, sin correlación entre vecinos, igual al repetir o
    tomar episodios y sin ningún tensor guardado por carga."""
    esc = escenarios_sim(d10.market, 60, semilla=3)
    D, C, dev = MARKET_DIAS_EPISODIO, COTIZACIONES_MAX_POR_NODO, esc.loads.device
    ejes = [torch.arange(n, device=dev) for n in (60, D, N, N, C)]
    rejilla = [x.reshape([-1 if k == i else 1 for k in range(5)]) for i, x in enumerate(ejes)]
    u = esc.uniforme_competidor(*rejilla)
    assert u.shape == (60, D, N, N, C) and u.dtype == torch.float64 and float(u.min()) >= 0 and float(u.max()) < 1
    n = u.numel()
    assert abs(float(u.mean()) - 0.5) < 4 / np.sqrt(12 * n) and abs(float(u.var()) - 1 / 12) < 1e-3
    cubetas = torch.histc(u.float(), bins=50, min=0, max=1).double()
    assert float(((cubetas - n / 50) ** 2 / (n / 50)).sum()) < 100                  # chi² con 49 grados de libertad
    c = u - u.mean()
    for eje in range(5):
        vecinos = (c.narrow(eje, 0, c.shape[eje] - 1) * c.narrow(eje, 1, c.shape[eje] - 1)).mean() / u.var()
        assert abs(float(vecinos)) < 0.02, eje
        assert not torch.equal(u.select(eje, 0), u.select(eje, 1))
    assert torch.unique(u).numel() > 0.999 * n
    assert torch.equal(u, escenarios_sim(d10.market, 60, semilla=3).uniforme_competidor(*rejilla))
    sub = esc.tomar(np.array([7, 7]))
    assert torch.equal(sub.uniforme_competidor(rejilla[0][:2], *rejilla[1:]), u[[7, 7]])
    assert not hasattr(esc, "u")


# ── Tablas por día ───────────────────────────────────────────────────────────

def test_tablas_por_dia(d10):
    mp = d10.market
    t = mp.tensores(DEVICE)
    D = mp.num_dias_total
    assert "precios" not in t and t["cuant"].shape == (D, N, N, 6)
    assert t["ltr"].shape == (D, N) and t["indice"].shape == (D, N) and t["dow"].shape == (D,)
    assert "m" not in t and t["b"].ndim == 0 and t["b"].dtype == torch.float64 and t["b"].device.type == t["ltr"].device.type
    assert float(t["b"]) == ACEPTACION_B
    assert (t["cuant"].diff(dim=-1) >= -1e-9).all()
    np.testing.assert_allclose(t["ltr"].cpu().numpy(), mp.ltr_hub)
    assert (float(t["a0"]), float(t["gamma"]), t["ltr_ref"]) == (ACEPTACION_A0, ACEPTACION_GAMMA, mp.ltr_ref)
    a = mp.ubicacion(mp.ltr_hub)
    assert np.isfinite(a).all() and a.min() >= ACEPTACION_A_MIN and a.max() <= ACEPTACION_A_MAX
    np.testing.assert_allclose(a, ubicacion_aceptacion(mp.ltr_hub, mp.ltr_ref, ACEPTACION_A0, ACEPTACION_GAMMA))
    dia = TRAIN_START + 3
    assert (t["cuant"] > 0).all()
    np.testing.assert_allclose(t["indice"].cpu().numpy(), mp.indice_historico(0, None))
    # Los cuantiles son los del propio día si la lane tuvo cargas, si no los del día más cercano con cargas.
    rng = np.random.default_rng(0)
    for _ in range(20):
        dia, i = int(rng.integers(TRAIN_START, TRAIN_DAYS)), int(rng.integers(0, N))
        dp = mp._dia_precio(dia, np.array([i]))[0]
        np.testing.assert_allclose(t["cuant"][dia, i, :, 0].cpu().numpy(), mp._q["min"][dp, i, np.arange(N)])


def test_fijar_la_creencia_separa_creencia_y_mundo_y_actualiza_en_el_sitio(d10):
    mp = d10.market
    t = mp.tensores(DEVICE)
    claves = ("a0", "b", "gamma", "a0_creida", "b_creida", "gamma_creida")
    ptrs = {k: t[k].data_ptr() for k in claves}
    mundo0 = (mp.a0, mp.b, mp.gamma)
    try:
        mp.fijar_creencia(ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA)
        mp.a0, mp.b, mp.gamma = 0.5, 2.0, 1.5                    # solo cambia el mundo
        assert mp.creencia == (ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA) and (mp.a0, mp.b, mp.gamma) == (0.5, 2.0, 1.5)
        assert [float(t[k]) for k in claves] == [0.5, 2.0, 1.5, ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA]
        assert {k: t[k].data_ptr() for k in ptrs} == ptrs and mp.tensores(DEVICE) is t
        np.testing.assert_allclose(mp.ubicacion(mp.ltr_hub),     # ubicacion() es la de la creencia
                                   ubicacion_aceptacion(mp.ltr_hub, mp.ltr_ref, ACEPTACION_A0, ACEPTACION_GAMMA))
        mp.soltar_creencia()                                     # vuelve a seguir al mundo
        assert mp.creencia == (0.5, 2.0, 1.5) and [float(t[k]) for k in claves[3:]] == [0.5, 2.0, 1.5]
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0


def test_las_firmas_distinguen_creencia_y_mundo(d10):
    """firma_params incluye ambos juegos; firma_creencia (la clave de la tabla de B3) solo la creencia vigente."""
    mp = d10.market
    base_p, base_c = mp.firma_params(), mp.firma_creencia()
    mundo0 = (mp.a0, mp.b, mp.gamma)
    try:
        mp.b = mundo0[1] + 0.5                                   # creencia suelta: sigue al mundo, cambian las dos
        assert mp.firma_params() != base_p and mp.firma_creencia() != base_c
        mp.b = mundo0[1]
        mp.gamma = mundo0[2] + 0.5
        assert mp.firma_params() != base_p and mp.firma_creencia() != base_c
        mp.gamma = mundo0[2]
        mp.fijar_creencia(*mundo0)
        fija_p, fija_c = mp.firma_params(), mp.firma_creencia()
        mp.a0 = mundo0[0] + 0.5                                  # con la creencia fija, el mundo no cambia la clave de B3
        assert mp.firma_params() != fija_p and mp.firma_creencia() == fija_c
        mp.a0 = mundo0[0]
        mp.fijar_creencia(mundo0[0] + 0.5, mundo0[1], mundo0[2])  # y la creencia sí
        assert mp.firma_creencia() != fija_c and mp.firma_params() != fija_p
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0
    assert mp.firma_params() == base_p and mp.firma_creencia() == base_c


@pytest.mark.lento
def test_la_firma_cambia_con_los_parametros_del_mercado(d10):
    """La tabla V de B3 y el caché de la evaluación se recalculan solos si cambian los datos del mercado."""
    from baselines.dp_relajada import _firma
    from config import UBDP_DT_HORAS, UBDP_S, UBDP_SEED
    mp = d10.market
    T = np.ones((N, N))
    args = (T, T, T, UBDP_S, UBDP_DT_HORAS, UBDP_SEED)
    base, f0 = mp.firma_params(), _firma(mp, *args)
    assert MarketProcess(N).firma_params() == base
    for campo in _CLAVES_AJUSTE:
        otro = copy.copy(mp)
        otro._params_blob = dict(mp._params_blob)
        val = mp._params_blob[campo]
        otro._params_blob[campo] = val + (1 if np.issubdtype(val.dtype, np.integer) else 0.01)
        assert otro.firma_params() != base and _firma(otro, *args) != f0, campo
    otro = copy.copy(mp)
    otro.count_loads = mp.count_loads + 1
    assert otro.firma_params() != base


# ── Estadísticas por lane del agente ─────────────────────────────────────────

def test_estadisticas_forma_rangos_y_solo_dias_de_entrenamiento(d10):
    est, mp = d10.est, d10.market
    assert est.L.shape == est.P1.shape == est.G.shape == (7, N, N) and est.A.shape == (7, N)
    for x in (est.L, est.P1, est.G, est.A):
        assert np.isfinite(x).all()
    assert est.L.min() >= 0 and 0 <= est.P1.min() and est.P1.max() <= 1
    assert est.A.min() >= ACEPTACION_A_MIN and est.A.max() <= ACEPTACION_A_MAX
    costo = lane_cost_row(d10.dist, d10.diesel)
    for k in range(7):
        dias = mp.dias_train_por_dow(k)
        assert TRAIN_START <= dias.min() and dias.max() < TRAIN_DAYS
        np.testing.assert_allclose(est.L[k], mp._m_stack[dias].mean(axis=0))
        q = np.mean([mp.cuantiles_dia(int(x)) for x in dias], axis=0)
        np.testing.assert_allclose(est.G[k], precios_niveles(q)[..., indice_nivel(0.5)] * d10.dist - costo,
                                   rtol=1e-5, atol=1e-3)
        ltr = np.concatenate([mp.ltr_muestras(x) for x in dias])
        np.testing.assert_allclose(est.A[k], ubicacion_aceptacion(ltr, mp.ltr_ref, ACEPTACION_A0,
                                                                  ACEPTACION_GAMMA).mean(axis=0))
    a0, b, gamma = mp.a0, mp.b, mp.gamma
    try:
        mp.fijar_creencia(a0, b, gamma)
        mp.a0, mp.b, mp.gamma = a0 + 1.0, 2.0 * b, 2.0 * gamma   # sensibilidad: cambia el mundo, el agente no se entera
        otra = mp.estadisticas_dow(d10.dist, d10.diesel)
        np.testing.assert_array_equal(otra.A, est.A)
        mp.fijar_creencia(a0 + 1.0, b, 2.0 * gamma)              # en cambio, A es la de la creencia
        con_otra_creencia = mp.estadisticas_dow(d10.dist, d10.diesel)
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = a0, b, gamma
    assert not np.allclose(con_otra_creencia.A, est.A)
    for k in range(7):
        dias = mp.dias_train_por_dow(k)
        ltr = np.concatenate([mp.ltr_muestras(x) for x in dias])
        np.testing.assert_allclose(con_otra_creencia.A[k], ubicacion_aceptacion(
            ltr, mp.ltr_ref, a0 + 1.0, 2.0 * gamma).mean(axis=0))


# ── Ajuste ───────────────────────────────────────────────────────────────────

def test_media_m_es_el_promedio_de_los_7_dias_anteriores_ajustado_por_dia_de_semana():
    D, n = 30, 3
    rng = np.random.default_rng(0)
    y = rng.poisson(6, size=(D, n, n)).astype(np.float64)
    dow = (np.arange(D) + 2) % 7
    f_w = np.linspace(0.6, 1.4, 7)
    f_w = f_w / f_w.mean()
    m = estimar_m(y, dow, f_w)
    aj = y / f_w[dow][:, None, None]
    assert MARKET_VENTANA_M == 7
    for d in (7, 12, 29):                                        # ventana completa: días d-7 … d-1, sin el propio día
        np.testing.assert_allclose(m[d], f_w[dow[d]] * aj[d - 7:d].mean(axis=0))
    np.testing.assert_allclose(m[3], f_w[dow[3]] * aj[0:3].mean(axis=0))      # borde: los anteriores disponibles
    np.testing.assert_allclose(m[0], f_w[dow[0]] * aj[1:8].mean(axis=0))      # día 0: los 7 siguientes
    y2 = y.copy()
    y2[10] += 100.0                                              # el valor de un día no entra a su propia m
    m2 = estimar_m(y2, dow, f_w)
    np.testing.assert_allclose(m2[10], m[10])
    assert (m2[11:18] > m[11:18]).all() and np.allclose(m2[18:], m[18:])      # sí a la de los 7 días siguientes


def test_parametros_guardados_usan_solo_dias_de_entrenamiento():
    asegurar_parametros()
    with np.load(params_path()) as z:
        assert len(z["dias_usados"]) == TRAIN_DAYS - TRAIN_START
        assert np.array_equal(z["dias_usados"], np.arange(TRAIN_START, TRAIN_DAYS))
        assert int(z["train_days"]) == TRAIN_DAYS and int(z["train_start"]) == TRAIN_START


# ── Split temporal ───────────────────────────────────────────────────────────

def test_media_m_se_calcula_dentro_de_cada_periodo(d10):
    """La ventana de 7 días anteriores de m no cruza de un período a otro: la m de cada período es la que se obtiene con
    solo los días de ese período (p. ej. la del 1 de septiembre no ve las cargas de agosto)."""
    mp = d10.market
    dow = mp.dia_semana(np.arange(mp.num_dias_total))
    for ini, fin in periodos(mp.num_dias_total).values():
        solo = estimar_m(mp.count_loads[ini:fin], dow[ini:fin], mp.f_w)
        np.testing.assert_allclose(mp._m_stack[ini:fin], solo)
    # cambiar las cargas de validación y prueba no mueve la m de entrenamiento
    otras = mp.count_loads.copy()
    otras[TRAIN_DAYS:] = otras[TRAIN_DAYS:] * 3 + 1
    m_otra = estimar_m(otras, dow, mp.f_w, por_periodo=True)
    np.testing.assert_allclose(m_otra[:TRAIN_DAYS], mp._m_stack[:TRAIN_DAYS])


def test_dia_cercano_con_cargas_no_sale_de_su_periodo(d10):
    mp = d10.market
    D = mp.num_dias_total
    per = np.searchsorted([TRAIN_DAYS, TEST_START], np.arange(D), side="right")      # 0 train, 1 val, 2 test
    dc = mp._dia_cercano
    valido = dc >= 0
    assert (per[np.where(valido, dc, 0)] == per[:, None, None])[valido].all()


# ── Load-to-truck recalculado con las cargas sorteadas ───────────────────────

def _cargas_hub_reales():
    """(D, N) cargas publicadas de cada hub hacia los 194 destinos, sin la lane a sí mismo."""
    todas = cargar_dias_mercado()["count_loads"].astype(np.float64)
    n = todas.shape[1]
    todas[:, np.arange(n), np.arange(n)] = 0.0
    return todas.sum(axis=2)[:, :N]


@pytest.mark.lento
def test_ltr_del_escenario_escala_con_las_cargas_sorteadas_del_hub(d10):
    """LTR* = LTR real × cargas sorteadas del hub / cargas reales del hub (hacia los 194 destinos)."""
    mp = d10.market
    esc = escenarios_sim(mp, 200, semilla=5)
    D = MARKET_DIAS_EPISODIO
    assert esc.ltr.shape == (200, D, N)
    dias = np.minimum(esc.dia0.cpu().numpy()[:, None] + np.arange(D)[None, :], esc.dia_max)     # (B, D)
    real, tot = mp.ltr_hub[dias], _cargas_hub_reales()[dias]                                    # (B, D, N)
    ok = (real > 0) & (tot > 0)
    sorteadas = esc.ltr.cpu().numpy()[ok] / real[ok] * tot[ok]                                  # total del hub implícito
    np.testing.assert_allclose(sorteadas, np.round(sorteadas), atol=1e-6)                       # es una suma de cargas
    en_red = esc.loads.cpu().numpy().astype(np.float64)
    en_red[:, :, np.arange(N), np.arange(N)] = 0.0
    en_red = en_red.sum(axis=3)[ok]
    assert (np.round(sorteadas) >= en_red).all() and (np.round(sorteadas) > en_red).mean() > 0.9   # + el resto del país
    np.testing.assert_array_equal(esc.ltr.cpu().numpy()[tot == 0], real[tot == 0])
    sub = esc.tomar(np.array([3, 3]))
    assert torch.equal(sub.ltr[0], esc.ltr[3]) and torch.equal(sub.ltr[1], esc.ltr[3])


@pytest.mark.lento
def test_total_sorteado_del_hub_tiene_la_media_del_generador(d10):
    mp = d10.market
    dia, reps = TRAIN_START + 20, 3000
    esc = mp.sortear_escenarios(np.full(reps, dia), 1, TRAIN_DAYS - 1, generador(11))
    tot = _cargas_hub_reales()[dia]
    sorteadas = (esc.ltr[:, 0].cpu().numpy() / mp.ltr_hub[dia] * tot).mean(axis=0)
    dias = cargar_dias_mercado()
    dow = (mp.fechas.astype("datetime64[D]").astype(np.int64) + 3) % 7
    m = estimar_m(dias["count_loads"], dow, mp.f_w, por_periodo=True)[dia]
    np.fill_diagonal(m, 0.0)
    con = tot > 0                                            # sin cargas reales, LTR* = LTR real
    np.testing.assert_allclose(sorteadas[con], m.sum(axis=1)[:N][con], rtol=0.05)
    # Las muestras de las políticas (tablas de B2, estadísticas del agente) son del mismo sorteo, con semilla fija.
    x, y = mp.ltr_muestras(dia), mp.ltr_muestras(dia)
    assert x.shape[1] == N and np.array_equal(x, y)
    np.testing.assert_allclose(x.mean(axis=0), esc.ltr[:, 0].mean(dim=0).cpu().numpy(), rtol=0.1)


# ── Precios del escenario: remuestreo del día con las cargas sorteadas ───────

def test_cuantiles_del_escenario_se_remuestrean_con_las_cargas(d10):
    """Cada escenario recalcula los 6 cuantiles del día con una muestra de n* precios de la distribución real."""
    mp, reps, dia = d10.market, 2000, TRAIN_START + 20
    esc = mp.sortear_escenarios(np.full(reps, dia), 1, TRAIN_DAYS - 1, generador(13))
    real = mp.tensores(DEVICE)["cuant"][dia]                                   # (N, N, 6)
    c = esc.cuant[:, 0].double()
    assert esc.cuant.shape == (reps, 1, N, N, 6)
    assert (c.diff(dim=-1) >= -1e-5).all()                                     # ordenados
    assert (c >= real[..., :1] - 1e-5).all() and (c <= real[..., -1:] + 1e-5).all()
    sin = esc.loads[:, 0] == 0
    np.testing.assert_allclose(c[sin].cpu().numpy(), real.expand(reps, N, N, 6)[sin].cpu().numpy(), rtol=1e-6)
    np.testing.assert_allclose(c[..., [0, 5]].cpu().numpy(), real.expand(reps, N, N, 6)[..., [0, 5]].cpu().numpy(),
                               rtol=1e-6)                                   # mínimo y máximo, los reales
    # Lanes con dispersión: la mediana varía entre escenarios, queda centrada en la real y varía menos con más cargas.
    carga = esc.loads[:, 0].double().mean(dim=0)
    util = ((real[..., 3] - real[..., 1]) > 0.2) & (carga > 1) & ~torch.eye(N, dtype=torch.bool, device=DEVICE)
    med = c[..., 2]
    assert (med[:, util].std(dim=0) > 0).all()
    abajo = ((med < real[..., 2]).double() * (~sin)).sum(dim=0) / (~sin).sum(dim=0).clamp_min(1)
    assert abs(float(abajo[util].mean()) - 0.5) < 0.05
    rel = med.std(dim=0) / (real[..., 3] - real[..., 1]).clamp_min(1e-9)
    pocas, muchas = util & (carga < 12), util & (carga > 60)
    if bool(pocas.any()) and bool(muchas.any()):
        assert float(rel[muchas].mean()) < 0.7 * float(rel[pocas].mean())
    sub = esc.tomar(np.array([3, 3]))
    assert torch.equal(sub.cuant[0], esc.cuant[3]) and torch.equal(sub.cuant[1], esc.cuant[3])


def test_el_entorno_y_ub_im_cobran_los_precios_del_escenario(d10):
    from evaluation import escenarios_ub_im
    mp = d10.market
    esc = escenarios_sim(mp, 12, semilla=9)
    env = d10.env()
    env.reset(esc, np.arange(12) % N)
    c = esc.cuant.cpu().numpy().astype(np.float64)
    for b in range(12):
        i = int(env.current_node[b])
        np.testing.assert_allclose(env.precios_row[b].cpu().numpy(), precios_niveles(c[b, 0, i]), rtol=1e-6)
        np.testing.assert_allclose(env.margen_hoy[b].cpu().numpy(),
                                   c[b, 0, :, :, 2] * d10.dist - lane_cost_row(d10.dist, d10.diesel), rtol=1e-4, atol=0.05)
    np.testing.assert_allclose(escenarios_ub_im(mp, esc)[1].cpu().numpy(), precios_niveles(c), rtol=1e-6)


@pytest.mark.lento
def test_remuestreo_dirichlet_sin_minimo_de_cargas(d10):
    """q1, q2, q3 y p90 del escenario caen en percentiles Dirichlet de concentración n + 1: centrados en los reales,
    con desviación √(p(1−p)/(n+2)) desde n = 1; mínimo y máximo quedan en los reales."""
    mp, V, dia = d10.market, 20000, TRAIN_START + 20
    real = mp.cuantiles_dia(dia)                                               # (N, N, 6)
    i, j = np.unravel_index(np.argmax(np.diff(real, axis=-1).min(axis=-1)), (N, N))   # lane con todos los tramos > 0
    assert np.diff(real[i, j]).min() > 0
    for n in (1, 5, 100):
        c = mp.sortear_cuantiles(dia, np.full((V, N, N), n), np.random.default_rng(n))[:, i, j]
        np.testing.assert_allclose(c[:, 0], real[i, j, 0])
        np.testing.assert_allclose(c[:, 5], real[i, j, 5])
        u = np.interp(c[:, 1:5], real[i, j], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])     # percentil real en que cae cada uno
        p = np.array([0.25, 0.5, 0.75, 0.9])
        np.testing.assert_allclose(u.mean(axis=0), p, atol=0.01)
        np.testing.assert_allclose(u.std(axis=0), np.sqrt(p * (1 - p) / (n + 2)), rtol=0.05)


def test_sortear_escenarios_en_los_mismos_tensores(d10):
    """sortear_escenarios(salida=...) escribe el sorteo en los tensores de `salida` (sin reservar otros) y da lo mismo
    que sortear de nuevo."""
    mp = d10.market
    dias = np.arange(TRAIN_START, TRAIN_START + 5)
    a = mp.sortear_escenarios(dias, 6, TRAIN_DAYS - 1, generador(1))
    tensores = (a.loads, a.clave, a.dia0, a.ltr, a.cuant)
    b = mp.sortear_escenarios(dias + 3, 6, TRAIN_DAYS - 1, generador(2), salida=a)
    nuevo = mp.sortear_escenarios(dias + 3, 6, TRAIN_DAYS - 1, generador(2))
    assert all(x is y for x, y in zip(tensores, (b.loads, b.clave, b.dia0, b.ltr, b.cuant)))
    for c in ("loads", "clave", "dia0", "ltr", "cuant"):
        assert torch.equal(getattr(b, c), getattr(nuevo, c)), c
    assert b.dia_max == nuevo.dia_max
    with pytest.raises(ValueError):
        mp.sortear_escenarios(dias[:3], 6, TRAIN_DAYS - 1, generador(3), salida=a)
