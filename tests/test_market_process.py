"""
test_market_process.py
======================
Proceso exógeno de cargas y tarifas (market_process.py) y su ajuste:

  · Escenarios sorteados en el dispositivo: formas, tipos, reproducibles con la semilla del generador
  · cargas Gamma-Poisson (= NegBin): P(al menos una) = la de las estadísticas del agente
  · creencia fija: separa la creencia del agente del mundo que sortea el entorno
  · estadísticas por lane del agente: solo días de entrenamiento, parámetros de aceptación de config
  · split temporal: la media m y el día más cercano con cargas no cruzan entre entrenamiento, validación y prueba;
    el ajuste guardado es de los TRAIN_DAYS actuales
  · remuestreo Dirichlet de los cuantiles
"""


import torch  # noqa: F401
import numpy as np
import pytest

from config import (TRAIN_START, TRAIN_DAYS, TEST_START, MARKET_DIAS_EPISODIO, periodos, ACEPTACION_A0,
                    ACEPTACION_GAMMA, ACEPTACION_A_MIN, ACEPTACION_A_MAX)
from conftest import generador, escenarios_sim
from mercado.fit_market_process import estimar_m, params_path
from mercado.market_process import asegurar_parametros
from pricing import indice_nivel, lane_cost_row, precios_niveles, ubicacion_aceptacion

N = 10


# ── Escenarios simulados ─────────────────────────────────────────────────────────

def test_escenarios_tienen_forma_y_tipo_correctos_y_son_reproducibles(d10):
    mp = d10.market
    a = escenarios_sim(mp, 40, semilla=3)
    b = escenarios_sim(mp, 40, semilla=3)
    c = escenarios_sim(mp, 40, semilla=4)
    D = MARKET_DIAS_EPISODIO
    assert a.loads.shape == (40, D, N, N) and a.loads.dtype == torch.int32 and int(a.loads.min()) >= 0
    assert a.clave.shape == (40, 2) and a.clave.dtype == torch.long and 0 <= int(a.clave.min()) and int(a.clave.max()) < 2**32
    assert a.dia_max == TRAIN_DAYS - 1
    for x, y in ((a.loads, b.loads), (a.clave, b.clave)):
        assert torch.equal(x, y)
    assert not torch.equal(a.clave, c.clave)
    sub = a.tomar(np.array([3, 3, 0]))
    assert sub.B == 3 and torch.equal(sub.loads[0], sub.loads[1]) and torch.equal(sub.clave[2], a.clave[0])


def test_probabilidad_de_carga_del_agente_coincide_con_el_generador(d10):
    """P(al menos una carga) de las estadísticas del agente es la que producen los escenarios simulados."""
    mp, est = d10.market, d10.est
    k = 2
    dias = mp.dias_train_por_dow(k)
    reps = 400
    m = mp.sortear_escenarios(np.repeat(dias, reps), 1, TRAIN_DAYS - 1, generador(7))
    freq = (m.loads[:, 0] > 0).double().mean(dim=0).cpu().numpy()
    np.testing.assert_allclose(est.P1[k], freq, atol=0.03)


# ── Tablas por día ───────────────────────────────────────────────────────────


# ── Estadísticas por lane del agente ─────────────────────────────────────────

def test_estadisticas_tienen_forma_y_rangos_correctos_y_usan_solo_entrenamiento(d10):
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

def test_no_hay_fuga_de_datos_entre_periodos(d10):
    _media_m_se_calcula_dentro_de_cada_periodo(d10)
    _dia_cercano_con_cargas_no_sale_de_su_periodo(d10)
    _parametros_guardados_usan_solo_dias_de_entrenamiento()


def _parametros_guardados_usan_solo_dias_de_entrenamiento():
    asegurar_parametros()
    with np.load(params_path()) as z:
        assert len(z["dias_usados"]) == TRAIN_DAYS - TRAIN_START
        assert np.array_equal(z["dias_usados"], np.arange(TRAIN_START, TRAIN_DAYS))
        assert int(z["train_days"]) == TRAIN_DAYS and int(z["train_start"]) == TRAIN_START


# ── Split temporal ───────────────────────────────────────────────────────────

def _media_m_se_calcula_dentro_de_cada_periodo(d10):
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


def _dia_cercano_con_cargas_no_sale_de_su_periodo(d10):
    mp = d10.market
    D = mp.num_dias_total
    per = np.searchsorted([TRAIN_DAYS, TEST_START], np.arange(D), side="right")      # 0 train, 1 val, 2 test
    dc = mp._dia_cercano
    valido = dc >= 0
    assert (per[np.where(valido, dc, 0)] == per[:, None, None])[valido].all()


# ── Precios del escenario: remuestreo del día con las cargas sorteadas ───────


@pytest.mark.lento
def test_remuestreo_dirichlet_conserva_extremos_y_centra_los_cuantiles(d10):
    """q1, q2, q3 y p90 del escenario caen en percentiles Dirichlet de concentración n + 1: centrados en los reales,
    con desviación √(p(1−p)/(n+2)) desde n = 1; mínimo y máximo quedan en los reales."""
    mp, V, dia = d10.market, 20000, TRAIN_START + 20
    real = mp.cuantiles_dia(dia)                                               # (N, N, 6)
    i, j = np.unravel_index(np.argmax(np.diff(real, axis=-1).min(axis=-1)), (N, N))   # lane con todos los tramos > 0
    assert np.diff(real[i, j]).min() > 0
    for n in (1, 5, 100):
        g = torch.Generator().manual_seed(n)
        c = mp.sortear_cuantiles(torch.tensor([dia]), torch.full((1, V, N, N), float(n)), g)[0, :, i, j].numpy()
        np.testing.assert_allclose(c[:, 0], real[i, j, 0])
        np.testing.assert_allclose(c[:, 5], real[i, j, 5])
        u = np.interp(c[:, 1:5], real[i, j], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])     # percentil real en que cae cada uno
        p = np.array([0.25, 0.5, 0.75, 0.9])
        np.testing.assert_allclose(u.mean(axis=0), p, atol=0.01)
        np.testing.assert_allclose(u.std(axis=0), np.sqrt(p * (1 - p) / (n + 2)), rtol=0.05)
