"""
test_pricing.py
===============
Modelo de mercado de la cotización (pricing.py):

  · aceptación logística P(ganar | u) = σ(a − b·logit(u)): cotas de a(LTR)
  · el sorteo del competidor u_comp = σ((logit(U) + a)/b) reproduce P(ganar) por frecuencia
  · niveles en los cuantiles, monótonos
  · reglas fijas: mediana y miope; la recursión de reintentos
  · las versiones en torch (entorno, features y DP en el dispositivo) dan lo mismo que las de numpy
"""

import numpy as np
import pytest
import torch

from config import (
    U_NIVELES, ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA, ACEPTACION_A_MIN, ACEPTACION_A_MAX,
)
from pricing import (
    LTR_MIN, N_NIVELES, U_NIVELES_ARR, gana, interp_cuantiles, interp_cuantiles_t, lane_cost_row,
    lane_cost_t, lane_reward_t, nivel_regla, percentil_competidor, percentil_competidor_t,
    precios_niveles, prob_ganar, prob_ganar_t, ubicacion_aceptacion, ubicacion_aceptacion_t, valor_reintentos,
    valor_reintentos_t,
)
from problem_data import lane_reward


@pytest.fixture
def cuantiles():
    return np.array([2.0, 3.0, 4.0, 5.0, 6.0, 8.0])          # min, q1, q2, q3, p90, max


# ── Aceptación logística ─────────────────────────────────────────────────────

@pytest.mark.parametrize("a,b", [(-1.1, 1.2), (1.5, 0.8)])
def test_el_sorteo_del_competidor_reproduce_prob_ganar(a, b):
    U = np.random.default_rng(1).random(2_000_000)
    u_comp = percentil_competidor(U, a, b)
    for u in U_NIVELES:
        assert abs(gana(u, u_comp).mean() - float(prob_ganar(u, a, b))) < 0.002


def test_ubicacion_respeta_cotas_y_crece_con_el_ltr():
    ref = 25.0
    ltr = np.array([0.5, 2.0, 10.0, 25.0, 100.0, 1e4])
    a = ubicacion_aceptacion(ltr, ref, ACEPTACION_A0, ACEPTACION_GAMMA)
    assert np.all(a >= ACEPTACION_A_MIN) and np.all(a <= ACEPTACION_A_MAX) and np.all(np.diff(a) >= 0)
    assert a[3] == pytest.approx(ACEPTACION_A0)                       # LTR = LTR_REF ⇒ a = a0
    assert ubicacion_aceptacion(1e12, ref, ACEPTACION_A0, ACEPTACION_GAMMA) == ACEPTACION_A_MAX
    assert ubicacion_aceptacion(1e-9, ref, 0.0, 5.0) == ACEPTACION_A_MIN
    assert ubicacion_aceptacion(0.0, ref, ACEPTACION_A0, ACEPTACION_GAMMA) == \
        ubicacion_aceptacion(LTR_MIN, ref, ACEPTACION_A0, ACEPTACION_GAMMA)   # hub sin dato ⇒ piso
    np.testing.assert_allclose(ubicacion_aceptacion(ltr, ref, -0.5, 0.0), -0.5)   # γ = 0: el LTR no importa


# ── Niveles de precio ────────────────────────────────────────────────────────

def test_niveles_en_los_cuantiles(cuantiles):
    p = precios_niveles(cuantiles)
    assert p.shape == (N_NIVELES,) and np.all(np.diff(p) >= 0)
    assert 2.0 < p[0] < 3.0                                            # u = 0.1 → entre min y q1
    assert p[list(U_NIVELES).index(0.5)] == pytest.approx(4.0)        # u = 0.5 → q2
    assert p[list(U_NIVELES).index(0.9)] == pytest.approx(6.0)        # u = 0.9 → p90
    p2 = precios_niveles(np.stack([cuantiles, cuantiles * 2]))
    np.testing.assert_allclose(p2[0], p)
    np.testing.assert_allclose(p2[1], 2 * p)


# ── Reglas fijas ─────────────────────────────────────────────────────────────

def test_regla_mediana_y_reglas_desconocidas(cuantiles):
    p = precios_niveles(cuantiles)
    a, b = ACEPTACION_A0, ACEPTACION_B
    assert U_NIVELES[int(nivel_regla("mediana", p, 500.0, 1500.0, a, b))] == 0.5
    with pytest.raises(ValueError):                                                    # regla desconocida
        nivel_regla("be_margen", p, 500.0, 1500.0, a, b)


def test_regla_miope_es_el_mejor_valor_esperado_del_tramo(cuantiles):
    p = precios_niveles(cuantiles)
    a, b = ACEPTACION_A0, ACEPTACION_B
    valor = [prob_ganar(u, a, b) * (p[k] * 600.0 - 600.0 * 2.9) for k, u in enumerate(U_NIVELES)]
    assert int(nivel_regla("miope", p, 600.0, 600.0 * 2.9, a, b)) == int(np.argmax(valor))
    # más difícil ganar (a menor) ⇒ la regla cotiza igual o más bajo
    assert int(nivel_regla("miope", p, 600.0, 1700.0, -4.0, b)) <= int(nivel_regla("miope", p, 600.0, 1700.0, 3.0, b))
    with pytest.raises(ValueError):
        nivel_regla("otra", p, 500.0, 1500.0, a, b)


def test_valor_reintentos_es_la_recursion_y_sube_con_los_intentos():
    P = prob_ganar(U_NIVELES_ARR, ACEPTACION_A0, ACEPTACION_B)
    margen = -50.0 + 300.0 * U_NIVELES_ARR
    for base in (0.0, -900.0):
        V, ks = valor_reintentos(P, margen, base, 4)
        v = base
        for a in range(1, 5):
            q = P * margen + (1 - P) * v
            assert ks[a - 1] == int(np.argmax(q))
            v = float(q.max())
            assert V[a] == pytest.approx(v)
        assert (np.diff(V) > 0).all() and (np.diff(ks) >= 0).all()      # más cargas por cotizar: más valor y más alto


# ── torch = numpy ────────────────────────────────────────────────────────────

def test_versiones_torch_coinciden_con_numpy():
    rng = np.random.default_rng(3)
    ltr = np.random.default_rng(2).uniform(0.0, 120.0, 200)
    a0_t, g_t = torch.tensor(-1.1, dtype=torch.float64), torch.tensor(0.9, dtype=torch.float64)
    torch.testing.assert_close(ubicacion_aceptacion_t(torch.as_tensor(ltr), 25.0, a0_t, g_t),
                               torch.as_tensor(ubicacion_aceptacion(ltr, 25.0, -1.1, 0.9)), rtol=0, atol=1e-6)
    q = np.sort(rng.uniform(1.5, 4.0, size=(50, 6)), axis=-1)
    u = rng.random(50)
    torch.testing.assert_close(interp_cuantiles_t(torch.as_tensor(u), torch.as_tensor(q)),
                               torch.as_tensor(interp_cuantiles(u, q)), rtol=1e-12, atol=1e-12)
    a = rng.uniform(-5.0, 5.0, size=50)
    b = torch.tensor(1.2, dtype=torch.float64)
    torch.testing.assert_close(prob_ganar_t(torch.as_tensor(u), torch.as_tensor(a), b),
                               torch.as_tensor(prob_ganar(u, a, 1.2)))
    torch.testing.assert_close(percentil_competidor_t(torch.as_tensor(u), torch.as_tensor(a), b),
                               torch.as_tensor(percentil_competidor(u, a, 1.2)))
    P = prob_ganar(U_NIVELES_ARR, a[:, None], 1.2)
    margen = rng.uniform(-300, 900, size=(50, N_NIVELES))
    base = rng.uniform(-500, 0, size=50)
    torch.testing.assert_close(
        valor_reintentos_t(torch.as_tensor(P), torch.as_tensor(margen), torch.as_tensor(base), 4),
        torch.as_tensor(valor_reintentos(P, margen, base, 4)[0]))
    dist = rng.uniform(50, 900, size=(8, 8))
    diesel = rng.uniform(3.5, 4.5, size=(8, 8)).astype(np.float32)
    rate = rng.uniform(1.5, 3.5, size=(8, 8))
    loads = rng.integers(0, 3, size=(8, 8))
    torch.testing.assert_close(lane_cost_t(torch.as_tensor(dist), torch.as_tensor(diesel)),
                               torch.as_tensor(lane_cost_row(dist, diesel)))
    np.testing.assert_array_equal(
        lane_reward_t(torch.as_tensor(rate), torch.as_tensor(loads), torch.as_tensor(dist),
                      torch.as_tensor(diesel)).numpy(),
        lane_reward(rate, loads, dist, diesel))
