"""
test_tablas_generador.py
========================
Las tablas que el agente y las líneas base "saben" del mercado (estadísticas por día de la semana y lane, disponibilidad
esperada, P95 del reward, desviación del índice, y los días de entrenamiento de B2 y B3) salen, con las tablas "generador", de
DÍAS DE REFERENCIA del banco de entrenamiento (mercado/tablas_generador.py) en vez de los días reales.

Los bancos son sintéticos (10 nodos), con hoyos: cuantiles en cero en parte de las lane-días sin cargas, como los del generador.
"""

import numpy as np
import pytest

from conftest import N10
from config import COTIZACIONES_MAX_POR_NODO, MARKET_DIAS_EPISODIO, get_val_worlds
from pricing import indice_nivel, lane_cost_row, precios_niveles
from problem_data import lane_reward, orden_hubs
from test_fuente_generador import escribir_banco

DIAS = 30


def banco_con_hoyos(tmp_path, n=40, semilla=5, sin_cargas=(0, 1)):
    """Banco de entrenamiento sintético de 10 nodos (.npz) en `tmp_path`: la lane `sin_cargas` nunca tiene cargas; el 60 % de las
    lane-días sin cargas tienen los cuantiles en cero (como en el generador)."""
    from mercado.fuente_generador import ruta_banco
    ruta = ruta_banco("entrenamiento", "train", N10, tmp_path)
    escribir_banco(ruta, n=n, semilla=semilla)
    z = dict(np.load(ruta))
    rng = np.random.default_rng(semilla + 1)
    z["loads"][:, :, sin_cargas[0], sin_cargas[1]] = 0
    z["cuant"][(z["loads"] == 0) & (rng.random(z["loads"].shape) < 0.6)] = 0.0
    np.savez_compressed(ruta, **z)
    return ruta


@pytest.fixture()
def con_tablas(d10, tmp_path):
    """El mercado de 10 nodos con escenarios reales ("datos") y tablas del generador; al terminar vuelve a todo "datos"."""
    from mercado.fuente_generador import adjuntar_fuente
    banco_con_hoyos(tmp_path)
    adjuntar_fuente(d10.market, "datos", tablas="generador", carpeta=tmp_path)
    yield d10.market
    adjuntar_fuente(d10.market, "datos")


def _todos_los_dias(monkeypatch):
    """Que los días de referencia sean todos los días del banco (para compararlos con cálculos independientes)."""
    import config
    monkeypatch.setattr(config, "MARKET_REF_DIAS_POR_DOW", 10 ** 6)


def _banco(tmp_path):
    from mercado.fuente_generador import BancoEscenarios, ruta_banco
    return BancoEscenarios(ruta_banco("entrenamiento", "train", N10, tmp_path), nodos=orden_hubs()[:N10], regimen="entrenamiento")


# ── De dónde salen los días de referencia ────────────────────────────────────────────────────────────────

def test_los_dias_de_referencia_son_dias_del_banco_de_entrenamiento(con_tablas, tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "MARKET_REF_DIAS_POR_DOW", 5)
    from mercado.tablas_generador import TablasGenerador
    banco = _banco(tmp_path)
    t = TablasGenerador(banco, n_por_dow=5, semilla=3)
    assert t.loads.shape == (35, N10, N10) and t.cuant.shape == (35, N10, N10, 6) and t.ltr.shape == (35, N10)
    for k in range(7):
        dias = t.dias_por_dow[k]
        assert len(dias) == 5 and (t.dow[dias] == k).all()
        for r in dias:                                         # el día de referencia r ES el día del escenario del banco
            assert banco.dow[t.escenario[r], t.dia[r]] == k
            np.testing.assert_array_equal(t.loads[r], banco.loads[t.escenario[r], t.dia[r]])
            np.testing.assert_array_equal(t.ltr[r], banco.ltr[t.escenario[r], t.dia[r]])
    otra = TablasGenerador(banco, n_por_dow=5, semilla=3)
    np.testing.assert_array_equal(t.loads, otra.loads)       # reproducible con la semilla


# ── Estadísticas del agente ─────────────────────────────────────────────────────────────────────────────

def test_estadisticas_del_agente_son_las_medias_de_los_dias_de_referencia(con_tablas, d10, tmp_path, monkeypatch):
    _todos_los_dias(monkeypatch)
    est = con_tablas.estadisticas_dow(d10.dist, d10.diesel)
    t = con_tablas.tablas
    assert (est.L.shape, est.P1.shape, est.G.shape, est.A.shape) == ((7, N10, N10),) * 3 + ((7, N10),)
    costo = lane_cost_row(np.asarray(d10.dist, dtype=float), np.asarray(d10.diesel, dtype=float))
    for k in range(7):
        d = t.dias_por_dow[k]
        np.testing.assert_allclose(est.L[k], t.loads[d].mean(0))
        np.testing.assert_allclose(est.P1[k], (t.loads[d] >= 1).mean(0))
        q_medio = t.cuant[d].mean(0)
        np.testing.assert_allclose(est.G[k], precios_niveles(q_medio)[..., indice_nivel(0.5)] * d10.dist - costo, rtol=1e-6)
        np.testing.assert_allclose(est.A[k], con_tablas.ubicacion(t.ltr[d]).mean(0))
    assert np.isfinite(est.L).all() and np.isfinite(est.G).all() and (est.P1 >= 0).all() and (est.P1 <= 1).all()


# ── Desviación del índice ───────────────────────────────────────────────────────────────────────────────


# ── Qué fuente usa cada cosa ────────────────────────────────────────────────────────────────────────────


# ── Líneas base ─────────────────────────────────────────────────────────────────────────────────────────


def test_b3_sortea_sus_tableros_de_los_dias_de_referencia(con_tablas, d10):
    from baselines.dp_relajada import _sortear_tableros
    assert con_tablas.variantes_precio == 1                                   # los días de referencia ya son sorteos del generador
    S = 6
    tb = _sortear_tableros(con_tablas, d10.dist, d10.diesel, S, seed=11)
    t = con_tablas.tablas
    for dow in (0, 3, 6):
        dias = tb["dias"][dow]
        for i in (0, 4):
            for s in range(S):
                d = dias[tb["D"][dow, i, s]]                                    # V = 1: la fila de Rk es el día de referencia
                np.testing.assert_array_equal(tb["A"][dow, i, s], np.minimum(t.loads[d, i], COTIZACIONES_MAX_POR_NODO))
        local = 2
        esperado = lane_reward(precios_niveles(t.cuant[dias[local]]), 1, d10.dist[..., None], d10.diesel[..., None])
        np.testing.assert_allclose(tb["Rk"][dow, local], esperado.astype(np.float32), rtol=1e-6)
    assert tb["Rk"].shape[1] == max(len(d) for d in tb["dias"])


# ── El pipeline completo con las tablas del generador ───────────────────────────────────────────────────

@pytest.mark.lento
def test_entrenar_y_evaluar_con_las_tablas_del_generador(d10, tmp_path, monkeypatch):
    """Un update de PPO con escenarios y tablas del generador (entrenamiento del banco "train", validación del "val"), y la evaluación
    del mismo agente sobre días REALES con esas mismas tablas (el caso del final: entrenado con el generador, evaluado en
    septiembre-octubre)."""
    import am_training
    import evaluation as ev
    from mercado.fuente_generador import adjuntar_fuente, ruta_banco
    import config
    banco_con_hoyos(tmp_path)
    for k, periodo in enumerate(("val", "test")):
        escribir_banco(ruta_banco("entrenamiento", periodo, N10, tmp_path), n=get_val_worlds() if periodo == "val" else 40, semilla=20 + k)
    monkeypatch.setattr(config, "MARKET_REF_DIAS_POR_DOW", 6)
    m = d10.market
    try:
        adjuntar_fuente(m, "generador", "entrenamiento", carpeta=tmp_path)
        avail, p95 = m.tablas_del_agente(d10.dist, d10.diesel, d10.avail, d10.p95)
        est = m.estadisticas_dow(d10.dist, d10.diesel)
        original, vistos = m.episodios, []

        def espia(periodo, *args, **kw):
            esc = original(periodo, *args, **kw)
            vistos.append((periodo, esc.indice is not None, esc.dia_max))
            return esc

        monkeypatch.setattr(m, "episodios", espia)
        monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 48)
        monkeypatch.setattr(am_training, "get_n_updates", lambda n: 1)
        agent, _, _, _, log = am_training.run_am_training(d10.tm, d10.dist, d10.diesel, N10, m, avail_expected_arr=avail,
                                                          reward_global_p95=p95, est_lane=est,
                                                          best_checkpoint_path=str(tmp_path / "best.pt"))
        assert len(log) == 1 and np.isfinite(log[0]["reward"]) and np.isfinite(log[0]["total_loss"])
        assert {p for p, _, _ in vistos} == {"train", "val"} and all(gen for _, gen, _ in vistos)
        assert all(d == MARKET_DIAS_EPISODIO - 1 for _, _, d in vistos)             # el día es el de la ventana, no un día real
        adjuntar_fuente(m, "datos", tablas="generador", carpeta=tmp_path)
        df = ev.evaluar_escenarios_simulados(agent, m, None, d10.tm, d10.dist, d10.diesel, N10, avail, p95, M=12, verbose=False)
        assert {"DRL", "B1", "B2"} <= set(df["metodo"]) and np.isfinite(df["margen"]).all() and (df["dia_abs"] >= 0).all()
    finally:
        adjuntar_fuente(m, "datos")
