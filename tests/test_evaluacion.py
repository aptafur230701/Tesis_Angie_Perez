"""
test_evaluacion.py
==================
Arnés de evaluación en lote (evaluation.py):

  · el caché de baselines y UB-IM reproduce el cálculo directo y se recalcula si cambia la firma
  · las métricas de cada episodio son coherentes (ruta que cierra en casa, ganadas ≤ cotizaciones, margen = Σ pasos)
    y cada paso registra la P creída y la real
"""

import os

import numpy as np
import pandas as pd
import pytest

import evaluation as ev
from baselines.dp_relajada import PENALIZACION_USD
from conftest import agente_chico, escenarios_sim
from pricing import prob_ganar

N = 10


def test_metricas_por_episodio_coherentes(d10):
    ctx = ev.ContextoEval(agente_chico(N), d10.market, None, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95)
    escenarios = escenarios_sim(d10.market, 40, semilla=12)
    nodos = np.arange(40) % N
    for nombre in ("DRL", "B1"):
        res = ev.ejecutar_lote(ctx.politica(nombre), ctx.env, escenarios, nodos, d10.dist)
        assert len(res) == 40
        for b, r in enumerate(res):
            assert r["ruta"][0] == nodos[b] and r["n_ganadas"] <= r["n_cotizaciones"] == len(r["niveles"])
            if r["violacion"]:
                assert r["margen"] == pytest.approx(PENALIZACION_USD + sum(p["reward_usd"] for p in r["pasos"]))
            else:
                assert r["ruta"][-1] == nodos[b]
                assert r["margen"] == pytest.approx(sum(p["reward_usd"] for p in r["pasos"]))
            for p in r["pasos"]:                           # sin creencia fijada, la P creída es la real (logística)
                assert p["a_creida"] == p["a_real"] and p["b_creida"] == p["b_real"] == d10.market.b and "m" not in p
                if p["nivel"] is not None:
                    assert p["p_ganar_creida"] == p["p_ganar_real"]
                    assert p["p_ganar_real"] == pytest.approx(float(prob_ganar(p["u"], p["a_real"], p["b_real"])))

    # Con la creencia fija y otro mundo, cada paso registra la P creída y la real.
    mp = d10.market
    mundo0 = (mp.a0, mp.b, mp.gamma)
    escenarios = escenarios_sim(mp, 20, semilla=12)
    try:
        mp.fijar_creencia(*mundo0)
        mp.a0, mp.b = 0.5, 2.0
        ctx = ev.ContextoEval(agente_chico(N), mp, None, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95)
        res = ev.ejecutar_lote(ctx.politica("B1"), ctx.env, escenarios, np.arange(20) % N, d10.dist)
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0
    cotizados = [p for r in res for p in r["pasos"] if p["nivel"] is not None]
    assert cotizados
    for p in cotizados:
        assert p["b_creida"] == mundo0[1] and p["b_real"] == 2.0
        assert p["p_ganar_creida"] == pytest.approx(float(prob_ganar(p["u"], p["a_creida"], p["b_creida"])))
        assert p["p_ganar_real"] == pytest.approx(float(prob_ganar(p["u"], p["a_real"], p["b_real"])))
    assert any(abs(p["p_ganar_creida"] - p["p_ganar_real"]) > 1e-3 for p in cotizados)


@pytest.mark.lento
def test_cache_de_baselines_reproduce_el_calculo_directo(d10, tabla10, tmp_path):
    args = (d10.market, tabla10, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95)
    a1, a2 = agente_chico(N, 0), agente_chico(N, 1)
    cache = str(tmp_path / "c" / "sim.pkl")
    directo = ev.evaluar_escenarios_simulados(a1, *args, M=8, verbose=False)
    primero = ev.evaluar_escenarios_simulados(a1, *args, M=8, verbose=False, cache_path=cache)
    assert os.path.exists(cache)
    segundo = ev.evaluar_escenarios_simulados(a2, *args, M=8, verbose=False, cache_path=cache)   # otro agente
    for df in (primero, segundo):
        assert list(df["metodo"]) == list(directo["metodo"]) and list(df["escenario"]) == list(directo["escenario"])
    np.testing.assert_allclose(primero["margen"], directo["margen"])
    no_drl = ~directo["metodo"].str.startswith("DRL")
    np.testing.assert_allclose(segundo.loc[no_drl, "margen"], directo.loc[no_drl, "margen"])
    np.testing.assert_allclose(segundo["ub_im"], directo["ub_im"])
    otro = ev.evaluar_escenarios_simulados(a1, *args, M=4, verbose=False, cache_path=cache)   # otra firma: recalcula
    assert otro["escenario"].nunique() == 4
    ini, fin = d10.market.periodo("test")                      # los escenarios reportados salen en octubre
    assert directo["dia_abs"].between(ini, fin - 1).all()


def test_la_firma_del_cache_depende_del_sorteo_de_los_competidores(d10, monkeypatch):
    """B1, B2, B3 y UB-IM en caché se corrieron contra unos competidores: si cambia cómo se sortean, no se reutilizan
    (el DRL se compararía contra los baselines de otros mundos)."""
    import evaluation as ev
    ctx = ev.ContextoEval(None, d10.market, None, d10.tm, d10.dist, d10.diesel, d10.n, d10.avail, d10.p95)
    antes = ev._firma_cache(ctx, "simulado")
    monkeypatch.setattr(ev, "FIRMA_COMPETIDOR", "otro-sorteo")
    assert ev._firma_cache(ctx, "simulado") != antes


def test_el_excel_muestra_los_tiempos_en_segundos_y_horas(tmp_path):
    import openpyxl
    from excel_report import build_formatted_excel
    df = pd.DataFrame(dict(modo="simulado", escenario=[0, 1], metodo="DRL", margen=[1.0, 2.0]))
    import excel_report
    vacio = pd.DataFrame(columns=[c for _, c, _ in excel_report._COLS_RESUMEN] + ["metodo", "grupo"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(excel_report, "resumen_metodos", lambda _: vacio)
        build_formatted_excel(df, [{"DRL Training Time (s)": 5400.0, "DP Table Time (s)": float("nan")}],
                              str(tmp_path / "DRL_Routing_Summary_AM.xlsx"))
    filas = [list(r[:3]) for r in openpyxl.load_workbook(tmp_path / "DRL_Routing_Summary_AM.xlsx")["Resumen"]
             .iter_rows(values_only=True)]
    i = next(k for k, r in enumerate(filas) if str(r[0]).startswith("TIEMPO DE CÓMPUTO"))
    assert filas[i + 1] == ["Proceso", "Segundos", "Horas"]
    assert filas[i + 2] == ["Entrenamiento del DRL", 5400.0, 1.5]
    assert filas[i + 3][:2] == ["Cálculo de la tabla de B3", "no se calcula a este tamaño"]
