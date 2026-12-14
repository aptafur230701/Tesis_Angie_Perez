"""
test_evaluacion.py
==================
Arnés de evaluación en lote (evaluation.py):

  · el caché de baselines y UB-IM reproduce el cálculo directo y se recalcula si cambia la firma
"""

import os

import numpy as np
import pytest

import evaluation as ev
from conftest import agente_chico

N = 10


@pytest.mark.lento
def test_cache_de_baselines_da_lo_mismo_que_calcular_directo(d10, tabla10, tmp_path):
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
