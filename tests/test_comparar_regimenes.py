"""
test_comparar_regimenes.py
==========================
comparar_regimenes.py: el MISMO agente y las MISMAS líneas base evaluados en el mercado de entrenamiento, en la configuración
alterna y en días reales (septiembre y octubre), con las mismas semillas, y la media y el error estándar del margen por método. La corrida completa, con bancos sintéticos de 10 nodos (lenta).
"""
import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pytest

from conftest import N10, agente_chico
from test_fuente_generador import escribir_banco
from test_tablas_generador import banco_con_hoyos


# ── Las cuentas ──────────────────────────────────────────────────────────────────────────────────────────


# ── La corrida completa, con bancos sintéticos ───────────────────────────────────────────────────────────

@pytest.fixture()
def con_bancos(d10, tmp_path):
    """El mercado de 10 nodos con bancos sintéticos de los dos regímenes en `tmp_path`; al terminar, todo de vuelta a "datos"."""
    import config
    from mercado.fuente_generador import adjuntar_fuente, ruta_banco
    banco_con_hoyos(tmp_path, n=40)                                            # entrenamiento/train: de aquí salen las tablas
    for k, (regimen, periodo) in enumerate((("entrenamiento", "val"), ("entrenamiento", "test"),
                                            ("alterna", "val"), ("alterna", "test"))):
        escribir_banco(ruta_banco(regimen, periodo, N10, carpeta=tmp_path), n=30, regimen=regimen, semilla=50 + k)
    anterior = config.MARKET_REF_DIAS_POR_DOW
    config.MARKET_REF_DIAS_POR_DOW = 6
    yield tmp_path
    config.MARKET_REF_DIAS_POR_DOW = anterior
    adjuntar_fuente(d10.market, "datos")


@pytest.mark.lento
def test_la_comparacion_corre_en_los_tres_regimenes_con_los_mismos_escenarios(d10, con_bancos, monkeypatch, s_chico):
    import comparar_regimenes as cr
    from mercado import tablas_generador
    lecturas = []
    original = tablas_generador.cargar_tablas
    monkeypatch.setattr(tablas_generador, "cargar_tablas", lambda *a, **k: lecturas.append(1) or original(*a, **k))
    resumen, crudo = cr.comparar(agente_chico(N10, 0), d10.market, N10, d10.tm, d10.dist, d10.diesel, d10.avail, d10.p95,
                                 carpeta=con_bancos, M=12, verbose=False)
    assert len(lecturas) == 1                                     # los tres regímenes comparten las mismas tablas, leídas una vez
    combos = set(zip(resumen["condicion"], resumen["periodo"]))
    assert combos == {("entrenamiento", "train"), ("entrenamiento", "val"), ("entrenamiento", "test"),
                      ("alterna", "val"), ("alterna", "test"), ("datos", "val"), ("datos", "test")}
    assert {"DRL", "B1", "B2", "B3", "UB-IM"} <= set(resumen["metodo"])
    assert np.isfinite(resumen["margen_medio"]).all() and (resumen["n"] > 1).all()
    # mismas semillas: el diseño (nodo de salida) de cada período es el mismo en el régimen de entrenamiento y en el alterna
    for periodo in ("val", "test"):
        a, b = (crudo[(crudo["condicion"] == c) & (crudo["periodo"] == periodo) & (crudo["metodo"] == "DRL")]
                .sort_values("escenario")["nodo_inicio"].to_numpy() for c in ("entrenamiento", "alterna"))
        assert len(a) == 12 and np.array_equal(a, b), periodo
    # y en cada condición todos los métodos juegan los mismos escenarios
    for _, g in crudo.groupby(["condicion", "periodo"]):
        assert g.groupby("metodo")["escenario"].apply(lambda s: tuple(sorted(s))).nunique() == 1


