"""
test_validate_pricing.py
========================
Barrido de sensibilidad de la aceptación (validate_pricing.py):

  · solo cambia el mundo: la creencia queda fija en el caso base, así que B3 usa una única tabla (la del caso base); el
    mercado queda como estaba al terminar
"""

import validate_pricing as vp
from config import ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA
from conftest import agente_chico

N = 10
BASE = (ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA)


def test_la_validacion_del_precio_corre_en_el_caso_base(d10, tmp_path):
    """La parte que lanza main.py: nivel por estado (incluida la ubicación a) y margen de mejora, sin barrer mundos."""
    tablas = vp.validar_pricing(agente_chico(N), N, d10.tm, d10.dist, d10.diesel, d10.avail, d10.p95, d10.market,
                                str(tmp_path), M=14)
    assert set(tablas) == {"cotizaciones_drl", "nivel_por_quintil", "spearman_nivel", "headroom_precio"}
    assert "a" in tablas["cotizaciones_drl"] and "a" in set(tablas["spearman_nivel"]["variable"])


def test_el_barrido_fija_la_creencia_en_el_caso_base_y_usa_una_sola_tabla(d10, monkeypatch, tmp_path):
    mp = d10.market
    pedidos, vistos = [], []

    def tabla_falsa(market, *args, **kw):
        pedidos.append((market.creencia, (market.a0, market.b, market.gamma)))
        return None                                          # "no tratable": sin B3; aquí se prueba el cableado

    correr = vp._correr

    def correr_espiado(ctx, casos, metodos, *args, **kw):
        vistos.append((mp.creencia, (mp.a0, mp.b, mp.gamma)))
        return correr(ctx, casos, metodos, *args, **kw)

    monkeypatch.setattr(vp, "cargar_o_calcular_tabla", tabla_falsa)
    monkeypatch.setattr(vp, "_correr", correr_espiado)
    celdas = [dict(celda="base", a0=BASE[0], b=BASE[1], gamma=BASE[2]),
              dict(celda="a0", a0=0.5, b=BASE[1], gamma=BASE[2]),
              dict(celda="b", a0=BASE[0], b=2.0, gamma=BASE[2])]
    mundo0 = (mp.a0, mp.b, mp.gamma)
    tablas = vp.barrido_aceptacion(agente_chico(N), N, d10.tm, d10.dist, d10.diesel, d10.avail, d10.p95, mp,
                                   str(tmp_path), M=14, celdas=celdas)
    assert pedidos == [(BASE, BASE)]                         # una sola tabla de B3, la del caso base
    assert vistos == [(BASE, (c["a0"], c["b"], c["gamma"])) for c in celdas]      # solo cambia el mundo
    assert (mp.a0, mp.b, mp.gamma) == mundo0 and mp.creencia == mundo0            # el mercado queda como estaba
    df = tablas["barrido_aceptacion"]
    assert list(df["celda"].unique()) == ["base", "a0", "b"] and set(df["metodo"]) == {"DRL", "B1", "B2"}
    for col in ("margen_medio", "frac_millas_cargadas", "frac_cot_p90", "tasa_aceptacion"):
        assert col in df.columns
    assert df["frac_cot_p90"].dropna().between(0, 1).all() and df["frac_millas_cargadas"].dropna().between(0, 1).all()
    assert len(tablas["barrido_brecha_drl_b3"]) == 3
    for nombre in ("barrido_aceptacion", "barrido_brecha_drl_b3"):
        assert (tmp_path / "pricing_val" / "tables" / f"{nombre}.csv").exists()
