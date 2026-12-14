"""
test_generador_gpu.py
=====================
El generador de mercado en torch (mercado/generador_gpu.py) frente al de numpy de analisis_mercado/ (el calibrado y validado con las métricas
de fidelidad): mismo modelo y mismos parámetros, otros números aleatorios. Los tests rápidos comprueban el contrato (formas, orden de los
cuantiles, determinismo, independencia del bloque, números comunes entre regímenes); el lento compara las estadísticas de fidelidad con las
del generador de numpy sobre los mismos escenarios (semillas) y la red completa de 194 hubs.
"""
import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np
import pytest

from config import MARKET_DIAS_EPISODIO
from mercado.generador_gpu import DIAS, GeneradorGPU
from problem_data import orden_hubs

N = 194


@pytest.fixture(scope="module")
def gen():
    return GeneradorGPU("entrenamiento", "cpu")


def test_un_escenario_tiene_las_formas_y_el_contrato_del_banco(gen):
    e = gen.escenarios([7, 8])
    assert e["loads"].shape == (2, DIAS, N, N) and e["loads"].dtype == torch.int32
    assert e["cuant"].shape == (2, DIAS, N, N, 6) and e["cuant"].dtype == torch.float32
    assert e["ltr"].shape == e["indice"].shape == (2, DIAS, N) and e["ltr"].dtype == e["indice"].dtype == torch.float64
    assert e["dow"].shape == (2, DIAS) and e["dia0"].shape == (2,) and e["semilla"].tolist() == [7, 8]
    assert (e["loads"] >= 0).all() and (e["cuant"].diff(dim=-1) >= 0).all()                        # cargas ≥ 0, cuantiles ordenados
    assert (e["loads"].diagonal(dim1=2, dim2=3) == 0).all()                                         # la red no tiene lanes i → i
    assert (e["dow"][:, 1:] == (e["dow"][:, :-1] + 1) % 7).all()                                    # días seguidos de la semana
    assert ((e["dia0"] >= 0) & (e["dia0"] <= DIAS - MARKET_DIAS_EPISODIO)).all()
    assert torch.isfinite(e["ltr"]).all() and (e["ltr"] > 0).all() and torch.isfinite(e["indice"]).all()
    assert torch.allclose(e["indice"].mean(dim=-1), torch.zeros(()).double(), atol=1e-9)           # el índice es relativo al promedio de los nodos


def test_donde_hay_cargas_hay_cuantiles_y_donde_no_hay_son_los_del_dia_mas_cercano_o_cero(gen):
    e = gen.escenarios([3])
    con = e["loads"][0] > 0                                                                         # (D, N, N)
    q2 = e["cuant"][0][..., 2]
    assert (q2[con] > 0).all()                                                                      # con cargas siempre hay precio
    nunca = ~con.any(dim=0)
    assert (q2[:, nunca] == 0).all()                                                                # la lane que no tuvo cargas en el bloque: 0
    parcial = con.any(dim=0) & ~con.all(dim=0)
    for i, j in parcial.nonzero()[:25].tolist():
        dias_con = con[:, i, j].nonzero().flatten().tolist()
        for d in (~con[:, i, j]).nonzero().flatten().tolist():
            cerca = min(dias_con, key=lambda x: (abs(x - d), x))                                    # el más cercano; el anterior si empatan
            assert torch.equal(e["cuant"][0, d, i, j], e["cuant"][0, cerca, i, j]), (i, j, d)


def test_un_escenario_no_depende_de_los_que_se_simulan_con_el_y_es_determinista(gen):
    a, b, c = gen.escenarios([1, 2, 3]), gen.escenarios([2]), gen.escenarios([3, 1])
    for k in ("loads", "cuant", "ltr", "indice", "dow", "dia0"):
        assert torch.equal(a[k][1], b[k][0]) and torch.equal(a[k][2], c[k][0]) and torch.equal(a[k][0], c[k][1]), k
    otra = gen.escenarios([2])
    assert torch.equal(otra["loads"], b["loads"])
    assert not torch.equal(gen.escenarios([4])["loads"], b["loads"])


def test_los_dos_regimenes_comparten_los_sorteos_del_episodio_y_difieren_en_el_mercado(gen):
    alterna = GeneradorGPU("alterna", "cpu")
    a, b = gen.escenarios([11, 12]), alterna.escenarios([11, 12])
    assert torch.equal(a["dow"], b["dow"]) and torch.equal(a["dia0"], b["dia0"])                    # números comunes: se comparan por pares
    assert not torch.equal(a["loads"], b["loads"])                                                  # el régimen alterna mueve el nivel y la memoria
    for e in (a, b):
        assert (e["cuant"].diff(dim=-1) >= 0).all()


def test_los_sorteos_del_episodio_son_los_de_siempre(gen):
    """Los mismos que escenarios_drl.py: rng de numpy sembrado con [semilla, 20261210]."""
    rng = np.random.default_rng([5, 20261210])
    esperado = (int(rng.integers(7)), int(rng.integers(0, DIAS - MARKET_DIAS_EPISODIO + 1)), rng.random(), rng.random(), rng.random(), rng.random())
    s = gen.sorteos_del_episodio(5)
    assert (s["dow0"], s["dia0"], s["u_tarifa"], s["u_cargas"], s["u_nivel_volumen"], s["u_nivel_tarifa"]) == esperado


def test_una_red_de_menos_nodos_es_el_recorte_de_la_completa_salvo_el_indice(gen):
    """Cargas, cuantiles y LTR son los de la red completa recortados; el índice no (se promedia sobre los nodos de la red)."""
    chica = GeneradorGPU("entrenamiento", "cpu", nodos=orden_hubs()[:20])
    e, c = gen.escenarios([9]), chica.escenarios([9])
    assert c["loads"].shape == (1, DIAS, 20, 20)
    assert torch.equal(c["loads"], e["loads"][:, :, :20, :20]) and torch.equal(c["cuant"], e["cuant"][:, :, :20, :20])
    assert torch.equal(c["ltr"], e["ltr"][:, :, :20])


# ── Fidelidad frente al generador de numpy (los mismos escenarios, 194 hubs) ───────────────────────────────

def _estadisticos(L, C, ltr, ind):
    """Los estadísticos de fidelidad que importan al DRL, de un conjunto de escenarios (numpy): presencia y su persistencia, nivel y
    dispersión de cargas y precio, forma de los cuantiles, LTR, dispersión del índice y memoria de un día de las cargas por hub."""
    pres = L > 0
    fuera_diag = ~np.eye(L.shape[2], dtype=bool)[None, None]
    out = dict(presencia=pres.mean(), log_cargas=np.log(L[pres]).mean(), sd_log_cargas=np.log(L[pres]).std(),
               log_q2=np.log(C[..., 2][pres]).mean(), sd_log_q2=np.log(C[..., 2][pres]).std(),
               ltr_media=ltr.mean(), ltr_sd=ltr.std(), indice_sd=ind.std(),
               p11=pres[:, 1:][pres[:, :-1]].mean(), p01=pres[:, 1:][~pres[:, :-1] & fuera_diag].mean())
    for j, n in ((0, "min"), (1, "q1"), (3, "q3"), (4, "p90"), (5, "max")):
        out[f"{n}_sobre_q2"] = np.log(C[..., j][pres] / C[..., 2][pres]).mean()
    z = np.log(np.maximum(L.sum(axis=3), 1).astype(float))
    z = z - z.mean(axis=1, keepdims=True)
    out["acf1_cargas_hub"] = (z[:, 1:] * z[:, :-1]).sum() / (z * z).sum()
    return out


@pytest.mark.lento
@pytest.mark.parametrize("regimen", ["entrenamiento", "alterna"])
def test_las_estadisticas_de_fidelidad_coinciden_con_las_del_generador_de_numpy(regimen):
    import sys
    from mercado.generador_gpu import RAIZ
    import os
    sys.path.insert(0, os.path.join(RAIZ, "analisis_mercado", "codigo"))
    from escenarios_drl import FuenteEscenarios
    semillas = list(range(1000, 1024))
    g = GeneradorGPU(regimen, "cpu")
    bloques = [g.escenarios(semillas[a:a + 8]) for a in range(0, len(semillas), 8)]
    T = {k: torch.cat([b[k] for b in bloques]).numpy() for k in ("loads", "cuant", "ltr", "indice", "dow", "dia0")}
    fuente = FuenteEscenarios(orden_hubs(), regimen)
    E = [fuente.escenario(s) for s in semillas]
    Nn = {k: np.stack([e[k] for e in E]) for k in ("loads", "cuant", "ltr", "indice", "dow", "dia0")}
    assert (T["dow"] == Nn["dow"]).all() and (T["dia0"] == Nn["dia0"]).all()                         # los sorteos del episodio, idénticos
    a = _estadisticos(Nn["loads"], Nn["cuant"], Nn["ltr"], Nn["indice"])
    b = _estadisticos(T["loads"], T["cuant"], T["ltr"], T["indice"])
    for k in a:
        tol = 0.05 * max(abs(a[k]), 0.1) if k.endswith("_sobre_q2") else 0.04 * abs(a[k])
        assert abs(b[k] - a[k]) <= tol, (k, a[k], b[k])
    # lane a lane: la presencia y el nivel de las cargas de cada lane coinciden (promedio sobre los escenarios y días)
    pa, pb = (Nn["loads"] > 0).mean(axis=(0, 1)), (T["loads"] > 0).mean(axis=(0, 1))
    assert np.corrcoef(pa.ravel(), pb.ravel())[0, 1] > 0.99
    la = np.where(Nn["loads"] > 0, np.log(np.maximum(Nn["loads"], 1)), np.nan)
    lb = np.where(T["loads"] > 0, np.log(np.maximum(T["loads"], 1)), np.nan)
    ma, mb = np.nanmean(la, axis=(0, 1)), np.nanmean(lb, axis=(0, 1))
    ok = ~np.isnan(ma) & ~np.isnan(mb)
    assert np.corrcoef(ma[ok], mb[ok])[0, 1] > 0.99 and abs((mb[ok] - ma[ok]).mean()) < 0.05
    # el universo y la media de cada lane de la referencia del índice son los del generador de numpy (otra realización de 78 días)
    ua, ub = fuente.universo, g.universo.numpy()
    assert (ua == ub).mean() > 0.999
    both = ua & ub
    assert np.corrcoef(fuente.media_lane[both], g.media_lane.numpy()[both])[0, 1] > 0.98
