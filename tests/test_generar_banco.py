"""
test_generar_banco.py
=====================
Generación del banco único de escenarios (mercado/generar_banco.py): un banco por régimen y período, siempre con los 194 hubs, en
carpeta (un .npy por arreglo, sin comprimir). Una red de N nodos lee de él sus primeros N (BancoEscenarios).

Los tests rápidos reemplazan el generador por uno falso de NN hubs (`red_chica`) para probar la escritura, el formato y la lectura sin
simular; los lentos simulan de verdad (194 hubs).
"""
import json
import os

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pytest

from config import MARKET_DIAS_EPISODIO
from problem_data import orden_hubs

NN = 12                     # hubs de la "red completa" falsa
N10 = 10                    # nodos del DRL que lee del banco
D = 30


class GeneradorFalso:
    """Mismo contrato que `GeneradorGPU` (device, escenarios_por_bloque, escenarios), con NN hubs y sorteos de la semilla."""
    device = torch.device("cpu")

    @staticmethod
    def escenarios_por_bloque():
        return 3                                                 # bloques chicos: se prueba que el banco se arma de varios

    @staticmethod
    def escenario(semilla):
        rng = np.random.default_rng(int(semilla))
        return dict(loads=rng.integers(0, 12, (D, NN, NN)).astype(np.int32),
                    cuant=np.sort(rng.uniform(1.0, 4.0, (D, NN, NN, 6)).astype(np.float32), axis=-1),
                    ltr=rng.uniform(5.0, 40.0, (D, NN)), indice=rng.normal(0.0, 0.15, (D, NN)),
                    dow=((int(rng.integers(7)) + np.arange(D)) % 7).astype(np.int64), dia0=int(rng.integers(0, D - 6 + 1)))

    @classmethod
    def escenarios(cls, semillas):
        es = [cls.escenario(s) for s in semillas]
        out = {k: torch.as_tensor(np.stack([e[k] for e in es])) for k in ("loads", "cuant", "ltr", "indice", "dow")}
        return dict(out, dia0=torch.as_tensor([e["dia0"] for e in es], dtype=torch.int32), semilla=torch.as_tensor(list(semillas)))


@pytest.fixture()
def red_chica(monkeypatch):
    from mercado import generar_banco as gb
    hubs = orden_hubs()[:NN]
    monkeypatch.setattr(gb, "RED_COMPLETA", NN)
    monkeypatch.setattr(gb, "orden_hubs", lambda: hubs)
    monkeypatch.setattr(gb, "_generador", lambda regimen: GeneradorFalso)
    return gb


def _leer(ruta, campo):
    return np.load(os.path.join(ruta, f"{campo}.npy"))


def test_un_banco_generado_esta_completo_sin_carpeta_temporal_y_no_se_rehace(red_chica, tmp_path):
    rutas = red_chica.generar("entrenamiento", "train", n=4, carpeta=tmp_path, verbose=False)
    assert len(rutas) == 1 and os.path.basename(rutas[0]) == "banco_entrenamiento_train_194nodos"
    assert os.path.isdir(rutas[0]) and not os.path.exists(rutas[0] + ".tmp")
    meta = json.load(open(os.path.join(rutas[0], "meta.json")))
    assert meta["n"] == 4 and meta["dias"] == 30 and meta["semilla0"] == 1 and meta["regimen"] == "entrenamiento"
    assert meta["nodos"] == [int(x) for x in orden_hubs()[:NN]]
    assert list(_leer(rutas[0], "semilla")) == [1, 2, 3, 4]
    assert _leer(rutas[0], "loads").shape == (4, 30, NN, NN) and _leer(rutas[0], "cuant").shape == (4, 30, NN, NN, 6)
    assert red_chica.generar("entrenamiento", "train", n=4, carpeta=tmp_path, verbose=False) == []     # ya estaba


def test_el_banco_guarda_los_arreglos_del_escenario_y_la_desviacion_del_indice(red_chica, tmp_path):
    ruta, = red_chica.generar("entrenamiento", "train", n=3, carpeta=tmp_path, verbose=False)
    suma = suma2 = 0.0
    for k, s in enumerate((1, 2, 3)):
        e = GeneradorFalso.escenario(s)
        np.testing.assert_array_equal(_leer(ruta, "loads")[k], e["loads"])
        np.testing.assert_array_equal(_leer(ruta, "cuant")[k], e["cuant"])
        np.testing.assert_array_equal(_leer(ruta, "indice")[k], e["indice"])
        np.testing.assert_array_equal(_leer(ruta, "dow")[k], e["dow"])
        assert _leer(ruta, "dia0")[k] == e["dia0"]
        suma, suma2 = suma + e["indice"].sum(), suma2 + (e["indice"] ** 2).sum()
    cuenta = 3 * D * NN
    esperado = np.sqrt(suma2 / cuenta - (suma / cuenta) ** 2)
    assert json.load(open(os.path.join(ruta, "meta.json")))["indice_std_194"] == pytest.approx(esperado, rel=1e-9)


@pytest.mark.parametrize("periodo,semilla0", [("val", 100001), ("test", 200001)])
def test_validacion_y_prueba_guardan_solo_la_ventana_del_episodio(red_chica, tmp_path, periodo, semilla0):
    ruta, = red_chica.generar("entrenamiento", periodo, n=5, carpeta=tmp_path, verbose=False)
    assert list(_leer(ruta, "semilla")) == list(range(semilla0, semilla0 + 5))
    assert _leer(ruta, "loads").shape[1] == MARKET_DIAS_EPISODIO and (_leer(ruta, "dia0") == 0).all()
    for k in range(5):
        e = GeneradorFalso.escenario(semilla0 + k)
        d0 = min(e["dia0"], D - MARKET_DIAS_EPISODIO)
        v = slice(d0, d0 + MARKET_DIAS_EPISODIO)                      # los mismos días que daría el banco de 30
        np.testing.assert_array_equal(_leer(ruta, "loads")[k], e["loads"][v])
        np.testing.assert_array_equal(_leer(ruta, "indice")[k], e["indice"][v])
        np.testing.assert_array_equal(_leer(ruta, "dow")[k], e["dow"][v])
    # la desviación del índice sale de los 30 días aunque solo se guarde la ventana
    s = np.concatenate([GeneradorFalso.escenario(semilla0 + k)["indice"].ravel() for k in range(5)])
    assert json.load(open(os.path.join(ruta, "meta.json")))["indice_std_194"] == pytest.approx(s.std(), rel=1e-9)


def test_un_banco_de_otro_tamano_no_se_pisa_y_uno_interrumpido_se_rehace(red_chica, tmp_path):
    ruta, = red_chica.generar("entrenamiento", "train", n=3, carpeta=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="otro banco"):
        red_chica.generar("entrenamiento", "train", n=4, carpeta=tmp_path, verbose=False)
    ruta_val = red_chica.ruta_directorio("entrenamiento", "val", tmp_path)
    os.makedirs(ruta_val + ".tmp")                                    # lo que deja una generación interrumpida
    open(os.path.join(ruta_val + ".tmp", "loads.npy"), "w").write("basura")
    assert red_chica.generar("entrenamiento", "val", n=2, carpeta=tmp_path, verbose=False) == [ruta_val]
    assert not os.path.exists(ruta_val + ".tmp") and _leer(ruta_val, "loads").shape[0] == 2


def test_la_configuracion_alterna_no_tiene_banco_de_entrenamiento(red_chica, tmp_path):
    with pytest.raises(ValueError, match="alterna"):
        red_chica.generar("alterna", "train", n=2, carpeta=tmp_path, verbose=False)
    assert all(not (r == "alterna" and p == "train") for r, p, _, _ in red_chica.plan())


# ── Lectura: una red de N nodos lee los primeros N del banco ──────────────────────────────────────────────

def test_una_red_de_N_nodos_lee_los_primeros_N_del_banco(red_chica, tmp_path):
    from mercado.fuente_generador import BancoEscenarios
    ruta, = red_chica.generar("entrenamiento", "train", n=6, carpeta=tmp_path, verbose=False)
    meta = json.load(open(os.path.join(ruta, "meta.json")))
    en_ram = BancoEscenarios(ruta, nodos=orden_hubs()[:N10], regimen="entrenamiento")
    memmap = BancoEscenarios(ruta, nodos=orden_hubs()[:N10], regimen="entrenamiento", ram_max_gb=0)
    assert isinstance(memmap.loads, np.memmap) and isinstance(memmap.cuant, np.memmap)
    assert not isinstance(en_ram.loads, np.memmap) and not isinstance(en_ram.cuant, np.memmap)      # caben: se leen a la RAM
    for banco in (en_ram, memmap):
        assert banco.num_nodes == N10 and banco.n == 6 and banco.dias == D
        assert banco.indice_std_194 == pytest.approx(meta["indice_std_194"])
        np.testing.assert_array_equal(banco.loads, _leer(ruta, "loads")[:, :, :N10, :N10])
        np.testing.assert_array_equal(banco.cuant, _leer(ruta, "cuant")[:, :, :N10, :N10])
        np.testing.assert_array_equal(banco.ltr, _leer(ruta, "ltr")[..., :N10])
        np.testing.assert_array_equal(banco.indice, _leer(ruta, "indice")[..., :N10])     # el índice de la red completa, recortado
    from conftest import generador
    for orden in (False, True):                                       # los episodios son los mismos con y sin memmap
        a = en_ram.escenarios(6, MARKET_DIAS_EPISODIO, generador(3), orden=orden)
        b = memmap.escenarios(6, MARKET_DIAS_EPISODIO, generador(3), orden=orden)
        for campo in ("loads", "cuant", "ltr", "indice", "dow", "clave", "dia0"):
            assert torch.equal(getattr(a, campo), getattr(b, campo)), (orden, campo)


def test_cada_tamano_lee_del_mismo_banco_unico_y_los_menores_son_prefijo_de_los_mayores(red_chica, tmp_path):
    from mercado.fuente_generador import BancoEscenarios, _ruta_existente, verificar_bancos
    for periodo in ("train", "val", "test"):
        red_chica.generar("entrenamiento", periodo, n=3, carpeta=tmp_path, verbose=False)
    rutas = {_ruta_existente("entrenamiento", "train", N, tmp_path) for N in (4, 8, 10)}
    assert len(rutas) == 1                                            # el mismo banco para todos los tamaños
    ruta = rutas.pop()
    chico, grande = (BancoEscenarios(ruta, nodos=orden_hubs()[:N], regimen="entrenamiento") for N in (4, 10))
    np.testing.assert_array_equal(chico.loads, grande.loads[:, :, :4, :4])
    np.testing.assert_array_equal(chico.indice, grande.indice[..., :4])
    verificar_bancos([4, 8, 10], "generador", "entrenamiento", "generador", carpeta=tmp_path)     # no falta ninguno


def test_un_banco_unico_con_otros_hubs_o_que_no_alcanza_se_rechaza(red_chica, tmp_path):
    from mercado.fuente_generador import BancoEscenarios
    ruta, = red_chica.generar("entrenamiento", "train", n=2, carpeta=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="nodos"):
        BancoEscenarios(ruta, nodos=orden_hubs()[1:N10 + 1], regimen="entrenamiento")       # no son los primeros
    with pytest.raises(ValueError, match="nodos"):
        BancoEscenarios(ruta, nodos=orden_hubs()[:NN + 1], regimen="entrenamiento")         # el banco tiene menos nodos que N


def test_verificar_bancos_pide_o_genera_el_banco_unico_que_falta(red_chica, tmp_path, monkeypatch):
    from mercado.fuente_generador import verificar_bancos
    with pytest.raises(FileNotFoundError, match="banco_entrenamiento_train_194nodos"):
        verificar_bancos([N10], "generador", "entrenamiento", "generador", carpeta=tmp_path)       # un solo mensaje para todos los tamaños
    monkeypatch.setitem(red_chica.config.BANCO_ESCENARIOS, "train", 2)
    monkeypatch.setitem(red_chica.config.BANCO_ESCENARIOS, "val", 2)
    monkeypatch.setitem(red_chica.config.BANCO_ESCENARIOS, "test", 2)
    verificar_bancos([N10, 8], "generador", "entrenamiento", "generador", carpeta=tmp_path, generar=True)
    assert sorted(os.listdir(tmp_path)) == [f"banco_entrenamiento_{p}_194nodos" for p in ("test", "train", "val")]
    verificar_bancos([N10, 8], "generador", "entrenamiento", "generador", carpeta=tmp_path)        # ya no falta


# ── Con el generador de verdad (194 hubs) ────────────────────────────────────────────────────────────────

@pytest.mark.lento
def test_el_banco_generado_de_verdad_es_el_escenario_de_la_red_completa(tmp_path):
    """Con el generador de verdad (194 hubs, en torch): cada escenario cae en su fila, el recorte a N nodos es el de la red completa, y el
    banco no depende de cuántos escenarios se simulen a la vez (cada uno tiene su generador aleatorio)."""
    from mercado import generar_banco as gb
    from mercado.fuente_generador import BancoEscenarios
    from mercado.generador_gpu import GeneradorGPU
    semillas = (1, 2, 3)
    ruta, = gb.generar("entrenamiento", "train", n=len(semillas), carpeta=tmp_path, verbose=False)
    banco = BancoEscenarios(ruta, nodos=orden_hubs()[:N10], regimen="entrenamiento")
    assert banco.n == len(semillas) and banco.dias == 30 and list(banco.semilla) == list(semillas)
    gen = GeneradorGPU("entrenamiento", "cpu")
    suma = suma2 = 0.0
    for k, s in enumerate(semillas):
        e = {c: v[0].numpy() for c, v in gen.escenarios([s]).items()}                        # solo, no en el bloque de 3
        np.testing.assert_array_equal(banco.loads[k], e["loads"][:, :N10, :N10])
        np.testing.assert_array_equal(banco.cuant[k], e["cuant"][:, :N10, :N10])
        np.testing.assert_allclose(banco.ltr[k], e["ltr"][:, :N10], rtol=1e-9)
        np.testing.assert_allclose(banco.indice[k], e["indice"][:, :N10], rtol=1e-9)         # índice entre los 194, recortado
        np.testing.assert_array_equal(banco.dow[k], e["dow"])
        assert banco.dia0[k] == e["dia0"]
        suma, suma2 = suma + e["indice"].sum(), suma2 + (e["indice"] ** 2).sum()
    cuenta = len(semillas) * 30 * 194
    assert banco.indice_std_194 == pytest.approx(np.sqrt(suma2 / cuenta - (suma / cuenta) ** 2), rel=1e-9)
