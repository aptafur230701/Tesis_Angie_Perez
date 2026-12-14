"""
test_generar_banco.py
=====================
Generación de los bancos definitivos (mercado/generar_banco.py): cada banco se guarda ya recortado a los N nodos del DRL,
en carpeta (un .npy por arreglo, sin comprimir, para leer solo la ventana que pide cada episodio). El escenario se simula
con los 194 hubs y se recorta: cargas, cuantiles, LTR, día de la semana y día de salida son los de la red completa, y el
índice de mercado se calcula entre los 194 y se recorta (igual que el del DRL con los datos reales).
"""
import os

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pytest

from problem_data import orden_hubs

NN = 12                     # nodos del banco de prueba
SEMILLAS = (1, 2, 3)


@pytest.fixture(scope="module")
def banco_generado(tmp_path_factory):
    """Un banco de 3 escenarios y NN nodos generado de verdad (con el generador de analisis_mercado), en un proceso."""
    from mercado import generar_banco as gb
    carpeta = tmp_path_factory.mktemp("bancos")
    hechos = gb.generar(NN, "train", "entrenamiento", len(SEMILLAS), carpeta=carpeta, procesos=1, verbose=False)
    return carpeta, hechos


@pytest.mark.lento
def test_el_banco_generado_es_el_recorte_exacto_de_la_red_completa(banco_generado):
    import sys
    from mercado.fuente_generador import BancoEscenarios, ruta_banco
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(raiz, "analisis_mercado", "codigo"))
    from escenarios_drl import FuenteEscenarios
    carpeta, hechos = banco_generado
    assert hechos == len(SEMILLAS)
    banco = BancoEscenarios(ruta_banco("entrenamiento", "train", NN, carpeta)[:-len(".npz")], nodos=orden_hubs()[:NN],
                            regimen="entrenamiento")
    assert banco.n == len(SEMILLAS) and banco.dias == 30 and list(banco.semilla) == list(SEMILLAS)
    fuente = FuenteEscenarios(orden_hubs(), "entrenamiento")
    suma = suma2 = 0.0
    for k, s in enumerate(SEMILLAS):
        e = fuente.escenario(s)
        np.testing.assert_array_equal(banco.loads[k], e["loads"][:, :NN, :NN])
        np.testing.assert_array_equal(banco.cuant[k], e["cuant"][:, :NN, :NN])
        np.testing.assert_array_equal(banco.ltr[k], e["ltr"][:, :NN])
        np.testing.assert_array_equal(banco.indice[k], e["indice"][:, :NN])         # índice entre los 194, recortado
        np.testing.assert_array_equal(banco.dow[k], e["dow"])
        assert banco.dia0[k] == e["dia0"]
        suma, suma2 = suma + e["indice"].sum(), suma2 + (e["indice"] ** 2).sum()
    cuenta = len(SEMILLAS) * 30 * 194
    esperado = np.sqrt(suma2 / cuenta - (suma / cuenta) ** 2)
    assert banco.indice_std_194 == pytest.approx(esperado, rel=1e-9)               # la desviación del índice de la red completa


