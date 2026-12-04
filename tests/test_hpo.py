"""
test_hpo.py
===========
hpo_optuna.py: espacio de búsqueda, semillas del trabajador, poda y fase de confirmación. El entrenamiento no corre
aquí: la confirmación se prueba pasándole la función que entrena un candidato.
"""

import json
import os

import optuna
import pytest
import torch

import am_training
import config
import hpo_optuna
import main
from conftest import agente_chico

PRECIO = ("PPO_ENTROPY_COEF_PRECIO_START", "PPO_ENTROPY_COEF_PRECIO_END")


@pytest.fixture
def restaurar(monkeypatch):
    """Deja config y am_training como estaban (el HPO escribe en ellos)."""
    for modulo in (config, am_training):
        for nombre in hpo_optuna.HP_TUNEADOS + ("SEED",):
            if hasattr(modulo, nombre):
                monkeypatch.setattr(modulo, nombre, getattr(modulo, nombre))
    yield
    config.set_seeds(config.SEED)


def test_la_busqueda_incluye_la_entropia_del_precio_y_el_primer_trial_es_config(restaurar):
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(hpo_optuna._referencia())
    hps = hpo_optuna._sugerir(study.ask())
    assert set(hps) == set(hpo_optuna.HP_TUNEADOS) and set(PRECIO) <= set(hps)
    for nombre, valor in hps.items():
        assert valor == pytest.approx(getattr(config, nombre)), nombre

    libre = hpo_optuna._sugerir(study.ask())
    assert libre[PRECIO[1]] <= libre[PRECIO[0]]                       # el final se busca como fracción del inicial
    hpo_optuna.aplicar_hiperparametros(libre)
    assert all(getattr(am_training, n) == libre[n] for n in PRECIO)    # lo que lee run_am_training


def test_la_semilla_del_trabajador_llega_a_las_cabezas_con_rng_propio(restaurar):
    def pesos(semilla):
        hpo_optuna._fijar_semilla(semilla)
        agente = agente_chico(10)                    # fija el RNG global: solo puede cambiar el RNG propio
        return {k: v.clone() for k, v in agente.state_dict().items()}

    a, b, c = pesos(42), pesos(43), pesos(42)
    propios = [k for k in a if ("precio.net" in k or "edge_bias.net.0" in k) and k.endswith("weight")]
    assert any("precio" in k for k in propios) and any("edge_bias" in k for k in propios)
    for k in propios:
        assert not torch.equal(a[k], b[k]), k
        assert torch.equal(a[k], c[k]), k
    assert am_training.SEED == 42 and config.SEED == 42


def _estudio(valores):
    """Estudio en memoria: un trial completo por valor; el primero es la referencia (config.py)."""
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(hpo_optuna._referencia(), user_attrs={"referencia": "config.py"})
    for v in valores:
        t = study.ask()
        hpo_optuna._sugerir(t)
        study.tell(t, v)
    return study


def test_candidatos_de_la_confirmacion_los_mejores_mas_la_referencia():
    study = _estudio([10.0, 50.0, 30.0, 40.0, 20.0])
    assert [t.number for t in hpo_optuna._candidatos(study, 2)] == [1, 3, 0]
    assert [t.number for t in hpo_optuna._candidatos(_estudio([90.0, 50.0, 30.0]), 2)] == [0, 1]


def test_la_confirmacion_elige_exporta_y_se_reanuda(tmp_path):
    study = _estudio([10.0, 50.0, 30.0, 40.0])
    ctx = {"num_nodes": 20, "updates": 750, "semillas": [42, 43]}
    llamadas = []

    def correr(trial, hps):
        llamadas.append(trial.number)
        if trial.number == 3 and llamadas.count(3) == 1:
            raise hpo_optuna._FalloEntrenamiento("error de CUDA")
        val = {0: 100.0, 1: 90.0, 3: 120.0}[trial.number]
        return val, {"142": val - 1, "143": val + 1}

    def confirmar():
        return hpo_optuna._confirmar(study, str(tmp_path), ctx, k=2, updates=2000, semillas=[142, 143],
                                     n_jobs=1, correr=correr)

    def exportado():
        with open(tmp_path / "best_ppo_hyperparams.json", encoding="utf-8") as f:
            return json.load(f)

    mejores = confirmar()                                   # el trial 3 falla: gana el 0 aunque la búsqueda dio el 1
    assert sorted(llamadas) == [0, 1, 3] and exportado()["trial"] == 0
    assert mejores == hpo_optuna._a_config(study.trials[0].params)
    llamadas.clear()
    llamadas.append(3)                                      # ya falló una vez
    confirmar()                                             # reanuda: solo repite el que falló
    assert llamadas == [3, 3]
    e = exportado()
    assert e["trial"] == 3 and e["val_score"] == 120.0 and e["confirmacion"]["updates"] == 2000
    assert e["hiperparametros"] == hpo_optuna._a_config(study.trials[3].params)


def test_reserva_de_tiempo_para_la_confirmacion():
    # trial de búsqueda: 1000 s para 750 updates en 1 tanda. Confirmación: 6 candidatos, 2 a la vez, 1500 updates.
    assert hpo_optuna._reserva_confirmacion_s(1000.0, 750, 1, 1500, 1, 6, 2) == pytest.approx(3 * 2000.0)
    # búsqueda en 2 tandas y confirmación en 1; 5 candidatos de a 4 ⇒ 2 rondas
    assert hpo_optuna._reserva_confirmacion_s(1000.0, 500, 2, 500, 1, 5, 4) == pytest.approx(2 * 500.0)
    assert hpo_optuna._reserva_confirmacion_s(1000.0, 750, 1, 2000, 1, 0, 2) == 0.0


def test_limpiar_una_corrida_conserva_la_confirmacion(tmp_path):
    res = tmp_path / "results" / "20nodes"
    res.mkdir(parents=True)
    (res / "confirmacion.json").write_text("{}")
    (res / "escenarios_AM.csv").write_text("")
    main._limpiar_salidas_previas([20], str(tmp_path))
    assert os.listdir(res) == ["confirmacion.json"]
