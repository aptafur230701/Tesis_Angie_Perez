"""
test_exploracion.py
===================
Estudio de exploración: medidas por update (registro_exploracion.py), lanzador de las corridas
(correr_exploracion.py) y figuras (figuras_exploracion.py).
"""

import os
import subprocess
import sys
import threading

import numpy as np
import pandas as pd
import pytest
import torch

import am_training
from config import DEVICE
from conftest import RAIZ, agente_chico, escenarios_sim

N = 10


def _rollout(d10, B=40):
    from model.critic_head import CriticHead
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    env = d10.env()
    with torch.no_grad():
        tr, _ = am_training._rollout(agent, critic, env, escenarios_sim(d10.market, B, semilla=3), np.arange(B) % N,
                                     d10.entradas(env), con_greedy=False)
    return agent, tr


# ── Medidas ──────────────────────────────────────────────────────────────────

def test_medidas_de_exploracion(d10):
    from registro_exploracion import medir_exploracion
    agent, tr = _rollout(d10)
    rng = torch.get_rng_state()
    pesos = {k: v.clone() for k, v in agent.state_dict().items()}
    m = medir_exploracion(agent, tr)
    assert m["destinos_validos"] == pytest.approx(float(tr["mask"].bool().sum(1).float().mean()))
    assert 0 < m["pct_distinto_destino"] <= 100 and 0 < m["pct_distinto_precio"] <= 100
    assert sum(m[f"frac_nivel_{k}"] for k in range(9)) == pytest.approx(1.0)
    # no consume azar ni toca los pesos: el entrenamiento no cambia por medir
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, agent.state_dict()[k]) for k, v in pesos.items())


def test_si_las_acciones_son_las_mas_probables_no_hay_ninguna_distinta(d10):
    from registro_exploracion import medir_exploracion
    agent, tr = _rollout(d10)
    claves = am_training._FEATS + ("opciones", "current_node")
    with torch.no_grad():
        feats = {k: tr[k] for k in claves}
        emb, h_t, logits, glimpse = am_training._tronco_politica(agent, feats, tr["mask"])
        destino = logits.argmax(-1)
        from model.encoder import COT_COLS
        opcion = agent.decoder.greedy_precio(h_t, glimpse, emb, destino, tr["opciones"],
                                             tr["node_feats"][..., COT_COLS])
    m = medir_exploracion(agent, {**tr, "action": destino, "opcion": opcion})
    assert m["pct_distinto_destino"] == 0 and m["pct_distinto_precio"] == 0


def test_medidas_con_precision_mixta(d10):
    """En GPU el rollout corre en fp16/bf16 y las aristas se guardan en ese dtype (am_training._a_guardar)."""
    from registro_exploracion import medir_exploracion
    agent, tr = _rollout(d10)
    amp = torch.bfloat16
    tr = {k: am_training._a_guardar(k, v, amp) for k, v in tr.items()}
    m = medir_exploracion(agent, tr, amp)
    assert 0 <= m["pct_distinto_destino"] <= 100 and 0 <= m["pct_distinto_precio"] <= 100


def test_guardar_registro_solo_si_hay_medidas(tmp_path):
    from registro_exploracion import guardar_registro
    assert guardar_registro(str(tmp_path), [{"update": 1, "entropy": 0.5}]) is None
    ruta = guardar_registro(str(tmp_path), [
        {"update": 1, "entropy": 0.5, "destinos_validos": 3.0,
         "diag_rutas": {"mean_length": 3.5, "p90_length": 5.0, "time_violation_rate": 0.02}},
        {"update": 2, "entropy": 0.4, "destinos_validos": 2.5, "diag_rutas": None, "greedy_reward": 100.0}])
    df = pd.read_csv(ruta)
    assert df["update"].tolist() == [1, 2] and "diag_rutas" not in df and np.isnan(df["greedy_reward"][0])
    assert df["ruta_largo_medio"][0] == 3.5 and df["ruta_largo_p90"][0] == 5 and df["ruta_tasa_atraso"][0] == 0.02
    assert np.isnan(df["ruta_largo_medio"][1])


@pytest.mark.lento
def test_registrar_no_cambia_el_entrenamiento(d10, monkeypatch):
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 48)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: 2)

    def entrenar(registrar):
        monkeypatch.setattr(am_training, "REGISTRO_EXPLORACION", registrar)
        torch.manual_seed(0)
        agent, _, _, _, log = am_training.run_am_training(
            d10.tm, d10.dist, d10.diesel, N, d10.market, avail_expected_arr=d10.avail, reward_global_p95=d10.p95,
            est_lane=d10.est)
        return agent.state_dict(), log

    sin, log_sin = entrenar(False)
    con, log_con = entrenar(True)
    assert all(torch.equal(sin[k], con[k]) for k in sin)
    assert "destinos_validos" not in log_sin[0] and all("pct_distinto_destino" in e for e in log_con)


# ── Coeficientes por variable de entorno ─────────────────────────────────────

def test_coeficientes_y_lr_por_variable_de_entorno():
    codigo = ("import config as c; print(c.PPO_ENTROPY_COEF_START, c.PPO_ENTROPY_COEF_END, "
              "c.PPO_ENTROPY_COEF_PRECIO_START, c.PPO_ENTROPY_COEF_PRECIO_END, c.REGISTRO_EXPLORACION, c.PPO_LR)")
    nombres = ("PPO_ENTROPY_COEF_START", "PPO_ENTROPY_COEF_END", "PPO_ENTROPY_COEF_PRECIO_START",
               "PPO_ENTROPY_COEF_PRECIO_END", "REGISTRO_EXPLORACION", "PPO_LR")
    limpio = {k: v for k, v in os.environ.items() if k not in nombres}

    def leer(extra):
        return subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, env={**limpio, **extra},
                              capture_output=True, text=True, check=True).stdout.split()

    assert leer({}) == ["0.013954", "0.0117046", "0.0712957", "0.030753", "False", "0.000279015"]
    assert leer(dict(zip(nombres, ("0.05", "0.001", "0.15", "0.005", "1", "0.001")))) == [
        "0.05", "0.001", "0.15", "0.005", "True", "0.001"]


# ── Lanzador ─────────────────────────────────────────────────────────────────

def test_entorno_de_cada_corrida():
    from correr_exploracion import CONFIGS, SEMILLAS, entorno_corrida
    assert list(CONFIGS) == ["expl_actual", "expl_annealing_fuerte", "expl_sin_entropia", "expl_lr_bajo",
                             "expl_lr_alto"]
    assert SEMILLAS == (42, 43)
    base = {"PPO_ENTROPY_COEF_END": "9", "PPO_LR": "9", "SEED": "7", "SOLO_ENTRENAR": "1", "PATH": "x"}
    actual = entorno_corrida("expl_actual", 43, "1", base)
    assert actual["BRAZO"] == "expl_actual_s43" and actual["SEED"] == "43" and actual["NODOS"] == "20"
    assert actual["PRECIO"] == "aprendido" and actual["REGISTRO_EXPLORACION"] == "1"
    assert actual["CUDA_VISIBLE_DEVICES"] == "1" and actual["PATH"] == "x"
    assert not any(k.startswith("PPO_") or k == "SOLO_ENTRENAR" for k in actual)          # los de config.py
    sin = entorno_corrida("expl_sin_entropia", 42, None, base)
    assert [sin[k] for k in sorted(sin) if k.startswith("PPO_")] == ["0", "0", "0", "0"]
    assert "CUDA_VISIBLE_DEVICES" not in sin
    fuerte = entorno_corrida("expl_annealing_fuerte", 42, "0", base)
    assert (fuerte["PPO_ENTROPY_COEF_START"], fuerte["PPO_ENTROPY_COEF_END"],
            fuerte["PPO_ENTROPY_COEF_PRECIO_START"], fuerte["PPO_ENTROPY_COEF_PRECIO_END"]) == (
        "0.05", "0.001", "0.15", "0.005")
    for config, factor in (("expl_lr_bajo", 1 / 3), ("expl_lr_alto", 3)):       # solo cambia la tasa de aprendizaje
        e = entorno_corrida(config, 42, "0", base)
        assert float(e["PPO_LR"]) == pytest.approx(0.000279015 * factor)
        assert not any(k.startswith("PPO_ENTROPY") for k in e)


def test_cada_gpu_entrena_todas_las_configuraciones_de_una_semilla():
    from correr_exploracion import CONFIGS, colas_por_gpu
    colas = colas_por_gpu(["0", "1"])
    assert colas == {"0": [(c, 42) for c in CONFIGS], "1": [(c, 43) for c in CONFIGS]}
    assert colas_por_gpu(["0"]) == {"0": [(c, s) for s in (42, 43) for c in CONFIGS]}


def test_las_colas_corren_a_la_vez_y_un_fallo_no_frena_las_demas():
    from correr_exploracion import correr_en_gpus
    juntas = threading.Barrier(2, timeout=5)        # las primeras de cada cola solo avanzan si corren a la vez
    orden, candado = [], threading.Lock()

    def ejecutar(corrida, gpu):
        if corrida in (("a", 42), ("a", 43)):
            juntas.wait()
        with candado:
            orden.append((gpu, corrida))
        if corrida == ("a", 42):
            raise OSError("no arranca")
        return 0

    codigos = correr_en_gpus({"0": [("a", 42), ("b", 42)], "1": [("a", 43), ("b", 43)]}, ejecutar)
    assert codigos[("b", 42)] == codigos[("a", 43)] == codigos[("b", 43)] == 0
    assert "OSError" in codigos[("a", 42)]
    assert [c for g, c in orden if g == "0"] == [("a", 42), ("b", 42)]          # en orden dentro de cada GPU


# ── Figuras ──────────────────────────────────────────────────────────────────

def _corrida_falsa(carpeta, margen_prueba, base=1000.0):
    os.makedirs(carpeta)
    u = np.arange(1, 101)
    df = pd.DataFrame({"update": u, "entropy": 1.0 / u, "entropy_precio": 2.0 - u / 100, "destinos_validos": 3.0,
                       "pct_distinto_destino": 5.0, "pct_distinto_precio": 40.0,
                       "greedy_reward": np.where(u % 10 == 0, base + u, np.nan), "tasa_aceptacion": 0.2,
                       "rechazos_por_ep": 10.0, "ruta_largo_medio": 3.0, "explained_var": 0.9,
                       "kl_divergence": 0.02, **{f"frac_nivel_{k}": 1 / 9 for k in range(9)}})
    df.to_csv(os.path.join(carpeta, "registro_exploracion.csv"), index=False)
    pd.DataFrame({"modo": "simulado", "metodo": ["DRL", "DRL", "B1"],
                  "margen": [margen_prueba - 10, margen_prueba + 10, 0]}).to_csv(
        os.path.join(carpeta, "escenarios_AM.csv"), index=False)


def test_figuras_y_tabla_promedian_las_semillas(tmp_path):
    from figuras_exploracion import corridas_completas, generar
    _corrida_falsa(str(tmp_path / "expl_actual_s42"), 2000)
    _corrida_falsa(str(tmp_path / "expl_actual_s43"), 2200, base=1100.0)
    _corrida_falsa(str(tmp_path / "expl_lr_alto_s42"), 2100)
    os.makedirs(tmp_path / "expl_lr_bajo_s42")                                     # sin terminar: no cuenta
    corridas = corridas_completas(str(tmp_path))
    assert corridas == ["expl_actual_s42", "expl_actual_s43", "expl_lr_alto_s42"]
    tabla = generar(str(tmp_path), corridas).set_index("config")
    actual = tabla.loc["expl_actual"]
    assert actual["semillas"] == 2 and actual["margen_prueba_usd"] == 2100
    assert (actual["margen_prueba_s42"], actual["margen_prueba_s43"]) == (2000, 2200)
    assert actual["margen_validacion_mejor_usd"] == 1150                        # media de 1100 y 1200
    assert actual["margen_validacion_final_usd"] == 1140                        # media de las 3 últimas, por semilla
    assert tabla.loc["expl_lr_alto", "semillas"] == 1 and np.isnan(tabla.loc["expl_lr_alto", "margen_prueba_s43"])
    salida = tmp_path / "exploracion"
    for grupo in ("entropia", "tasa_aprendizaje"):
        for tipo in ("exploracion", "aprendizaje"):
            assert os.path.getsize(salida / f"fig_{tipo}_{grupo}.png") > 0
    assert os.path.getsize(salida / "tabla_margen.csv") > 0
    with pytest.raises(FileNotFoundError, match="expl_x_s42"):                  # nada de figuras incompletas sin aviso
        generar(str(tmp_path), ["expl_actual_s42", "expl_x_s42"])


def test_el_grafico_ppo_pone_la_recompensa_muestreada_en_usd(monkeypatch, tmp_path):
    import evaluation
    from config import REWARD_SCALE_FACTOR
    from matplotlib.axes import Axes
    vistos, original = {}, Axes.plot

    def espia(self, *args, **kw):
        if str(kw.get("label", "")).startswith("Sampled"):
            vistos["y"] = np.asarray(args[1], dtype=float)
        return original(self, *args, **kw)

    monkeypatch.setattr(Axes, "plot", espia)
    log = [{"update": u, "reward": 25.0, "total_loss": 0, "policy_loss": 0, "value_loss": 0, "entropy": 1,
            "kl_divergence": 0, "clip_fraction": 0, "explained_var": 0.5} for u in (1, 2)]
    evaluation.plot_ppo_diagnostics(log, N, str(tmp_path / "ppo.png"))
    assert np.allclose(vistos["y"], 25.0 * REWARD_SCALE_FACTOR)
