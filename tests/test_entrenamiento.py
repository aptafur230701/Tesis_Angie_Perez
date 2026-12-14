"""
test_entrenamiento.py
=====================
PPO en el dispositivo (am_training.py) y su validación:

  · validación (ValidacionSimulada): escenarios fijos del período de validación (septiembre), distintos de los de
    evaluación (octubre), reproducible, métricas en rango
  · rollout (normal y grabado en CUDA graph; con ruido 0 coinciden), cada pérdida solo actualiza sus parámetros
  · un entrenamiento corto completo
"""

import os

import numpy as np
import pytest
import torch

import am_training
from config import DEVICE, MARKET_SEED_EVAL, TRAIN_DAYS
from conftest import agente_chico
from evaluation import disenar_escenarios, escenarios_eval
from pricing import N_NIVELES

N = 10


def test_validacion_es_reproducible_y_distinta_de_la_evaluacion(d10):
    env = d10.env()
    val = am_training.ValidacionSimulada(d10.market, env, d10.entradas(env), N)
    # la validación sale en septiembre y nunca toca entrenamiento ni prueba
    ini, fin = d10.market.periodo("val")
    assert TRAIN_DAYS == ini
    dia0 = val.escenarios.dia0.cpu().numpy()
    assert (dia0 >= ini).all() and (dia0 <= fin - 1).all() and val.escenarios.dia_max == fin - 1
    dis = disenar_escenarios(N, 100, d10.market, semilla=MARKET_SEED_EVAL)
    ev_escenarios = escenarios_eval(d10.market, dis["start_day"], dis["dia_max"], MARKET_SEED_EVAL)
    assert dis["start_day"].min() >= fin                                   # la evaluación, en prueba (octubre)
    assert not torch.equal(val.escenarios.clave[:100], ev_escenarios.clave)
    agent = agente_chico(N)
    a, b = val.evaluar(agent), val.evaluar(agent)
    assert a == b
    assert set(a) == {"margen", "valid_rate", "tasa_aceptacion", "nivel_medio", "score"}      # sin B3
    assert 0 < a["valid_rate"] <= 1 and 0 < a["tasa_aceptacion"] <= 1 and 0 <= a["nivel_medio"] <= N_NIVELES - 1
    assert a["score"] == a["margen"]


_SIN_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="la captura de CUDA graphs necesita GPU")


@pytest.mark.parametrize("impl", ["rollout", pytest.param("grafo_gpu", marks=_SIN_GPU)])
def test_rollout_combinado_coincide_con_greedy_y_con_el_entorno(d10, impl):
    """El greedy que corre junto al muestreado (2B filas, solo las activas por la red) da lo mismo que
    greedy_rollout; las transiciones muestreadas, repetidas en un entorno de B filas sin compactar, dan las mismas
    features, máscaras, recompensas y terminación, y el mismo log π y V recalculados sobre el batch completo.
    impl: am_training._rollout y, con GPU, rollout_grafo.RolloutGrafo grabado (verificado contra el paso sin grabar
    al grabar)."""
    from conftest import escenarios_sim
    from greedy_rollout import construir_features, greedy_rollout
    from model.critic_head import CriticHead
    B = 60
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    nodos = np.arange(B) % N
    env = d10.env()
    ent = d10.entradas(env)
    mun = escenarios_sim(d10.market, B, semilla=7)
    ref = greedy_rollout(agent, env, mun, nodos, ent).env_reward
    with torch.no_grad():
        if impl == "rollout":
            tr, r_greedy = am_training._rollout(agent, critic, env, mun, nodos, ent, con_greedy=True)
        else:
            from rollout_grafo import RolloutGrafo
            grafo = RolloutGrafo(env, ent, B, capturar=impl == "grafo_gpu", compilar=False, cubeta=16)
            tr, r_greedy = grafo.rollout(agent, critic, mun, nodos)
            assert grafo.verificado == (impl == "grafo_gpu")
        assert torch.equal(r_greedy, ref)

        env2 = d10.env()
        masks = env2.reset(mun, nodos)
        for t in range(int(tr["t"].max()) + 1):
            sel = tr["t"] == t
            ep = tr["ep"][sel]
            f = construir_features(env2, ent)
            for c in am_training._FEATS + ("opciones", "current_node"):
                assert torch.equal(f[c][ep], tr[c][sel])
            assert torch.equal(masks[ep], tr["mask"][sel])
            a = torch.zeros(B, dtype=torch.long, device=DEVICE)
            o = torch.full((B,), am_training.OPCION_VACIO, dtype=torch.long, device=DEVICE)
            a[ep], o[ep] = tr["action"][sel], tr["opcion"][sel]
            _, _, lp, _, _, v, _, _ = am_training._forward(agent, critic, f, masks, actions_t=a, opcion_t=o)
            assert torch.allclose(lp[ep], tr["log_prob"][sel], atol=1e-5)
            assert torch.allclose(v[ep], tr["value"][sel], atol=1e-5)
            rew, term, masks = env2.step(a, o)
            assert torch.equal(rew[ep], tr["reward"][sel]) and torch.equal(term[ep], tr["done"][sel])


def test_rollout_grafo_sin_ruido_coincide_con_rollout(d10, monkeypatch):
    """RolloutGrafo sin grabar (la misma lógica que se graba en la GPU) con ruido 0 (todo argmax) da las mismas
    transiciones, en el mismo orden, y el mismo greedy que am_training._rollout con el muestreo cambiado por el argmax.
    También en el update siguiente (otros escenarios sobre los mismos buffers fijos), con una validación de otro tamaño en el
    entorno compartido entre medio, y con buffers que no alcanzan (crecen y el update se repite)."""
    from torch.distributions import Categorical
    from conftest import escenarios_sim
    from greedy_rollout import greedy_rollout
    from model.critic_head import CriticHead
    from rollout_grafo import RolloutGrafo
    B = 60
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    nodos = np.arange(B) % N
    env = d10.env()
    ent = d10.entradas(env)
    grafo = RolloutGrafo(env, ent, B, capturar=False, compilar=False, cubeta=16, cap=7, ruido=0.0)
    monkeypatch.setattr(Categorical, "sample", lambda self, sample_shape=torch.Size(): self.logits.argmax(-1))
    with torch.no_grad():
        for semilla in (7, 8):
            mun = escenarios_sim(d10.market, B, semilla=semilla)
            tr0, g0 = am_training._rollout(agent, critic, env, mun, nodos, ent, con_greedy=True)
            tr1, g1 = grafo.rollout(agent, critic, mun, nodos)
            assert torch.equal(g0, g1) and set(tr0) == set(tr1)
            for c in tr0:
                if tr0[c].dtype.is_floating_point:
                    assert torch.allclose(tr0[c], tr1[c], atol=1e-5), c
                else:
                    assert torch.equal(tr0[c], tr1[c]), c
            greedy_rollout(agent, env, escenarios_sim(d10.market, 20, semilla=semilla), np.arange(20) % N, ent)
    assert grafo.cap > 7


def test_cada_perdida_solo_actualiza_sus_parametros(d10):
    """La pérdida de política no llega al crítico ni a la cabeza de continuación (W, L); la de valor solo al crítico;
    la auxiliar de Δ solo a la cabeza de continuación."""
    from conftest import escenarios_sim
    from model.critic_head import CriticHead
    B = 24
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE)
    env = d10.env()
    ent = d10.entradas(env)
    with torch.no_grad():
        tr, _ = am_training._rollout(agent, critic, env, escenarios_sim(d10.market, B, semilla=3), np.arange(B) % N,
                                     ent, con_greedy=False)
    assert bool(tr["cotizo"].any())
    f = {k: tr[k] for k in am_training._FEATS + ("opciones", "current_node")}
    delta = {id(p) for p in agent.decoder.precio.delta.parameters()}

    def tocados(perdida):
        agent.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        _, _, lp, _, _, v, wl, _ = am_training._forward(agent, critic, f, tr["mask"], actions_t=tr["action"],
                                                     opcion_t=tr["opcion"])
        perdida(lp, v, wl).backward()
        a = {id(p) for p in agent.parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        c = any(p.grad is not None and p.grad.abs().sum() > 0 for p in critic.parameters())
        return a, c

    a, c = tocados(lambda lp, v, wl: lp.sum())
    assert a and not (a & delta) and not c
    a, c = tocados(lambda lp, v, wl: v.sum())
    assert not a and c
    a, c = tocados(lambda lp, v, wl: (wl * tr["cotizo"][:, None].float()).sum() + 1e-3 * wl.sum())
    assert a and a <= delta and not c


@pytest.mark.lento
def test_entrenamiento_corto_corre_completo(d10, monkeypatch, tmp_path):
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 48)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: 2)
    ruta = str(tmp_path / "best.pt")
    original, sorteos = d10.market.sortear_escenarios, []

    def espia(*args, **kw):
        esc = original(*args, **kw)
        if "salida" in kw:                                          # los sorteos de los updates (no la validación)
            sorteos.append((kw["salida"], esc))
        return esc

    monkeypatch.setattr(d10.market, "sortear_escenarios", espia)
    agent, _, _, _, log = am_training.run_am_training(
        d10.tm, d10.dist, d10.diesel, N, d10.market, avail_expected_arr=d10.avail, reward_global_p95=d10.p95,
        est_lane=d10.est, best_checkpoint_path=ruta)
    assert len(log) == 2
    # el segundo update se sortea en los mismos tensores que el primero
    assert len(sorteos) == 2 and sorteos[0][0] is None and sorteos[1][0] is sorteos[0][1] is sorteos[1][1]
    # pérdidas finitas, aceptación en (0, 1), diagnóstico de rutas y checkpoint guardado
    for e in log:
        assert np.isfinite(e["reward"]) and np.isfinite(e["total_loss"]) and e["entropy_precio"] > 0
        assert 0 < e["tasa_aceptacion"] < 1 and 0 <= e["nivel_medio"] <= N_NIVELES - 1
        assert np.isfinite(e["delta_loss"]) and np.isfinite(e["delta_medio_usd"]) and e["delta_loss"] > 0
        diag = e["diag_rutas"]
        assert 0 < diag["n_episodes"] <= 48 and 0 <= diag["mean_length"] <= diag["max_length"]
        assert "val" in e and "greedy_reward" in e
    assert os.path.exists(ruta) and set(torch.load(ruta, map_location="cpu")) == {"agent", "critic"}
    assert all(p.device.type == DEVICE.type for p in agent.parameters())

