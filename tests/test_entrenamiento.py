"""
test_entrenamiento.py
=====================
PPO en el dispositivo (am_training.py) y su validación:

  · validación (ValidacionSimulada): escenarios fijos del período de validación (septiembre), distintos de los de
    evaluación (octubre), reproducible, métricas en rango
  · rollout (normal, grabado y con ruido 0), muestreo, GAE, separación de las pérdidas, pérdidas compiladas
  · un entrenamiento corto completo
"""

import os

import numpy as np
import pytest
import torch

import am_training
from config import DEVICE, MARKET_SEED_EVAL, TRAIN_DAYS, TRAIN_START
from conftest import agente_chico
from evaluation import disenar_escenarios, escenarios_eval
from pricing import N_NIVELES

N = 10


def test_validacion_fija_reproducible_y_distinta_de_la_evaluacion(d10):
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
def test_rollout_combinado_greedy_igual_y_transiciones_consistentes(d10, impl):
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


def test_rollout_grafo_con_ruido_cero_igual_que_rollout(d10, monkeypatch):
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


def test_verificacion_del_grabado_cuenta_episodios_distintos(d10):
    """episodios_distintos: un episodio más corto y una acción cambiada en otro cuentan 2 episodios (aunque el total de
    transiciones cambie y todo quede corrido); el ruido de fp16 en log π no cuenta; una fila greedy distinta, 1."""
    from conftest import escenarios_sim
    from model.critic_head import CriticHead
    from rollout_grafo import RolloutGrafo, episodios_distintos
    B = 40
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    env = d10.env()
    grafo = RolloutGrafo(env, d10.entradas(env), B, capturar=False, compilar=False, cubeta=16, ruido=0.0)
    with torch.no_grad():
        tr, g = grafo.rollout(agent, critic, escenarios_sim(d10.market, B, semilla=3), np.arange(B) % N)
    ref, g_ref = {k: v.clone() for k, v in tr.items()}, g.clone()
    L = env.max_steps
    assert episodios_distintos(ref, ref, B, L, g_ref, g_ref) == (0, 0, [])

    ep, t = ref["ep"], ref["t"]
    largos = torch.bincount(ep, minlength=B)
    e_corto = int(torch.nonzero(largos >= 2)[0])
    quitar = int(torch.nonzero((ep == e_corto) & (t == largos[e_corto] - 1))[0])
    otro = {k: torch.cat([v[:quitar], v[quitar + 1:]]) for k, v in ref.items()}   # e_corto termina un paso antes
    e_accion = (e_corto + 1) % B
    i = int(torch.nonzero((otro["ep"] == e_accion) & (otro["t"] == 0))[0])
    otro["action"][i] = (otro["action"][i] + 1) % N
    otro["log_prob"] = otro["log_prob"] + 1e-2                                    # redondeo de fp16: no cuenta
    g_otro = g_ref.clone()
    g_otro[5] += 100.0
    n_ep, n_rg, claves = episodios_distintos(ref, otro, B, L, g_ref, g_otro)
    assert (n_ep, n_rg) == (2, 1) and "action" in claves and "log_prob" not in claves


def test_muestreo_gumbel_tiene_la_distribucion_de_la_politica():
    """rollout_grafo.decidir: el destino muestreado sigue softmax(logits) (nunca uno enmascarado) y las filas greedy
    toman el argmax."""
    from rollout_grafo import _gumbel
    torch.manual_seed(0)
    logits = torch.tensor([0.0, float("-inf"), 1.0, 0.5]).expand(40000, 4)
    x = (logits + _gumbel(logits)).argmax(-1)
    frec = torch.bincount(x, minlength=4).double() / x.numel()
    assert frec[1] == 0
    assert torch.allclose(frec, torch.softmax(logits[0].double(), -1), atol=0.01)


def test_gae_da_el_retorno_del_estado_siguiente():
    """Dos episodios (3 y 1 pasos), γ = λ = 1: el λ-retorno es la suma de las recompensas que faltan y el retorno
    siguiente es el de la transición t + 1 del mismo episodio (0 en la última)."""
    tr = {"ep": torch.tensor([0, 1, 0, 0], device=DEVICE), "t": torch.tensor([0, 0, 1, 2], device=DEVICE),
          "reward": torch.tensor([1.0, 5.0, 2.0, 3.0], device=DEVICE),
          "value": torch.tensor([0.5, 0.1, -1.0, 2.0], device=DEVICE)}
    _, ret, sig = am_training._gae(tr, 2, 1.0, 1.0)
    torch.testing.assert_close(ret, torch.tensor([6.0, 5.0, 5.0, 3.0], device=DEVICE))
    torch.testing.assert_close(sig, torch.tensor([5.0, 0.0, 3.0, 0.0], device=DEVICE))


def test_cada_perdida_mueve_solo_sus_parametros(d10):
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


def test_perdidas_ppo_compiladas_igual_que_sin_compilar(d10):
    """config.COMPILAR_PPO: _perdidas_ppo pasa por torch.compile (backend aot_eager: el mismo trazado de forward y
    backward que en la GPU, sin compilador de C++) y da la misma pérdida, la misma fila del log y los mismos gradientes
    que sin compilar; cambiar los coeficientes (tensor) no recompila."""
    from conftest import escenarios_sim
    from model.critic_head import CriticHead
    import torch._dynamo
    import torch._dynamo.testing
    B = 48
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE)
    env = d10.env()
    claves = am_training._FEATS + ("opciones", "current_node")
    with torch.no_grad():
        tr, _ = am_training._rollout(agent, critic, env, escenarios_sim(d10.market, B, semilla=4), np.arange(B) % N,
                                     d10.entradas(env), con_greedy=False)
    n = tr["ep"].numel()
    g = torch.Generator().manual_seed(1)
    adv, ret, y, sc = (torch.randn(n, generator=g).to(DEVICE) for _ in range(4))
    agent.train()
    critic.train()

    def args(coefs):
        return (agent, critic, {k: tr[k] for k in claves}, tr["mask"], tr["action"], tr["opcion"], tr["log_prob"],
                ret, adv, tr["cotizo"].float(), tr["gano"], y, sc, coefs, None)

    def correr(fn, coefs):
        agent.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        total, fila = fn(*args(coefs))
        total.backward()
        grads = [p.grad.clone() if p.grad is not None else None
                 for p in list(agent.parameters()) + list(critic.parameters())]
        return total.detach(), fila, grads

    torch._dynamo.reset()
    cuenta = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
    comp = torch.compile(am_training._perdidas_ppo, backend=cuenta, dynamic=False)
    for coefs in ((0.03, 0.02, True, 0.5, 0.2), (0.01, 0.04, False, 0.9, 0.1)):
        c = am_training.coeficientes_ppo(*coefs, device=DEVICE)
        t_e, f_e, g_e = correr(am_training._perdidas_ppo, c)
        t_c, f_c, g_c = correr(comp, c)
        assert torch.allclose(t_e, t_c, atol=1e-5) and torch.allclose(f_e, f_c, atol=1e-5)
        for a, b in zip(g_e, g_c):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.allclose(a, b, atol=1e-5)
    n_frames = cuenta.frame_count
    comp(*args(am_training.coeficientes_ppo(0.5, 0.5, True, 0.3, 0.25, device=DEVICE)))
    assert cuenta.frame_count == n_frames          # coeficientes e hiperparámetros del HPO nuevos: sin recompilar
    torch._dynamo.reset()


@pytest.mark.lento
def test_entrenamiento_corto(d10, monkeypatch, tmp_path):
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
        assert "post_mse" not in e and "post_ev" not in e
        assert np.isfinite(e["delta_loss"]) and np.isfinite(e["delta_medio_usd"]) and e["delta_loss"] > 0
        diag = e["diag_rutas"]
        assert 0 < diag["n_episodes"] <= 48 and 0 <= diag["mean_length"] <= diag["max_length"]
        assert "val" in e and "greedy_reward" in e
    assert not any(k.startswith("post_value") for k in agent.state_dict())
    assert os.path.exists(ruta) and set(torch.load(ruta, map_location="cpu")) == {"agent", "critic"}
    assert all(p.device.type == DEVICE.type for p in agent.parameters())


@pytest.mark.parametrize("impl", ["rollout", "grafo"])
def test_el_critico_corre_despues_del_rollout_y_solo_en_las_muestreadas(d10, impl, monkeypatch):
    """V(s) no interviene en ninguna decisión: el crítico corre una vez terminado el rollout, en bloques de
    FICHAS_CRITICO / N filas y solo sobre las transiciones muestreadas (nunca sobre las filas del greedy)."""
    from conftest import escenarios_sim
    from model.critic_head import CriticHead
    from rollout_grafo import RolloutGrafo
    B = 30
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    nodos = np.arange(B) % N
    env = d10.env()
    ent = d10.entradas(env)
    mun = escenarios_sim(d10.market, B, semilla=7)
    monkeypatch.setattr(am_training, "FICHAS_CRITICO", 16 * N, raising=False)
    vistas = []
    gancho = critic.register_forward_pre_hook(lambda m, args: vistas.append(args[0]["node_feats"].shape[0]))
    with torch.no_grad():
        if impl == "rollout":
            tr, _ = am_training._rollout(agent, critic, env, mun, nodos, ent, con_greedy=True)
        else:
            tr, _ = RolloutGrafo(env, ent, B, capturar=False, compilar=False, cubeta=16).rollout(agent, critic, mun, nodos)
        gancho.remove()
        n = tr["ep"].numel()
        assert n > 16 and sum(vistas) == n and len(vistas) == -(-n // 16)
        entero = critic({k: tr[k] for k in am_training._FEATS + ("current_node",)})
    assert tr["value"].dtype == torch.float32 and torch.allclose(entero, tr["value"], atol=1e-5)


def test_rollout_grafo_sin_copiar_los_escenarios(d10, monkeypatch):
    """copiar_escenarios=False: el grabado usa los tensores del llamador (que sortea cada update en los mismos con
    sortear_escenarios(salida=...)), da lo mismo que _rollout y rechaza unos escenarios en otros tensores."""
    from torch.distributions import Categorical
    from conftest import escenarios_sim, generador
    from model.critic_head import CriticHead
    from rollout_grafo import RolloutGrafo
    B = 30
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    nodos = np.arange(B) % N
    env = d10.env()
    ent = d10.entradas(env)
    grafo = RolloutGrafo(env, ent, B, capturar=False, compilar=False, cubeta=16, ruido=0.0, copiar_escenarios=False)
    monkeypatch.setattr(Categorical, "sample", lambda self, sample_shape=torch.Size(): self.logits.argmax(-1))
    mun = escenarios_sim(d10.market, B, semilla=7)
    with torch.no_grad():
        for semilla in (None, 8):
            if semilla is not None:
                dia0 = np.arange(B) % 40 + TRAIN_START
                mun = d10.market.sortear_escenarios(dia0, 6, TRAIN_DAYS - 1, generador(semilla), salida=mun)
            tr1, g1 = grafo.rollout(agent, critic, mun, nodos)
            assert all(getattr(grafo.escenarios, c) is getattr(mun, c) for c in ("loads", "clave", "ltr", "cuant"))
            tr1 = {k: v.clone() for k, v in tr1.items()}
            g1 = g1.clone()
            tr0, g0 = am_training._rollout(agent, critic, env, mun, nodos, ent, con_greedy=True)
            assert torch.equal(g0, g1) and torch.equal(tr0["action"], tr1["action"])
            assert torch.allclose(tr0["value"], tr1["value"], atol=1e-5)
        with pytest.raises(ValueError):
            grafo.rollout(agent, critic, escenarios_sim(d10.market, B, semilla=9), nodos)


# ── Detector de actor sin aprendizaje ────────────────────────────────────────

def test_vigia_del_actor_corta_solo_con_updates_seguidos_sin_cambio():
    v = am_training.VigiaActor(max_updates=3, kl_min=1e-6)
    for u, kl in enumerate((0.02, 2e-8, 3e-8, 0.01, 1e-9, float("nan")), start=1):
        v.revisar(u, kl)                                      # dos seguidos y se repone: no corta
    with pytest.raises(am_training.ActorSinAprendizaje, match="desde el update 5"):
        v.revisar(7, -1e-9)


def test_el_rollout_sano_no_dice_nada_y_el_malo_dice_donde_nacio_el_no_finito():
    sano = dict.fromkeys(("destino_sin_validos", "precio_sin_validas", "destino_no_finito", "precio_no_finito",
                          "entrada_no_finita"), 0)
    am_training.exigir_rollout_sano(7, sano)
    malo = dict(sano, precio_no_finito=2, entrada_no_finita=0)
    with pytest.raises(am_training.RolloutNoFinito, match=r"update 7.*precio_no_finito=2") as e:
        am_training.exigir_rollout_sano(7, malo)
    assert "entradas" in str(e.value) and "cabeza de precio" in str(e.value)       # la pista de por dónde empezar
    vacia = dict(sano, destino_sin_validos=1)
    with pytest.raises(am_training.RolloutNoFinito, match="máscara"):
        am_training.exigir_rollout_sano(1, vacia)


@pytest.mark.lento
def test_el_entrenamiento_corta_con_un_error_claro_si_el_rollout_deja_filas_malas(d10, monkeypatch):
    from model.decoder import AttentionDecoder
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 32)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: 3)
    lee = AttentionDecoder.leer_diagnostico
    monkeypatch.setattr(AttentionDecoder, "leer_diagnostico",
                        lambda self: dict(lee(self), destino_no_finito=4))
    historial = {}
    with pytest.raises(am_training.RolloutNoFinito, match="update 1"):
        am_training.run_am_training(d10.tm, d10.dist, d10.diesel, N, d10.market, avail_expected_arr=d10.avail,
                                    reward_global_p95=d10.p95, est_lane=d10.est, historial=historial)


# ── Checkpoint reanudable ────────────────────────────────────────────────────

def test_el_guardado_de_reanudacion_es_atomico_y_se_ignora_si_no_es_de_esta_corrida(tmp_path, capsys):
    ruta = str(tmp_path / "am_checkpoint_10nodes_resume.pt")
    firma = {"num_nodes": 10, "n_updates": 40, "seed": 42}
    assert am_training.cargar_reanudacion(ruta, firma) is None                      # no hay archivo: empieza de cero
    am_training.guardar_reanudacion(ruta, {"update": 8, "w": torch.arange(3)}, firma)
    assert os.listdir(tmp_path) == ["am_checkpoint_10nodes_resume.pt"]              # sin restos del archivo temporal
    est = am_training.cargar_reanudacion(ruta, firma)
    assert est["update"] == 8 and torch.equal(est["w"], torch.arange(3))
    assert am_training.cargar_reanudacion(ruta, dict(firma, n_updates=50)) is None  # otra corrida: se ignora y avisa
    assert "no es de esta corrida" in capsys.readouterr().out
    with open(ruta, "wb") as f:
        f.write(b"basura")                                                          # archivo cortado a la mitad
    assert am_training.cargar_reanudacion(ruta, firma) is None
    assert "no se pudo leer" in capsys.readouterr().out


def test_la_ruta_de_reanudacion_sale_de_la_del_mejor_checkpoint():
    assert am_training.ruta_reanudacion("/x/checkpoints/am_checkpoint_200nodes_best.pt") == \
        "/x/checkpoints/am_checkpoint_200nodes_resume.pt"


class _Corte(RuntimeError):
    pass


_EXIGIR_ROLLOUT_SANO = am_training.exigir_rollout_sano       # la de verdad, antes de que ningún test la parche


def _entrenar_corto(d10, monkeypatch, tmp_path, n_updates=4, cada=2, falla_en=None):
    """run_am_training de 32 episodios por update; falla_en = n: lanza _Corte al empezar el update n (1 = el primero)."""
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 32)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: n_updates)
    monkeypatch.setattr(am_training, "RESUME_CADA", cada)

    def sano(update, diag):
        if falla_en is not None and update == falla_en:
            raise _Corte(f"corte simulado en el update {update}")
        _EXIGIR_ROLLOUT_SANO(update, diag)

    monkeypatch.setattr(am_training, "exigir_rollout_sano", sano)
    historial = {}
    ruta = str(tmp_path / "am_checkpoint_10nodes_best.pt")
    try:
        resultado = am_training.run_am_training(
            d10.tm, d10.dist, d10.diesel, N, d10.market, avail_expected_arr=d10.avail, reward_global_p95=d10.p95,
            est_lane=d10.est, best_checkpoint_path=ruta, historial=historial)
    except _Corte:
        resultado = None
    return resultado, historial, ruta


@pytest.mark.lento
def test_un_entrenamiento_cortado_sigue_donde_quedo_y_borra_el_archivo_al_terminar(d10, monkeypatch, tmp_path):
    limpio = tmp_path / "limpio"
    limpio.mkdir()
    _, completo, _ = _entrenar_corto(d10, monkeypatch, limpio)
    _, parcial, ruta = _entrenar_corto(d10, monkeypatch, tmp_path, falla_en=4)
    resume = am_training.ruta_reanudacion(ruta)
    assert os.path.exists(resume) and len(parcial["training_log"]) == 3             # cayó en el 4º; guardó tras el 2º
    resultado, hist, _ = _entrenar_corto(d10, monkeypatch, tmp_path)
    log = hist["training_log"]
    assert resultado is not None and [e["update"] for e in log] == [1, 2, 3, 4]
    # los dos primeros updates son los guardados (no se repiten) y el decaimiento del LR sigue la misma curva
    for a, b in zip(parcial["training_log"][:2], log[:2]):
        assert a["reward"] == b["reward"] and a["total_loss"] == b["total_loss"]
    assert [e["lr_actor"] for e in log] == pytest.approx([e["lr_actor"] for e in completo["training_log"]])
    assert [e.get("reanudado_desde") for e in log] == [None, None, 2, 2]            # quedó anotado en el historial
    assert not os.path.exists(resume)                                               # terminó bien: no queda archivo
    # el tiempo de entrenamiento que se reporta suma los tramos: lo del proceso que murió también cuenta
    assert hist["segundos_previos"] > 0 and "segundos_previos" not in parcial


@pytest.mark.lento
def test_al_reanudar_reaparece_el_mejor_checkpoint_que_borro_la_limpieza_de_arranque(d10, monkeypatch, tmp_path):
    """main.py borra am_checkpoint_<N>nodes_best.pt al arrancar. El entrenamiento solo lo reescribe cuando un update
    mejora la validación: si tras reanudar ninguno supera al mejor de antes del corte, el archivo se perdería (y la
    evaluación lo lee). Se corta la reanudada antes de que valide nada para que no pueda reaparecer por casualidad."""
    # 6 updates, guardado cada 2: queda el del update 4 (la ventana de 3 validaciones ya dio un mejor modelo)
    _, _, ruta = _entrenar_corto(d10, monkeypatch, tmp_path, n_updates=6, falla_en=6)
    guardado = torch.load(am_training.ruta_reanudacion(ruta), map_location="cpu", weights_only=False)
    assert guardado["update"] == 4 and guardado["best_pesos"] is not None
    os.remove(ruta)                                              # lo que hace _limpiar_salidas_previas al relanzar
    resultado, hist, _ = _entrenar_corto(d10, monkeypatch, tmp_path, n_updates=6, falla_en=5)   # reanuda del 4, cae al empezar el 5
    assert resultado is None and "segundos_previos" in hist      # reanudó (y no llegó a validar ningún update)
    assert os.path.exists(ruta)                                  # el mejor de antes del corte está de vuelta


@pytest.mark.lento
def test_al_reanudar_no_se_repiten_los_numeros_aleatorios_del_update_que_fallo(d10, monkeypatch, tmp_path):
    """Si se restauraran los RNG, un fallo que depende de una muestra rara se repetiría idéntico en cada reintento."""
    _, parcial, _ = _entrenar_corto(d10, monkeypatch, tmp_path, falla_en=3)
    otra = tmp_path / "otra"
    otra.mkdir()
    _, otro, _ = _entrenar_corto(d10, monkeypatch, otra)
    _, hist, _ = _entrenar_corto(d10, monkeypatch, tmp_path)
    assert hist["training_log"][2]["reward"] != otro["training_log"][2]["reward"]


def test_sin_ruta_de_checkpoint_o_con_reanudacion_apagada_no_se_escribe_nada(d10, monkeypatch, tmp_path):
    monkeypatch.setattr(am_training, "RESUME_CADA", 0)
    assert am_training.ruta_de_reanudacion_o_none(str(tmp_path / "a_best.pt"), recursos=None) is None
    monkeypatch.setattr(am_training, "RESUME_CADA", 2)
    assert am_training.ruta_de_reanudacion_o_none(None, recursos=None) is None
    assert am_training.ruta_de_reanudacion_o_none(str(tmp_path / "a_best.pt"), recursos=object()) is None   # HPO
    assert am_training.ruta_de_reanudacion_o_none(str(tmp_path / "a_best.pt"), recursos=None).endswith("a_resume.pt")


@pytest.mark.lento
def test_el_entrenamiento_se_detiene_si_el_actor_no_cambia(d10, monkeypatch):
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 32)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: 6)
    monkeypatch.setattr(am_training, "PPO_LR", 0.0)           # el actor no puede moverse
    monkeypatch.setattr(am_training, "VIGIA_ACTOR_UPDATES", 3)
    historial = {}
    with pytest.raises(am_training.ActorSinAprendizaje, match="desde el update 1"):
        am_training.run_am_training(d10.tm, d10.dist, d10.diesel, N, d10.market, avail_expected_arr=d10.avail,
                                    reward_global_p95=d10.p95, est_lane=d10.est, historial=historial)
    assert [e["update"] for e in historial["training_log"]] == [1, 2, 3]     # lo entrenado no se pierde al cortar
    assert len(historial["perdidas"]) == 3 and historial["recompensas"]


def test_la_perdida_del_ppo_incluye_la_penalizacion_del_puntero_atrapado(d10, monkeypatch):
    """Con el puntero atrapado el único gradiente que le llega es el de la penalización, con su peso."""
    from conftest import escenarios_sim
    from model.critic_head import CriticHead
    B = 24
    agent = agente_chico(N)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE)
    env = d10.env()
    with torch.no_grad():
        tr, _ = am_training._rollout(agent, critic, env, escenarios_sim(d10.market, B, semilla=4), np.arange(B) % N,
                                     d10.entradas(env), con_greedy=False)
    n = tr["ep"].numel()
    ceros = torch.zeros(n, device=DEVICE)
    original = agent.decoder.pointer.puntajes
    monkeypatch.setattr(agent.decoder.pointer, "puntajes", lambda c, e: original(c, e) * 1e-3 + 40.0)
    coefs = am_training.coeficientes_ppo(0.01, 0.0, False, 0.0, 0.2, device=DEVICE)
    claves = am_training._FEATS + ("opciones", "current_node")

    def correr(peso):
        monkeypatch.setattr(am_training, "PUNTERO_COEF_ATASCO", peso)
        agent.zero_grad(set_to_none=True)
        total, fila = am_training._perdidas_ppo(
            agent, critic, {k: tr[k] for k in claves}, tr["mask"], tr["action"], tr["opcion"], tr["log_prob"], ceros,
            ceros, tr["cotizo"].float(), tr["gano"], ceros, ceros, coefs, None)
        total.backward()
        g = agent.decoder.pointer.W_q.weight.grad
        return float(total.detach()), 0.0 if g is None else float(g.abs().max()), float(fila[10])

    sin, g_sin, frac = correr(0.0)
    con, g_con, _ = correr(0.01)
    assert g_sin == 0.0 and g_con > 0 and con > sin
    assert 0 < frac <= 1


# ── Último minibatch del PPO ─────────────────────────────────────────────────

@pytest.mark.lento
def test_con_relleno_todos_los_minibatches_del_ppo_van_completos_y_no_hay_pasos_extra(d10, monkeypatch):
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 48)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: 1)
    monkeypatch.setattr(am_training, "PPO_LR", 0.0)           # KL = 0: corren todas las épocas
    monkeypatch.setattr(am_training, "PPO_BATCH_SIZE", 64)
    original, bs = am_training._perdidas_ppo, 64

    def tamanos(rellenar):
        vistos = []
        monkeypatch.setattr(am_training, "PPO_RELLENAR_MINIBATCH", rellenar)
        monkeypatch.setattr(am_training, "_perdidas_ppo",
                            lambda *a: vistos.append(a[5].shape[0]) or original(*a))
        torch.manual_seed(0)
        np.random.seed(0)
        am_training.run_am_training(d10.tm, d10.dist, d10.diesel, N, d10.market, avail_expected_arr=d10.avail,
                                    reward_global_p95=d10.p95, est_lane=d10.est)
        return vistos

    sin, con = tamanos(False), tamanos(True)
    assert len(sin) == len(con) and min(sin) < bs              # mismos pasos del optimizador
    assert con == [bs] * len(con)
