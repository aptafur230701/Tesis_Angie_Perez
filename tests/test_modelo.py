"""
test_modelo.py
==============
Entradas y salidas del agente (model/, greedy_rollout.py, transfer_learning.py), en tensores:

  · features por nodo (B, N, N_NODE_FEATURES) finitas y en rango; las de continuación (6–13) y las del tablero de hoy
    (14–17) coinciden con una
    referencia con loops; el conjunto factible excluye lanes sin vuelta
  · features de cotización recalculadas a mano
  · decoder: la cabeza de precio respeta las opciones; log π(j, o) = log π(j) + log π(o | j); una sola opción no
    suma log-prob; greedy elige opciones válidas; la cabeza de precio arranca en la miope y no consume el RNG global
  · greedy_rollout: cierra en casa o falla (el tiempo manda si la política nunca vuelve), el margen es Σ lane_reward,
    mismo escenario ⇒ mismo resultado
"""

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from config import (MAX_DURATION, LOADS_EXPECTED_CLIP, COTIZACIONES_MAX_POR_NODO,
                    REWARD_SCALE_FACTOR, TIME_VIOLATION_PENALTY, DEVICE,
                    ACEPTACION_A0, ACEPTACION_B, ACEPTACION_A_MAX, COTIZACION_HORAS)
from conftest import agente_chico, escenario_sintetico, escenarios_sim
from greedy_rollout import EntradasAgente, construir_features, contexto_agente, greedy_rollout
from mercado.market_process import EstadisticasLane
from model.decoder import PriceHead
from model.encoder import (COT_COLS, COT_P, COT_V, N_COT_FEATURES, N_NODE_FEATURES,
                           N_EDGE_FEATURES, build_continuation_features_batch)
from pricing import N_NIVELES, U_NIVELES_ARR, prob_ganar, valor_reintentos
from problem_data import lane_reward
from routing_env import OPCION_VACIO, VectorRoutingEnv

N = 10
CONT = slice(6, 14)
HOY = slice(14, 18)


def np_(x):
    return x.detach().cpu().numpy()


def _estados(d, B=60, pasos=2, semilla=0):
    """Entorno con B episodios avanzados `pasos` pasos con acciones válidas al azar."""
    env = d.env()
    escenarios = escenarios_sim(d.market, B, semilla=semilla)
    nodos = np.random.default_rng(semilla).integers(0, N, size=B)
    env.reset(escenarios, nodos)
    gen = torch.Generator(device=DEVICE).manual_seed(semilla)
    from conftest import accion_al_azar
    activo = env.active.clone()
    for _ in range(pasos):
        a, o = accion_al_azar(env, gen)
        _, term, _ = env.step(a, o)
        activo &= ~term
    feats = construir_features(env, d.entradas(env))
    return env, np.flatnonzero(np_(activo)), feats


def _referencia(d, env, b):
    """Columnas 6–13 de la fila b con loops de Python (definición literal del docstring del encoder)."""
    T, est, p95 = d.T, d.est, d.p95
    i, h, t = int(env.current_node[b]), int(env.start_node[b]), float(env.time_elapsed[b])
    dow0 = int(env.start_dow[b])
    clip = LOADS_EXPECTED_CLIP
    out = np.zeros((N, 8))
    for j in range(N):
        espera = j == i
        termina = j == h and not espera
        tj = t + T[i, j]
        Tjh = 0.0 if j == h else T[j, h]
        dow_j = (dow0 + int(tj // 14)) % 7
        out[j, 0] = Tjh / MAX_DURATION
        out[j, 1] = np.clip((MAX_DURATION - tj - Tjh) / MAX_DURATION, 0, 1)
        if j != h:
            out[j, 2] = np.clip(est.G[dow_j, j, h] / p95, -1, 1)
            out[j, 3] = min(est.L[dow_j, j, h], clip) / clip
        if termina:
            continue
        F = [l for l in range(N) if l not in (i, j, h) and tj + T[j, l] + T[l, h] <= MAX_DURATION]
        if F:
            out[j, 4] = np.clip(max(est.P1[dow_j, j, l] * est.G[dow_j, j, l] for l in F) / p95, -1, 1)
            out[j, 5] = np.mean([min(est.L[dow_j, j, l], clip) / clip for l in F])
        out[j, 6] = len(F) / N
        out[j, 7] = est.A[dow_j, j] / ACEPTACION_A_MAX
    return out


# ── Features por nodo ────────────────────────────────────────────────────────

def test_forma_rango_y_finitud(d10):
    env, _, f = _estados(d10)
    nf = f["node_feats"]
    assert nf.shape == (60, N, N_NODE_FEATURES) and nf.dtype == torch.float32 and nf.device.type == DEVICE.type
    assert torch.isfinite(nf).all()
    cont = np_(nf[:, :, CONT])
    assert cont[:, :, 0].min() >= 0 and cont[:, :, 1].min() >= 0 and cont[:, :, 1].max() <= 1
    assert cont[:, :, [2, 4]].min() >= -1 and cont[:, :, [2, 4]].max() <= 1
    assert cont[:, :, [3, 5, 6]].min() >= 0 and cont[:, :, [3, 5, 6]].max() <= 1
    assert cont[:, :, 7].min() >= -1 and cont[:, :, 7].max() <= 1            # a / A_MAX: puede ser negativo
    for k, forma in (("temporal", (60, 3)), ("market", (60, 1)), ("dow", (60, 7)), ("cot", (60, 2))):
        assert f[k].shape == forma and torch.isfinite(f[k]).all()


def test_columnas_de_continuacion_coinciden_con_referencia_con_loops(d10):
    env, activas, f = _estados(d10, pasos=2, semilla=2)
    assert len(activas) > 0
    for b in activas[:15]:
        np.testing.assert_allclose(np_(f["node_feats"][b, :, CONT]), _referencia(d10, env, b), atol=1e-6)


def _referencia_hoy(d, env, b):
    """Columnas 14–17 (tablero de hoy) de la fila b con loops, leyendo el escenario y las tablas por día directamente."""
    T, p95, clip = d.T, d.p95, LOADS_EXPECTED_CLIP
    i, h, t = int(env.current_node[b]), int(env.start_node[b]), float(env.time_elapsed[b])
    dia = int(env.current_day[b])
    cargas = np_(env.escenarios.loads[b, dia - int(env.escenarios.dia0[b])])
    p50 = np_(env.escenarios.cuant[b, dia - int(env.escenarios.dia0[b]), :, :, 2]).astype(np.float64)
    G = p50 * d.dist - np_(env.costo)
    out = np.zeros((N, 4))
    for j in range(N):
        espera = j == i
        if j != h:
            out[j, 2] = min(cargas[j, h], clip) / clip
            out[j, 3] = np.clip(G[j, h] / p95, -1, 1)
        if j == h and not espera:
            continue
        tj = t + T[i, j]
        F = [l for l in range(N) if l not in (i, j, h) and tj + T[j, l] + T[l, h] <= MAX_DURATION]
        if F:
            out[j, 0] = np.mean([min(cargas[j, l], clip) / clip for l in F])
            con = [G[j, l] for l in F if cargas[j, l] > 0]
            out[j, 1] = np.clip(max(con) / p95, -1, 1) if con else 0.0
    return out


def _referencia_aristas(d, env, b):
    """Features de arista (build_edge_features_batch) de la fila b con loops, leyendo el escenario directamente."""
    T, est, p95, clip = d.T, d.est, d.p95, LOADS_EXPECTED_CLIP
    i, h, t = int(env.current_node[b]), int(env.start_node[b]), float(env.time_elapsed[b])
    dow0 = int(env.start_dow[b])
    dia = int(env.current_day[b])
    cargas = np_(env.escenarios.loads[b, dia - int(env.escenarios.dia0[b])])
    G_hoy = np_(env.escenarios.cuant[b, dia - int(env.escenarios.dia0[b]), :, :, 2]).astype(np.float64) * d.dist - np_(env.costo)
    out = np.zeros((N, N, N_EDGE_FEATURES))
    for j in range(N):
        tj = t + T[i, j]
        dow_j = (dow0 + int(tj // 14)) % 7
        for l in range(N):
            out[j, l, 5] = float(l == h)
            if j == l:
                continue
            Tlh = 0.0 if l == h else T[l, h]
            out[j, l, 0] = T[j, l] / MAX_DURATION
            out[j, l, 1] = float(tj + T[j, l] + Tlh <= MAX_DURATION)
            out[j, l, 2] = min(cargas[j, l], clip) / clip
            out[j, l, 3] = np.clip(G_hoy[j, l] / p95, -1, 1)
            out[j, l, 4] = np.clip(est.P1[dow_j, j, l] * est.G[dow_j, j, l] / p95, -1, 1)
    return out


def test_aristas_coinciden_con_referencia_con_loops(d10):
    env, activas, f = _estados(d10, pasos=2, semilla=22)
    ar = f["aristas"]
    assert ar.shape == (60, N, N, N_EDGE_FEATURES) and torch.isfinite(ar).all()
    for b in activas[:8]:
        np.testing.assert_allclose(np_(ar[b]), _referencia_aristas(d10, env, b), atol=1e-5)


def test_columnas_del_tablero_de_hoy_coinciden_con_referencia_con_loops(d10):
    env, activas, f = _estados(d10, pasos=2, semilla=12)
    assert len(activas) > 0
    hoy = np_(f["node_feats"][:, :, HOY])
    assert hoy[..., [0, 2]].min() >= 0 and hoy[..., [0, 2]].max() <= 1
    assert hoy[..., [1, 3]].min() >= -1 and hoy[..., [1, 3]].max() <= 1
    assert (hoy[..., 0] > 0).any() and (hoy[..., 1] != 0).any()
    for b in activas[:15]:
        np.testing.assert_allclose(hoy[b], _referencia_hoy(d10, env, b), atol=1e-5)


def test_conjunto_factible_excluye_lanes_desde_las_que_no_se_alcanza_a_volver():
    """Con N = 4: ir de j a l = 2 y volver a casa pasa del tiempo máximo, así que su valor (enorme) no cuenta."""
    T = np.full((4, 4), 10.0)
    np.fill_diagonal(T, 0.0)
    T[2, 0] = 70.0
    G = np.zeros((7, 4, 4))
    G[:, 1, 2], G[:, 1, 3] = 100.0, 20.0
    est = EstadisticasLane(L=np.full((7, 4, 4), 5.0), P1=np.ones((7, 4, 4)), G=G, A=np.full((7, 4), -3.0)).a(DEVICE)
    z = torch.zeros(1, dtype=torch.long, device=DEVICE)
    cargas = torch.zeros(1, 4, 4, dtype=torch.int32, device=DEVICE)
    cargas[0, 1, 2], cargas[0, 1, 3], cargas[0, 1, 0] = 9, 3, 7                 # hoy: 1→2 (sin vuelta), 1→3, 1→casa
    margen = torch.zeros(1, 4, 4, dtype=torch.float64, device=DEVICE)
    margen[0, 1, 2], margen[0, 1, 3], margen[0, 1, 0] = 500.0, 30.0, -40.0
    f = np_(build_continuation_features_batch(z, z, torch.zeros(1, device=DEVICE), z,
                                              torch.as_tensor(T, device=DEVICE), est, MAX_DURATION, 100.0,
                                              cargas, margen, z)[0])
    assert f[1, 4] == pytest.approx(0.2) and f[1, 6] == pytest.approx(1 / 4)
    assert f[1, 5] == pytest.approx(5.0 / LOADS_EXPECTED_CLIP)
    assert f[1, 7] == pytest.approx(-3.0 / ACEPTACION_A_MAX)                      # ubicación negativa: feature negativo
    assert f[1, 8] == pytest.approx(3.0 / LOADS_EXPECTED_CLIP) and f[1, 9] == pytest.approx(0.3)   # solo F_1 = {3}
    assert f[1, 10] == pytest.approx(7.0 / LOADS_EXPECTED_CLIP) and f[1, 11] == pytest.approx(-0.4)
    assert (f[0, 10:12] == 0).all()                                               # casa: sin lane de regreso
    # Régimen de hoy (L = 5 en las 16 lanes, 19 cargas en total, todas saliendo de 1).
    assert f[0, 12] == pytest.approx(np.log(20.0 / 81.0) / 2, abs=1e-6) and (f[:, 12] == f[0, 12]).all()
    assert f[1, 13] == pytest.approx(np.log(20.0 / 21.0) / 2, abs=1e-6)
    assert f[1, 14] == pytest.approx(5.0 * 20.0 / 21.0 / LOADS_EXPECTED_CLIP, abs=1e-6)


def test_features_de_cotizacion(d10):
    env, _, f = _estados(d10, pasos=0, semilla=1)
    cot = np_(f["node_feats"][..., COT_COLS])
    assert cot[..., :3].min() >= 0 and cot.min() >= -1 and cot.max() <= 1
    b, l = np.argwhere(cot[..., 2] > 0)[0]
    P = prob_ganar(U_NIVELES_ARR, float(env.ubicacion[b]), float(env.pendiente))
    d_, c_, p_ = float(env.dist_rows[b, l]), float(env.cost_rows[b, l]), np_(env.precios_row[b, l]).astype(float)
    np.testing.assert_allclose(cot[b, l, COT_V], np.clip(P * (p_ * d_ - c_) / d10.p95, -1, 1), atol=1e-5)
    np.testing.assert_allclose(cot[b, l, COT_P], P, atol=1e-6)
    n = int(env.intentos[b, l])
    assert cot[b, l, 2] == pytest.approx(n / COTIZACIONES_MAX_POR_NODO)
    for col, base in ((-2, 0.0), (-1, -c_)):
        V = valor_reintentos(P, p_ * d_ - c_, base, COTIZACIONES_MAX_POR_NODO)[0][n] / d10.p95
        assert cot[b, l, col] == pytest.approx(float(np.clip(V, -1, 1)), abs=1e-5)
    assert (cot[..., 3:][cot[..., 2] == 0] == 0).all()
    assert (cot[np.arange(60), np_(env.current_node)] == 0).all()                       # self-loop
    cotizable = np_(env.opciones_validas[..., :N_NIVELES].any(-1)) & (np.arange(N)[None] != np_(env.current_node)[:, None])
    np.testing.assert_array_equal(cot[..., 2] > 0, cotizable)


def test_las_features_p_ganar_usan_la_creencia_y_no_el_mundo(d10):
    mp = d10.market
    mundo0 = (mp.a0, mp.b, mp.gamma)
    try:
        mp.fijar_creencia(*mundo0)
        mp.a0, mp.b = 0.5, 2.0                                   # otro mundo: el agente no se entera
        env, _, f = _estados(d10, pasos=0, semilla=1)
        cot = np_(f["node_feats"][..., COT_COLS])
        b, l = np.argwhere(cot[..., 2] > 0)[0]
        creida = prob_ganar(U_NIVELES_ARR, float(env.ubicacion[b]), mundo0[1])
        real = prob_ganar(U_NIVELES_ARR, float(env.ubicacion_real[b]), 2.0)
        np.testing.assert_allclose(cot[b, l, COT_P], creida, atol=1e-6)
        assert not np.allclose(creida, real, atol=1e-3)
        np.testing.assert_allclose(np_(f["cot"][:, 0]), np_(env.ubicacion) / ACEPTACION_A_MAX, atol=1e-6)
    finally:
        mp.soltar_creencia()
        mp.a0, mp.b, mp.gamma = mundo0


# ── Decoder ──────────────────────────────────────────────────────────────────

def _decisiones(d):
    agent = agente_chico(N)
    env, _, f = _estados(d, B=32, pasos=0, semilla=2)
    with torch.no_grad():
        h, emb = contexto_agente(agent, f)
    mask = env.opciones_validas.any(-1)
    return agent, h, emb, mask, f["opciones"], f["node_feats"][..., COT_COLS]


def test_act_respeta_opciones_y_logprob_es_la_suma(d10):
    agent, h, emb, mask, op, cot = _decisiones(d10)
    B = h.shape[0]
    filas = torch.arange(B, device=DEVICE)
    with torch.no_grad():
        j, o, lp, h_j, h_o = agent.decoder.act_cotizacion(h, emb, mask, op, cot)
        assert op[filas, j, o].all()
        lp2, _, _, wl, _ = agent.decoder.evaluate_cotizacion(h, emb, mask, op, cot, j, o)
        assert wl.shape == (B, 2)
        torch.testing.assert_close(lp, lp2)
        logits, glimpse = agent.decoder._logits_y_glimpse(h, emb, ~mask)
        lp_j = torch.log_softmax(logits, -1)[filas, j]
        lp_o = agent.decoder._dist_precio(h, glimpse, emb, j, op, cot).log_prob(o)
        torch.testing.assert_close(lp, lp_j + lp_o, atol=1e-5, rtol=1e-5)
        assert (h_j >= 0).all() and (h_o >= 0).all()
        jg, og = agent.decoder.greedy_cotizacion(h, emb, mask, op, cot)
        assert op[filas, jg, og].all()
        # con una sola opción válida, log π(o | j) = 0
        solo = torch.zeros_like(op)
        jj = mask.float().argmax(dim=-1)
        solo[filas, jj, OPCION_VACIO] = True
        lp_o = agent.decoder._dist_precio(h, glimpse, emb, jj, solo, cot).log_prob(
            torch.full((B,), OPCION_VACIO, device=DEVICE))
        torch.testing.assert_close(lp_o, torch.zeros(B, device=DEVICE), atol=1e-6, rtol=0)


def test_categorica_nunca_muestrea_lo_enmascarado_y_la_entropia_es_finita():
    """La probabilidad de lo enmascarado es exactamente 0 (si no, un destino inválido podría salir muestreado y su
    cabeza de precio, toda en -inf, daría NaN), y la entropía, log π y sus gradientes son finitos."""
    from model.decoder import AttentionDecoder
    logits = torch.randn(64, 8, requires_grad=True)
    mask = torch.zeros(64, 8, dtype=torch.bool)
    mask[:, 3:] = True
    mask[:5] = True
    mask[:5, 7] = False                                              # filas con una sola opción válida (la 7)
    dist = AttentionDecoder._categorica(logits.masked_fill(mask, float("-inf")), "test")
    assert (dist.probs[mask] == 0).all()
    assert not mask.gather(1, dist.sample((2000,)).T).any()
    ent, lp = dist.entropy(), dist.log_prob(torch.where(mask[:, 0], 7, 0))
    assert torch.isfinite(ent).all() and torch.isfinite(lp).all()
    torch.testing.assert_close(ent[:5], torch.zeros(5), atol=1e-6, rtol=0)
    (ent.sum() + lp.sum()).backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad[mask] == 0).all()


def test_act_mixto_muestrea_las_primeras_y_argmax_el_resto(d10):
    """act_mixto con n_muestra = B es act_cotizacion (misma semilla); con 0 es greedy_cotizacion; con n intermedio,
    las primeras n filas samplean (log π y entropías solo de ellas) y el resto es el argmax."""
    agent, h, emb, mask, op, cot = _decisiones(d10)
    B, n = h.shape[0], 12
    dec = agent.decoder
    with torch.no_grad():
        torch.manual_seed(5)
        ref = dec.act_cotizacion(h, emb, mask, op, cot)
        torch.manual_seed(5)
        mix = dec.act_mixto(h, emb, mask, op, cot, B)
        for x, y in zip(ref, mix):
            assert torch.equal(x, y)
        jg, og = dec.greedy_cotizacion(h, emb, mask, op, cot)
        j0, o0, lp0, hj0, ho0 = dec.act_mixto(h, emb, mask, op, cot, 0)
        assert torch.equal(j0, jg) and torch.equal(o0, og) and lp0.numel() == hj0.numel() == ho0.numel() == 0
        torch.manual_seed(9)
        ref_n = dec.act_cotizacion(h[:n], emb[:n], mask[:n], op[:n], cot[:n])
        torch.manual_seed(9)
        j, o, lp, hj, ho = dec.act_mixto(h, emb, mask, op, cot, n)
        assert torch.equal(ref_n[0], j[:n]) and torch.equal(ref_n[1], o[:n])
        for x, y in zip(ref_n[2:], (lp, hj, ho)):                 # otro tamaño de batch: igual hasta redondeo
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
        assert torch.equal(j[n:], jg[n:]) and torch.equal(o[n:], og[n:])


_CERO = {"destino_sin_validos": 0, "precio_sin_validas": 0, "destino_no_finito": 0, "precio_no_finito": 0,
         "entrada_no_finita": 0}


def test_el_modo_de_diagnostico_acepta_un_lote_sin_filas_muestreadas(d10, monkeypatch):
    """Con CHECK_TENSORS=1 la validación de torch.distributions revienta con "cannot reshape tensor of 0 elements" si el
    lote es vacío; el rollout lo produce (todo el lote en modo greedy: logits[:0]), y el modo de diagnóstico se caía al
    primer rollout en vez de buscar el NaN."""
    import model.debug_utils as debug_mod
    import model.decoder as decoder_mod
    for modulo in (decoder_mod, debug_mod):             # cada módulo importó su propia copia de la bandera
        monkeypatch.setattr(modulo, "CHECK_TENSORS", True)
    dec = _decisiones(d10)[0].decoder
    assert dec._categorica(torch.zeros(0, 7), "vacío").batch_shape == (0,)
    assert dec._categorica(torch.zeros(3, 7), "con filas").batch_shape == (3,)      # y valida igual si hay filas
    with pytest.raises(RuntimeError, match="NaN"):
        dec._categorica(torch.full((3, 7), float("nan")), "malo")                   # sigue detectando NaN


def _encoder_chico(monkeypatch):
    import model.debug_utils as debug_mod
    import model.encoder as encoder_mod
    for modulo in (encoder_mod, debug_mod):
        monkeypatch.setattr(modulo, "CHECK_TENSORS", True)
    torch.manual_seed(0)
    enc = encoder_mod.AttentionEncoder(d_input=N_NODE_FEATURES, d_h=32, n_heads=4, n_layers=2, d_ff=64, aristas=True)
    nodos = torch.rand(2, 5, N_NODE_FEATURES)
    aristas = torch.rand(2, 5, 5, encoder_mod.N_EDGE_FEATURES)
    return enc, nodos, aristas


def test_el_encoder_con_chequeos_nombra_la_etapa_donde_nace_el_nan(monkeypatch):
    """Con CHECK_TENSORS=1 un NaN en `embeddings` no decía de dónde venía (las features de nodo se validan, las de aristas
    no, y las ramas del encoder tampoco). Ahora el error nombra la primera etapa mala."""
    enc, nodos, aristas = _encoder_chico(monkeypatch)
    enc(nodos, aristas)                                                          # sano: no dice nada
    mala = aristas.clone()
    mala[0, 1, 2, 3] = float("nan")
    with pytest.raises(RuntimeError, match=r"aristas canal 3 \(margen"):          # y dice el canal: 3 = margen de hoy
        enc(nodos, mala)
    with torch.no_grad():
        enc.layers[1].ffn[2].weight[0, 0] = float("nan")                         # la FFN de la 2ª capa
    with pytest.raises(RuntimeError, match=r"capa 1.*FFN"):
        enc(nodos, aristas)


@pytest.mark.parametrize("fp32, esperado", [(True, torch.float32), (False, torch.bfloat16)])
def test_el_encoder_calcula_en_float32_aunque_haya_precision_mixta(monkeypatch, fp32, esperado):
    """Con precisión mixta en fp16 una activación mayor que 65 504 se vuelve infinito en las ramas del encoder (atención,
    FFN, sesgo de aristas) y la LayerNorm siguiente la convierte en NaN: el fallo de N ≥ 150 tras miles de updates. Con
    ENCODER_FP32 el encoder y el sesgo de aristas calculan en float32 dentro del autocast (en CPU se prueba con bf16)."""
    import config
    import model.encoder as encoder_mod
    monkeypatch.setattr(config, "ENCODER_FP32", fp32)
    torch.manual_seed(0)
    enc = encoder_mod.AttentionEncoder(d_input=N_NODE_FEATURES, d_h=32, n_heads=4, n_layers=2, d_ff=64, aristas=True)
    vistos = {}
    for nombre, modulo in (("ffn", enc.layers[1].ffn[2]), ("mha", enc.layers[0].mha.W_o), ("sesgo", enc.edge_bias.net[2])):
        modulo.register_forward_hook(lambda m, i, o, nombre=nombre: vistos.__setitem__(nombre, o.dtype))
    nodos, aristas = torch.rand(2, 5, N_NODE_FEATURES), torch.rand(2, 5, 5, encoder_mod.N_EDGE_FEATURES)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        emb, graf = enc(nodos, aristas)
    assert vistos == {"ffn": esperado, "mha": esperado, "sesgo": esperado}
    assert emb.dtype == esperado and torch.isfinite(emb).all()


def test_el_rollout_sanea_las_filas_malas_y_las_cuenta_en_vez_de_abortar(d10):
    """Una fila sin ningún destino válido deja la distribución en NaN y el multinomial aborta (en la GPU, con un assert
    asíncrono que deja el contexto de CUDA muerto y no dice dónde nació). Antes de muestrear, el decoder cambia esas
    filas por logits iguales y las cuenta (sin sincronizar la GPU); el ciclo de entrenamiento lee el contador una vez
    por update y corta con un error de Python. Con filas sanas el contador queda en cero y el contador no es del
    checkpoint."""
    agent, h, emb, mask, op, cot = _decisiones(d10)
    dec = agent.decoder
    assert not any("diag" in k for k in dec.state_dict())
    with torch.no_grad():
        dec.act_cotizacion(h, emb, mask, op, cot)
        assert dec.leer_diagnostico() == _CERO
        mala = mask.clone()
        mala[:3] = False                                       # tres filas sin ningún destino
        j, o, lp, _, _ = dec.act_cotizacion(h, emb, mala, op, cot)        # no aborta
        assert torch.isfinite(lp[3:]).all()
        d = dec.leer_diagnostico()
        assert d["destino_sin_validos"] == 3 and d["destino_no_finito"] == 0
        assert dec.leer_diagnostico() == _CERO                            # leer reinicia
        mala_o = op.clone()
        mala_o[torch.arange(h.shape[0]), :, :] = False                    # ninguna opción de precio en ningún destino
        dec.act_mixto(h, emb, mask, mala_o, cot, h.shape[0])
        assert dec.leer_diagnostico()["precio_sin_validas"] == h.shape[0]


def test_el_rollout_cuenta_logits_no_finitos_y_entradas_no_finitas(d10):
    agent, h, emb, mask, op, cot = _decisiones(d10)
    dec = agent.decoder
    with torch.no_grad():
        h_mal = h.clone()
        h_mal[2] = float("nan")                                # el contexto de una fila ya llega con NaN
        dec.act_cotizacion(h_mal, emb, mask, op, cot)
        d = dec.leer_diagnostico()
        assert d["entrada_no_finita"] >= 1 and d["destino_no_finito"] >= 1
        emb_mal = emb.clone()
        emb_mal[0, :, 0] = float("inf")
        dec.act_mixto(h, emb_mal, mask, op, cot, 5)
        assert dec.leer_diagnostico()["entrada_no_finita"] >= 1


def test_con_filas_sanas_el_saneado_no_cambia_ni_el_muestreo_ni_el_rng(d10):
    agent, h, emb, mask, op, cot = _decisiones(d10)
    dec = agent.decoder
    with torch.no_grad():
        torch.manual_seed(4)
        a = dec.act_cotizacion(h, emb, mask, op, cot)
        torch.manual_seed(4)
        logits, glimpse = dec._logits_y_glimpse(h, emb, dec._bool_mask(mask))
        j = Categorical(logits=logits.float()).sample()
        assert torch.equal(a[0], j)


def test_cabeza_de_precio_no_consume_rng_y_arranca_en_la_miope():
    torch.manual_seed(123)
    antes = torch.get_rng_state().clone()
    cab = PriceHead(8, N_NIVELES + 1)
    assert torch.equal(antes, torch.get_rng_state())
    with torch.no_grad():
        cab.net[-1].weight.zero_(), cab.net[-1].bias.zero_()
    P = prob_ganar(U_NIVELES_ARR, ACEPTACION_A0, ACEPTACION_B)
    v = P * (0.4 + 0.5 * U_NIVELES_ARR - 0.3)
    cot = torch.zeros(1, N_COT_FEATURES)
    cot[0, COT_V], cot[0, COT_P] = torch.tensor(v, dtype=torch.float32), torch.tensor(P, dtype=torch.float32)
    z = torch.zeros(1, 8)
    with torch.no_grad():
        k0 = int(cab(z, z, z, cot)[0, :N_NIVELES].argmax())
        cab.delta[-1].bias.copy_(torch.tensor([1.0, 0.0]))  # Δ = W − L > 0: ganar vale más ⇒ cotiza más bajo
        k1 = int(cab(z, z, z, cot)[0, :N_NIVELES].argmax())
    assert k0 == int(np.argmax(v)) and k1 == int(np.argmax(v + P)) and k1 < k0


@pytest.mark.parametrize("dispositivo", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU"))])
def test_la_cabeza_de_precio_no_desborda_en_fp16_con_entradas_grandes(dispositivo):
    """Bajo autocast en fp16 una Linear con entradas y pesos grandes pasa de 65504 y da inf; en la cabeza de precio
    eso volvía NaN a (W − L) = inf − inf y a los logits, y el multinomial del rollout abortaba con el assert de CUDA.
    La cabeza corre en float32 aunque el resto de la red esté en 16 bits, y sus salidas son finitas."""
    cab = PriceHead(8, N_NIVELES + 1).to(dispositivo)
    with torch.no_grad():
        cab.net[0].weight.fill_(40.0)
        cab.delta[0].weight.fill_(40.0)
        cab.delta[-1].weight.fill_(1.0)                       # las salidas de delta salen de la capa oculta enorme
    grande = torch.full((4, 8), 300.0, device=dispositivo)
    cot = torch.zeros(4, N_COT_FEATURES, device=dispositivo)
    with torch.autocast(device_type=dispositivo, dtype=torch.float16):
        logits = cab(grande, grande, grande, cot)
        wl = cab.continuacion(grande, grande, grande, cot)
    assert logits.dtype == torch.float32 and wl.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(wl).all()


# ── Rollout greedy (escenario sintético: 1 h por arco) ───────────────────────

NS, MAX_SYN = 9, 30.0


@pytest.fixture(scope="module")
def sint():
    s = escenario_sintetico(NS, precio=5.0, dist=10.0, a=0.0, b=1.0)
    r = np.random.RandomState(0)
    s["est"] = EstadisticasLane(L=r.uniform(0, 30, (7, NS, NS)), P1=r.uniform(0, 1, (7, NS, NS)),
                                G=r.uniform(-50, 200, (7, NS, NS)), A=r.uniform(-3, 3, (7, NS)))
    s["agent"] = agente_chico(NS)
    return s


def _rollout(s, registrar=True):
    env = VectorRoutingEnv(s["T"], s["dist"], s["diesel"], s["mercado"], device=DEVICE, max_duration=MAX_SYN)
    entradas = EntradasAgente.crear(env, None, s["est"], 1.0, max_duration=MAX_SYN)
    escenarios = s["mercado"].escenarios(s["loads"], NS, semilla=100, u_min=0.25)          # con a = 0 y b = 1, u_comp = U ≥ 0.25 > 0.1: p10 gana siempre
    return greedy_rollout(s["agent"], env, escenarios, np.arange(NS), entradas, registrar=registrar)


def _nunca_vuelve_antes(agent):
    """Cotiza p10 en una lane que no vaya a casa mientras haya una; si no, vuelve: obliga a que el tiempo cierre el ciclo."""
    starts = torch.arange(NS, device=DEVICE)

    def pick(h_t, embeddings, mask_t, opciones_t, cot_t):
        rows = torch.arange(mask_t.shape[0], device=DEVICE)
        cotizable = opciones_t[:, :, :-1].any(dim=-1) & mask_t.bool()
        cotizable[rows, starts] = False
        casa = torch.zeros_like(cotizable)
        casa[rows, starts] = True
        j = torch.where(cotizable.any(dim=1, keepdim=True), cotizable, casa & mask_t.bool()).float().argmax(dim=1)
        return j, opciones_t[rows, j].float().argmax(dim=1)
    return pick


def test_greedy_cierra_o_falla(sint):
    res = _rollout(sint)
    assert bool(res.valid.any())
    for s, r, ok, e, raw in zip(range(NS), res.rutas(), np_(res.valid), np_(res.env_reward), np_(res.raw_reward)):
        if ok:
            assert r[0] == r[-1] == s
        else:                                                   # margen recorrido + la penalización
            assert e == pytest.approx(raw / REWARD_SCALE_FACTOR + TIME_VIOLATION_PENALTY, abs=1e-4)
    assert (res.n_ganadas <= res.n_cotizaciones).all()


def test_si_la_politica_nunca_quiere_volver_cierra_el_tiempo_y_el_margen_es_la_suma(sint, monkeypatch):
    monkeypatch.setattr(sint["agent"].decoder, "greedy_cotizacion", _nunca_vuelve_antes(sint["agent"]))
    d, c, p = sint["dist"], sint["diesel"], 5.0 * (1.0 + U_NIVELES_ARR[0])
    res = _rollout(sint)
    assert bool(res.valid.all()) and all(len(r) - 1 > NS and r[0] == r[-1] for r in res.rutas())
    assert torch.equal(res.n_ganadas, res.n_cotizaciones)
    viajo, opciones = np_(res.pasos["viajo"]), np_(res.pasos["opciones"])
    for e, (r, raw) in enumerate(zip(res.rutas(), np_(res.raw_reward))):
        con_carga = opciones[viajo[:, e], e] != OPCION_VACIO       # al límite de tiempo la vuelta puede ir vacía
        assert con_carga[:-1].all()
        assert raw == pytest.approx(sum(float(lane_reward(p, int(g), d[a, b], c[a, b]))
                                        for a, b, g in zip(r[:-1], r[1:], con_carga)))


def test_greedy_real_determinista_y_no_cambia_el_modo_del_agente(d10):
    agent = agente_chico(N).train()
    escenarios = escenarios_sim(d10.market, 32, semilla=8)
    out = []
    for _ in range(2):
        env = d10.env()
        out.append(greedy_rollout(agent, env, escenarios, np.arange(32) % N, d10.entradas(env)))
    assert agent.training
    assert torch.equal(out[0].raw_reward, out[1].raw_reward) and torch.equal(out[0].valid, out[1].valid)


# ── Experimento sin señales de la red (config.SENALES_RED = False) ───────────

def _perturbar_resto_de_la_red(env):
    """Cambia todo lo de HOY que está fuera del nodo actual: cargas y precios de las lanes de otros orígenes y el
    índice de mercado de los otros nodos."""
    esc, tab = env._escenarios, env._tab
    otros = torch.ones((env.B, N), dtype=torch.bool, device=DEVICE)
    otros[env._filas, env.current_node] = False
    originales = (esc.loads, esc.cuant, tab["indice"])
    esc.loads = torch.where(otros[:, None, :, None], esc.loads + 7, esc.loads)
    esc.cuant = torch.where(otros[:, None, :, None, None], esc.cuant * 1.5, esc.cuant)
    return originales, otros


def test_sin_senales_la_entrada_no_depende_de_lo_de_hoy_fuera_del_nodo_actual(d10, monkeypatch):
    import model.encoder as enc
    env, _, _ = _estados(d10, pasos=2, semilla=31)
    entradas = d10.entradas(env)
    b = 0                                                        # índice: se perturba en los nodos ≠ actual de la fila 0
    dia = int(env.current_day[b])
    otros_nodos = [j for j in range(N) if j != int(env.current_node[b])]

    def entradas_agente():
        return {k: v.clone() for k, v in construir_features(env, entradas).items()}

    for senales in (True, False):
        monkeypatch.setattr(enc, "SENALES_RED", senales)
        antes = entradas_agente()
        originales, _ = _perturbar_resto_de_la_red(env)
        indice = originales[2].clone()
        indice[dia, otros_nodos] += 1.0
        env._tab["indice"] = indice
        despues = entradas_agente()
        env._escenarios.loads, env._escenarios.cuant, env._tab["indice"] = originales
        if senales:
            assert not torch.equal(antes["node_feats"], despues["node_feats"])
            assert not torch.equal(antes["aristas"], despues["aristas"])
        else:
            for k in antes:
                filas = slice(b, b + 1) if k == "node_feats" else slice(None)
                assert torch.equal(antes[k][filas], despues[k][filas]), k


def test_sin_senales_conserva_el_nodo_actual_y_el_resto_de_las_columnas(d10, monkeypatch):
    import model.encoder as enc
    env, _, con = _estados(d10, pasos=2, semilla=32)
    monkeypatch.setattr(enc, "SENALES_RED", False)
    sin = construir_features(env, d10.entradas(env))
    filas, cur = torch.arange(env.B, device=DEVICE), env.current_node
    otros = torch.ones((env.B, N), dtype=torch.bool, device=DEVICE)
    otros[filas, cur] = False
    ocultas_otros = [14, 15, 16, 17, 19, 20, enc.INDEX_COL]
    if enc.FEATURES_REGRESO:
        ocultas_otros.append(enc.INDEX_COL - 1)                              # p_regreso usa las cargas de hoy
    resto = [c for c in range(N_NODE_FEATURES) if c not in ocultas_otros + [18]]
    a, s = con["node_feats"], sin["node_feats"]
    assert torch.equal(s[:, :, resto], a[:, :, resto])
    assert (s[:, :, 18] == 0).all()                                            # régimen de toda la red: en todo j
    assert (s[otros][:, ocultas_otros] == 0).all()
    assert torch.equal(s[filas, cur][:, ocultas_otros], a[filas, cur][:, ocultas_otros])     # lo local se ve
    e, f = con["aristas"], sin["aristas"]
    assert torch.equal(f[..., [0, 1, 4, 5]], e[..., [0, 1, 4, 5]])
    assert (f[otros][..., [2, 3]] == 0).all()
    assert torch.equal(f[filas, cur], e[filas, cur])
    for k in ("temporal", "market", "dow", "cot", "opciones", "current_node"):
        assert torch.equal(sin[k], con[k]), k


# ── Entradas de regreso a casa (config.FEATURES_REGRESO) ─────────────────────

def _referencia_regreso(d, env, b, t):
    """Con loops: por destino j ≠ casa, (cotizaciones del regreso j→casa que caben / máximo por visita, probabilidad de
    conseguir carga de vuelta con ellas cotizando la mediana)."""
    T, est = d.T, d.est
    i, h = int(env.current_node[b]), int(env.start_node[b])
    dow0 = int(env.start_dow[b])
    cargas = np_(env.cargas_hoy[b])
    out = np.zeros((N, 2))
    for j in range(N):
        if j == h:
            continue
        tj = t + T[i, j]
        n = int(np.clip(np.floor((MAX_DURATION - tj - T[j, h]) / COTIZACION_HORAS + 1e-6), 0, COTIZACIONES_MAX_POR_NODO))
        dow_j = (dow0 + int(tj // 14)) % 7
        p = 1.0 / (1.0 + np.exp(-est.A[dow_j, j]))
        if int(tj // 14) == int(t // 14):                        # mismo día de mercado: el tablero de hoy
            P = 1.0 - (1.0 - p) ** min(n, cargas[j, h])
        else:                                                     # otro día: P(hay cargas) y cargas dado que hay
            p1 = est.P1[dow_j, j, h]
            P = p1 * (1.0 - (1.0 - p) ** min(n, est.L[dow_j, j, h] / p1)) if p1 > 0 else 0.0
        out[j] = n / COTIZACIONES_MAX_POR_NODO, P
    return out


def _regreso(d, env, t):
    from model.encoder import build_return_features_batch
    return np_(build_return_features_batch(env.current_node, env.start_node, t, env.start_dow, env.T,
                                           d.entradas(env).est, MAX_DURATION, env.cargas_hoy))


def test_entradas_de_regreso_coinciden_con_referencia_con_loops(d10):
    env, activas, _ = _estados(d10, pasos=2, semilla=41)
    horas = np.random.default_rng(41).uniform(0, MAX_DURATION, size=env.B)       # tiempos variados: con y sin holgura
    horas[::3] = np_(env.time_elapsed)[::3]
    t = torch.as_tensor(horas, dtype=torch.float64, device=DEVICE)
    got = _regreso(d10, env, t)
    assert got.shape == (env.B, N, 2) and got.min() >= 0 and got.max() <= 1
    ref = np.stack([_referencia_regreso(d10, env, b, float(horas[b])) for b in range(env.B)])
    np.testing.assert_allclose(got, ref, atol=1e-6)
    assert (ref[..., 0] == 0).any() and ((ref[..., 0] > 0) & (ref[..., 0] < 1)).any() and ref[..., 1].max() > 0.5


def test_entradas_de_regreso_distinguen_cuartos_de_hora(d10):
    env, _, _ = _estados(d10, pasos=0, semilla=42)
    i, h = int(env.current_node[0]), int(env.start_node[0])
    j = next(x for x in range(N) if x not in (i, h))
    justo = MAX_DURATION - d10.T[i, j] - d10.T[j, h]
    for holgura, caben in ((0.24, 0), (0.25, 1), (0.74, 2), (4.99, 19), (5.0, 20), (30.0, 20)):
        t = torch.full((env.B,), justo - holgura, dtype=torch.float64, device=DEVICE)
        assert _regreso(d10, env, t)[0, j, 0] == pytest.approx(caben / COTIZACIONES_MAX_POR_NODO), holgura


def test_FEATURES_REGRESO_agrega_dos_columnas_al_final_de_la_continuacion(d10, monkeypatch):
    import model.encoder as enc
    env, _, _ = _estados(d10, pasos=1, semilla=43)
    e = d10.entradas(env)

    def cont():
        return enc.build_continuation_features_batch(env.current_node, env.start_node, env.time_elapsed, env.start_dow,
                                                     env.T, e.est, MAX_DURATION, e.p95, env.cargas_hoy,
                                                     env.margen_hoy, env.current_dow)

    monkeypatch.setattr(enc, "FEATURES_REGRESO", False)
    sin = cont()
    monkeypatch.setattr(enc, "FEATURES_REGRESO", True)
    con = cont()
    assert con.shape[2] == sin.shape[2] + 2 and torch.equal(con[..., :-2], sin)
    np.testing.assert_allclose(np_(con[..., -2:]), _regreso(d10, env, env.time_elapsed), atol=1e-6)


# ── Puntero atrapado (saturación del tanh) ───────────────────────────────────

def test_el_puntero_calcula_el_tanh_en_float32_aun_con_precision_mixta():
    """En 16 bits el gradiente de 10·tanh(s) es exactamente 0 desde s ≈ 5 (en float32, no)."""
    from model.decoder import PointerAttention
    p = PointerAttention(4)
    with torch.no_grad():
        p.W_q.weight.copy_(torch.eye(4))
        p.W_k.weight.copy_(torch.eye(4))
    context = torch.tensor([[12.0, 0.0, 0.0, 0.0]], requires_grad=True)        # score = 12·1/√4 = 6
    embeddings = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = p(context, embeddings)
    assert logits.dtype == torch.float32
    logits.sum().backward()
    assert context.grad[0, 0] > 0


def test_penalizacion_de_atasco_solo_con_todos_los_validos_saturados_del_mismo_lado():
    from model.decoder import penalizacion_atasco
    s = torch.tensor([[8.0, 7.0, -9.0],       # válidos 0 y 1, los dos arriba: atrapada
                      [-8.0, -7.0, 9.0],      # válidos 0 y 1, los dos abajo: atrapada
                      [8.0, -7.0, 0.0],       # saturados de lados distintos: sana
                      [8.0, 1.0, 8.0],        # uno en la zona viva: sana
                      [8.0, 9.0, 9.0]],       # un solo válido: no hay nada que decidir
                     requires_grad=True)
    validos = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    pen = penalizacion_atasco(s, validos, 3.0)
    torch.testing.assert_close(pen.detach(), torch.tensor([(25.0 + 16.0) / 2, (25.0 + 16.0) / 2, 0.0, 0.0, 0.0]))
    pen.sum().backward()
    assert (s.grad[0, :2] > 0).all() and (s.grad[1, :2] < 0).all()        # el descenso los trae hacia el umbral
    assert s.grad[0, 2] == 0 and (s.grad[2:] == 0).all()                  # los inválidos y las filas sanas, nada


def test_con_el_puntero_atrapado_la_politica_no_da_gradiente_y_la_penalizacion_si(d10, monkeypatch):
    agent, h, emb, mask, op, cot = _decisiones(d10)
    B = h.shape[0]
    filas = torch.arange(B, device=DEVICE)
    with torch.no_grad():
        j, o, *_ = agent.decoder.act_cotizacion(h, emb, mask, op, cot)
    original = agent.decoder.pointer.puntajes
    monkeypatch.setattr(agent.decoder.pointer, "puntajes", lambda c, e: original(c, e) * 1e-3 + 40.0)
    W = agent.decoder.pointer.W_q.weight
    lp, h_j, _, _, atasco = agent.decoder.evaluate_cotizacion(h, emb, mask, op, cot, j, o)
    varias = mask.sum(-1) >= 2
    assert atasco.shape == (B,) and varias.any() and (atasco[varias] > 0).all() and (atasco[~varias] == 0).all()
    g_politica = torch.autograd.grad(lp.sum() + h_j.sum(), W, retain_graph=True, allow_unused=True)[0]
    assert g_politica is None or float(g_politica.abs().max()) == 0.0
    assert float(torch.autograd.grad(atasco.sum(), W)[0].abs().max()) > 0


# ── Atención: sin desborde en 16 bits y con Q y K normalizados ───────────────

@pytest.mark.parametrize("norma", [False, True])
@pytest.mark.parametrize("capa", ["encoder", "glimpse"])
def test_la_atencion_no_desborda_con_precision_mixta(capa, norma, monkeypatch):
    """Q·Kᵀ de 16 bits pasa a infinito desde 65 504 y la softmax a NaN. Sin la normalización de Q y K lo evita el
    producto en float32; con ella, la cota."""
    import config
    from model.decoder import GlimpseAttention
    from model.encoder import MultiHeadSelfAttention
    monkeypatch.setattr(config, "AM_NORMA_QK", norma)
    torch.manual_seed(0)
    m = (MultiHeadSelfAttention if capa == "encoder" else GlimpseAttention)(32, 4)
    with torch.no_grad():
        m.W_q.weight.mul_(1000.0)
        m.W_k.weight.mul_(1000.0)
    x = torch.randn(3, 6, 32)
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        y = m(x) if capa == "encoder" else m(x[:, 0], x, torch.zeros(3, 6, dtype=torch.bool))
    assert torch.isfinite(y).all()
    y.float().sum().backward()
    assert torch.isfinite(m.W_q.weight.grad).all()


@pytest.mark.parametrize("capa", ["encoder", "glimpse"])
def test_con_norma_qk_la_escala_de_W_q_y_W_k_no_cambia_la_atencion(capa, monkeypatch):
    import config
    from model.decoder import GlimpseAttention
    from model.encoder import MultiHeadSelfAttention
    monkeypatch.setattr(config, "AM_NORMA_QK", True)
    torch.manual_seed(0)
    m = (MultiHeadSelfAttention if capa == "encoder" else GlimpseAttention)(32, 4)
    x = torch.randn(3, 6, 32)
    f = lambda: m(x) if capa == "encoder" else m(x[:, 0], x, torch.zeros(3, 6, dtype=torch.bool))
    with torch.no_grad():
        antes = f()
        m.W_q.weight.mul_(1000.0)
        m.W_k.weight.mul_(1000.0)
        torch.testing.assert_close(f(), antes, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("guardado", [False, True])
def test_un_checkpoint_con_otra_normalizacion_qk_no_se_carga(guardado, tmp_path, monkeypatch):
    """Sin este rechazo las normas que faltan (o sobran) se ignoran en silencio y el modelo cargado es otro."""
    import config
    from model.critic_head import CriticHead
    from transfer_learning import load_checkpoint_compatible
    monkeypatch.setattr(config, "AM_NORMA_QK", guardado)
    agent = agente_chico(N)
    critic = CriticHead(32, 4, config.CRITIC_N_LAYERS, 64)
    ruta = str(tmp_path / "ck.pt")
    torch.save({"agent": agent.state_dict(), "critic": critic.state_dict()}, ruta)
    load_checkpoint_compatible(ruta, N, 32, 4, 1, 64, verbose=False)
    monkeypatch.setattr(config, "AM_NORMA_QK", not guardado)
    with pytest.raises(ValueError, match="AM_NORMA_QK"):
        load_checkpoint_compatible(ruta, N, 32, 4, 1, 64, verbose=False)


@pytest.mark.parametrize("acotados, dtype", [(True, torch.float16), (False, torch.float32)])
def test_el_producto_va_en_16_bits_solo_si_q_y_k_vienen_normalizados(acotados, dtype):
    from model.encoder import compatibilidad
    Q = K = torch.randn(2, 4, 6, 8)
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        s = compatibilidad(Q, K, torch.zeros(2, 4, 6, 6), acotados=acotados)
    assert s.dtype == dtype
    torch.testing.assert_close(s.float(), Q @ K.transpose(-2, -1) / 8 ** 0.5, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("en_gpu, activo, esperado", [(True, True, "high"), (True, False, "highest"), (False, True, "highest")])
def test_tf32_solo_se_habilita_en_gpu_y_si_se_pide(en_gpu, activo, esperado):
    """TF32 acelera las matmul de float32 (el encoder va en float32) con el mismo rango, así que no reintroduce el
    desborde de fp16; en CPU no hace nada."""
    import config
    previo = torch.get_float32_matmul_precision()
    try:
        config.configurar_tf32(en_gpu, activo)
        assert torch.get_float32_matmul_precision() == esperado
    finally:
        torch.set_float32_matmul_precision(previo)
