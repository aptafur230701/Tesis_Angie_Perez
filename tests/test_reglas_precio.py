"""
test_reglas_precio.py
=====================
Ablación de la decisión de precio (reglas_precio.py): DRL con precio "mediana" (p50 en todos los tramos), "miope" o
"aprendido", y la comparación pareada entre los tres brazos (comparar_ablacion.py).
"""

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pandas as pd
import pytest

import am_training
import comparar_ablacion
import evaluation as ev
import main
from baselines.politicas import ObsLote, _Estatico, cotizar_regla
from config import DEVICE
from conftest import accion_al_azar, agente_chico, escenarios_sim
from greedy_rollout import greedy_rollout
from pricing import N_NIVELES, indice_nivel
from reglas_precio import REGLAS_ENTRENAMIENTO, crear_regla
from rollout_grafo import RolloutGrafo
from routing_env import OPCION_VACIO

N = 10


def _entornos(d, B=60, pasos=(0, 1, 4)):
    """Entornos con B episodios avanzados `pasos` pasos con acciones válidas al azar: [(env, máscara)]."""
    out = []
    for p in pasos:
        env = d.env()
        masks = env.reset(escenarios_sim(d.market, B, semilla=p), np.random.default_rng(p).integers(0, d.n, size=B))
        gen = torch.Generator(device=DEVICE).manual_seed(p)
        for _ in range(p):
            a, o = accion_al_azar(env, gen)
            _, _, masks = env.step(a, o)
        out.append((env, masks))
    return out


def test_cotizar_regla_en_lote_de_destinos_igual_que_uno_por_uno(d10):
    est = _Estatico(d10.T, d10.dist, d10.diesel, DEVICE)
    for env, masks in _entornos(d10):
        obs = ObsLote.del_entorno(env, masks)
        todos = torch.arange(N, device=DEVICE).expand(obs.B, N)
        for regla in ("mediana", "miope"):
            junto = cotizar_regla(obs, todos, est, regla)
            assert junto.shape == (obs.B, N)
            for j in range(N):
                uno = cotizar_regla(obs, torch.full((obs.B,), j, device=DEVICE), est, regla)
                assert uno.shape == (obs.B,) and torch.equal(junto[:, j], uno)


@pytest.mark.parametrize("nombre", ["mediana", "miope"])
def test_opciones_de_la_regla(d10, nombre):
    regla = crear_regla(nombre, d10.T, d10.dist, d10.diesel, DEVICE)
    est = _Estatico(d10.T, d10.dist, d10.diesel, DEVICE)
    vueltas = 0
    for env, masks in _entornos(d10):
        op, r = env.opciones_validas, regla.opciones(env)
        cotizable = op[..., :N_NIVELES].any(-1)
        assert torch.equal(r.any(-1), op.any(-1))                       # mismos destinos válidos
        assert bool((r.sum(-1) <= 1).all()) and bool((r <= op).all())   # una sola opción, siempre válida
        assert torch.equal(r[..., OPCION_VACIO], op[..., OPCION_VACIO] & ~cotizable)
        elegida = r.long().argmax(-1)
        if nombre == "mediana":                                          # p50 en todo tramo, también en la vuelta
            assert bool((elegida[cotizable] == indice_nivel(0.5)).all())
            filas = torch.arange(env.B, device=DEVICE)
            vueltas += int(((env.current_node != env.start_node) & cotizable[filas, env.start_node]).sum())
        else:
            obs = ObsLote.del_entorno(env, masks)
            for j in range(N):
                esperado = cotizar_regla(obs, torch.full((env.B,), j, device=DEVICE), est, "miope")
                assert torch.equal(elegida[:, j][cotizable[:, j]], esperado[cotizable[:, j]])
    if nombre == "mediana":
        assert vueltas > 0                                               # hubo vueltas a casa cotizables


def test_crear_regla(d10):
    assert REGLAS_ENTRENAMIENTO == ("mediana", "miope", "aprendido")
    assert crear_regla("aprendido", d10.T, d10.dist, d10.diesel, DEVICE) is None
    with pytest.raises(ValueError, match="medina"):
        crear_regla("medina", d10.T, d10.dist, d10.diesel, DEVICE)


# ── Entrenamiento con la regla ───────────────────────────────────────────────

def _critico():
    from model.critic_head import CriticHead
    torch.manual_seed(0)
    return CriticHead(32, 4, 1, 64).to(DEVICE).eval()


def _entradas_con_regla(d, env, nombre):
    from greedy_rollout import EntradasAgente
    regla = crear_regla(nombre, d.T, d.dist, d.diesel, DEVICE)
    return EntradasAgente.crear(env, d.avail, d.est, d.p95, regla=regla), regla


@pytest.mark.parametrize("nombre", ["mediana", "miope"])
def test_el_rollout_con_regla_cotiza_la_regla_y_no_hay_gradiente_de_precio(d10, nombre):
    B = 48
    agent, critic = agente_chico(N), _critico()
    env = d10.env()
    ent, regla = _entradas_con_regla(d10, env, nombre)
    mun, nodos = escenarios_sim(d10.market, B, semilla=7), np.arange(B) % N
    with torch.no_grad():
        tr, r_greedy = am_training._rollout(agent, critic, env, mun, nodos, ent, con_greedy=True)
        assert torch.equal(r_greedy, greedy_rollout(agent, env, mun, nodos, ent).env_reward)
        env2 = d10.env()
        env2.reset(mun, nodos)
        for t in range(int(tr["t"].max()) + 1):
            sel = tr["t"] == t
            ep = tr["ep"][sel]
            filas = torch.arange(ep.numel(), device=DEVICE)
            esperado = regla.opciones(env2)[ep][filas, tr["action"][sel]]           # (n, K+1) one-hot
            assert torch.equal(tr["opcion"][sel], esperado.long().argmax(-1))
            a = torch.zeros(B, dtype=torch.long, device=DEVICE)
            o = torch.full((B,), OPCION_VACIO, dtype=torch.long, device=DEVICE)
            a[ep], o[ep] = tr["action"][sel], tr["opcion"][sel]
            env2.step(a, o)
    assert bool(tr["cotizo"].any())
    f = {k: tr[k] for k in am_training._FEATS + ("opciones", "current_node")}
    _, _, lp, _, h_precio, _, _, _ = am_training._forward(agent, critic, f, tr["mask"], actions_t=tr["action"],
                                                       opcion_t=tr["opcion"])
    assert torch.allclose(lp, tr["log_prob"], atol=1e-5) and float(h_precio.abs().max()) < 1e-6
    agent.zero_grad(set_to_none=True)
    lp.sum().backward()
    cabeza = agent.decoder.precio
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in cabeza.net.parameters())
    assert cabeza.log_tau.grad is None or float(cabeza.log_tau.grad.abs()) == 0.0


def test_la_regla_se_traza_en_un_solo_grafo(d10):
    """Dentro del paso grabado en la GPU: sin cortes del grafo (llamadas a numpy o .item())."""
    import torch._dynamo
    from greedy_rollout import construir_features
    env = d10.env()
    ent, _ = _entradas_con_regla(d10, env, "miope")
    env.reset(escenarios_sim(d10.market, 8, semilla=1), np.arange(8) % N)
    torch._dynamo.reset()
    info = torch._dynamo.explain(construir_features)(env, ent)
    torch._dynamo.reset()
    assert info.graph_break_count == 0, info.break_reasons


@pytest.mark.lento
def test_rollout_grafo_compilado_con_regla_igual_que_sin_compilar(d10, monkeypatch):
    """La regla dentro del paso grabado (compilado con aot_eager: el mismo trazado que en la GPU) da las mismas
    transiciones que am_training._rollout."""
    from torch.distributions import Categorical
    import torch._dynamo
    B = 40
    agent, critic = agente_chico(N), _critico()
    env = d10.env()
    ent, _ = _entradas_con_regla(d10, env, "miope")
    mun, nodos = escenarios_sim(d10.market, B, semilla=7), np.arange(B) % N
    torch._dynamo.reset()
    grafo = RolloutGrafo(env, ent, B, capturar=False, compilar=True, backend="aot_eager", cubeta=16, ruido=0.0)
    monkeypatch.setattr(Categorical, "sample", lambda self, sample_shape=torch.Size(): self.logits.argmax(-1))
    with torch.no_grad():
        tr0, g0 = am_training._rollout(agent, critic, env, mun, nodos, ent, con_greedy=True)
        tr1, g1 = grafo.rollout(agent, critic, mun, nodos)
    assert torch.allclose(g0, g1) and set(tr0) == set(tr1)
    for c in tr0:
        if tr0[c].dtype.is_floating_point:
            assert torch.allclose(tr0[c], tr1[c], atol=1e-5), c
        else:
            assert torch.equal(tr0[c], tr1[c]), c
    torch._dynamo.reset()


def _entrenar(d, monkeypatch, tmp_path, precio):
    monkeypatch.setattr(am_training, "PPO_N_EPISODES_PER_UPDATE", 48)
    monkeypatch.setattr(am_training, "get_n_updates", lambda n: 2)
    return am_training.run_am_training(
        d.tm, d.dist, d.diesel, N, d.market, avail_expected_arr=d.avail, reward_global_p95=d.p95, est_lane=d.est,
        best_checkpoint_path=str(tmp_path / "best.pt"), precio=precio)


@pytest.mark.lento
def test_entrenamiento_corto_con_regla(d10, monkeypatch, tmp_path):
    *_, log = _entrenar(d10, monkeypatch, tmp_path, "mediana")
    assert len(log) == 2
    for e in log:
        assert np.isfinite(e["total_loss"]) and abs(e["entropy_precio"]) < 1e-6
        assert e["nivel_medio"] == indice_nivel(0.5)
    assert torch.load(tmp_path / "best.pt", map_location="cpu")["precio"] == "mediana"


# ── CLI, rutas por brazo y evaluación ────────────────────────────────────────

def test_leer_precios():
    assert main._leer_precios([], {}) == []
    assert main._leer_precios([], {"PRECIO": ""}) == []
    assert main._leer_precios(["--precio", "miope,aprendido"], {}) == ["miope", "aprendido"]
    assert main._leer_precios([], {"PRECIO": "mediana"}) == ["mediana"]
    assert main._leer_precios(["--precio", "miope"], {"PRECIO": "mediana"}) == ["miope"]      # el argumento gana
    for malo in ("medina", "miope,miope", ""):
        with pytest.raises(ValueError):
            main._leer_precios(["--precio", malo], {})


def test_limpiar_un_brazo_no_toca_lo_demas(tmp_path):
    archivos = ("results/20nodes/x.csv", "results/20nodes/precio_miope/a.csv", "results/20nodes/precio_mediana/b.csv",
                "checkpoints/am_checkpoint_20nodes.pt", "checkpoints/precio_miope/am_checkpoint_20nodes.pt",
                "checkpoints/precio_mediana/am_checkpoint_20nodes.pt",
                "checkpoints/precio_mediana/am_checkpoint_20nodes_best.pt", "results/20nodes/ablacion_20nodos.xlsx")
    for a in archivos:
        (tmp_path / a).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / a).write_text("x")
    main._limpiar_brazos([20], ["precio_mediana"], str(tmp_path))
    quedan = {a for a in archivos if (tmp_path / a).exists()}
    # se va lo del brazo y la tabla de la ablación (queda obsoleta)
    borrados = {a for a in archivos if "precio_mediana/" in a or a.endswith("ablacion_20nodos.xlsx")}
    assert quedan == set(archivos) - borrados


def test_una_corrida_normal_no_borra_los_brazos(tmp_path):
    brazos = ("results/20nodes/precio_mediana/escenarios_AM.csv", "checkpoints/precio_mediana/am_checkpoint_20nodes.pt",
              "results/20nodes/ablacion_20nodos.xlsx")
    propios = ("results/20nodes/x.csv", "checkpoints/am_checkpoint_20nodes.pt")
    for a in brazos + propios:
        (tmp_path / a).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / a).write_text("x")
    main._limpiar_salidas_previas([20], str(tmp_path))
    assert {a for a in brazos + propios if (tmp_path / a).exists()} == set(brazos)


def test_la_limpieza_de_arranque_no_borra_el_archivo_de_reanudacion(tmp_path):
    """Una corrida que se relanza tras morir debe encontrar su `_resume.pt`: la limpieza de salidas previas (que borra
    am_checkpoint_<N>nodes*.pt) no puede llevárselo, ni en la corrida normal ni en un brazo de la ablación."""
    resume = ("checkpoints/am_checkpoint_20nodes_resume.pt", "checkpoints/precio_mediana/am_checkpoint_20nodes_resume.pt")
    resto = ("checkpoints/am_checkpoint_20nodes_best.pt", "checkpoints/precio_mediana/am_checkpoint_20nodes_best.pt")
    for a in resume + resto:
        (tmp_path / a).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / a).write_text("x")
    main._limpiar_salidas_previas([20], str(tmp_path))
    main._limpiar_brazos([20], ["precio_mediana"], str(tmp_path))
    assert all((tmp_path / a).exists() for a in resume)                     # la reanudación sobrevive
    assert not (tmp_path / resto[0]).exists() and not (tmp_path / resto[1]).exists()   # lo demás se limpia como antes


def test_cargar_checkpoint_con_otra_regla_falla(tmp_path):
    torch.save({"agent": {}, "critic": {}, "precio": "miope"}, tmp_path / "am_checkpoint_20nodes.pt")
    with pytest.raises(ValueError, match="miope"):
        main._load_agent(str(tmp_path), 20, precio="aprendido")
    torch.save({"agent": {}, "critic": {}}, tmp_path / "am_checkpoint_35nodes.pt")
    with pytest.raises(ValueError, match="aprendido"):
        main._load_agent(str(tmp_path), 35, precio="mediana")


@pytest.mark.parametrize("nombre", ["mediana", "miope"])
def test_evaluacion_de_un_brazo_usa_su_regla(d10, nombre):
    ctx = ev.ContextoEval(agente_chico(N), d10.market, None, d10.tm, d10.dist, d10.diesel, N, d10.avail, d10.p95,
                          precio_drl=nombre)
    mun, nodos = escenarios_sim(d10.market, 24, semilla=9), np.arange(24) % N
    res = ev.ejecutar_lote(ctx.politica("DRL"), ctx.env, mun, nodos, d10.dist)
    cotizaciones = [p for r in res for p in r["pasos"] if p["nivel"] is not None]
    assert cotizaciones
    if nombre == "mediana":
        assert all(p["nivel"] == indice_nivel(0.5) for p in cotizaciones)
    else:                                            # las mismas rutas con la regla miope aplicada desde fuera
        otra = ev.ejecutar_lote(ctx.politica("DRL-dest+miope"), ctx.env, mun, nodos, d10.dist)
        assert [r["margen"] for r in res] == [r["margen"] for r in otra]


# ── Comparación entre brazos ─────────────────────────────────────────────────

def _brazos_sinteticos(tmp_path, M=50, alterar=None):
    """Tres carpetas con escenarios_AM.csv: margen aprendido = base + 30, miope = base + 10, mediana = base."""
    rng = np.random.default_rng(0)
    base = rng.normal(1000.0, 200.0, M)
    comun = dict(modo="simulado", escenario=np.arange(M), nodo_inicio=np.arange(M) % 7, dia_abs=122 + np.arange(M) % 26)
    rutas = {}
    for brazo, extra in (("mediana", 0.0), ("miope", 10.0), ("aprendido", 30.0)):
        drl = pd.DataFrame({**comun, "metodo": "DRL", "margen": base + extra})
        otro = pd.DataFrame({**comun, "metodo": "B1", "margen": base - 99.0})
        df = pd.concat([otro, drl]).sample(frac=1.0, random_state=1)      # el orden de las filas no importa
        if alterar is not None and brazo == "miope":
            df = alterar(df.copy())
        (tmp_path / brazo).mkdir(exist_ok=True)
        df.to_csv(tmp_path / brazo / "escenarios_AM.csv", index=False)
        rutas[brazo] = str(tmp_path / brazo)
    return rutas


@pytest.mark.parametrize("alterar", [
    lambda df: df.assign(dia_abs=df.dia_abs.where(df.escenario != 3, 140)),
    lambda df: df[df.escenario != 3],
], ids=["otro_dia", "faltan_escenarios"])
def test_comparar_ablacion_rechaza_escenarios_distintos(tmp_path, alterar):
    with pytest.raises(ValueError, match="escenarios"):
        comparar_ablacion.comparar(_brazos_sinteticos(tmp_path, alterar=alterar))


# ── Organización de la ablación entre tamaños ────────────────────────────────

def _ckpt(raiz, brazo, N, precio):
    ruta = raiz / "checkpoints" / brazo / f"am_checkpoint_{N}nodes.pt"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"agent": {}, "critic": {}, **({} if precio == "aprendido" else {"precio": precio})}, ruta)


def test_cada_brazo_necesita_su_propio_modelo_de_origen(tmp_path, monkeypatch):
    for n in (50, 100, 150):
        monkeypatch.delenv(f"FUENTE_{n}", raising=False)
    brazos = ["precio_mediana", "precio_aprendido"]
    _ckpt(tmp_path, "precio_mediana", 20, "mediana")
    # El del modelo principal en checkpoints/ no sirve de fuente a un brazo.
    _ckpt(tmp_path, "", 20, "aprendido")
    with pytest.raises(FileNotFoundError, match="precio_aprendido"):
        main._verificar_fuentes([50, 100], brazos, str(tmp_path))
    _ckpt(tmp_path, "precio_aprendido", 20, "aprendido")
    main._verificar_fuentes([50, 100, 150], brazos, str(tmp_path))        # 100 y 150 salen de la misma corrida
    main._verificar_fuentes([20, 50], brazos, str(tmp_path))              # 20 es el primero de la cadena
    with pytest.raises(FileNotFoundError, match="50"):                    # 100 solo: falta el 50 de cada brazo
        main._verificar_fuentes([100], brazos, str(tmp_path))
    with pytest.raises(ValueError, match="orden"):                        # 100 antes que su fuente
        main._verificar_fuentes([100, 50], brazos, str(tmp_path))


def test_un_modelo_de_origen_de_otra_regla_de_precio_se_rechaza(tmp_path, monkeypatch):
    monkeypatch.delenv("FUENTE_50", raising=False)
    _ckpt(tmp_path, "precio_miope", 20, "aprendido")
    with pytest.raises(ValueError, match="aprendido"):
        main._verificar_fuentes([50], ["precio_miope"], str(tmp_path))


def test_la_tabla_de_ablacion_compara_los_brazos_entre_si(tmp_path):
    rutas = _brazos_sinteticos(tmp_path)
    entre = comparar_ablacion.comparar(rutas)
    assert list(entre["comparacion"]) == ["aprendido − mediana", "aprendido − miope", "miope − mediana"]
    assert {"ic95_inf", "ic95_sup", "p_holm", "n_escenarios", "margen_a", "margen_b", "dif_pct"} <= set(entre.columns)
    assert (entre["p_holm"] < 0.05).all()
    assert (entre["dif_pct"] == entre["dif_media_usd"] / entre["margen_b"].abs() * 100).all()
    res = comparar_ablacion.tabla(rutas)
    assert list(res["comparacion"]) == list(entre["comparacion"])
    assert res["dif_media_usd"].tolist() == pytest.approx([30, 20, 10])
    assert list(res["conclusion"]) == ["A gana más"] * 3
    assert (res["n_escenarios"] == 50).all() and res["margen_b"].notna().all()


def test_consolidar_deja_un_archivo_en_la_carpeta_de_cada_tamano(tmp_path):
    for N, completos in ((20, 3), (35, 3), (50, 2)):
        carpeta = tmp_path / "results" / f"{N}nodes"
        carpeta.mkdir(parents=True)
        rutas = _brazos_sinteticos(carpeta)
        for i, (brazo, ruta) in enumerate(rutas.items()):
            if i < completos:
                (carpeta / brazo).rename(carpeta / f"precio_{brazo}")
    res = comparar_ablacion.consolidar(str(tmp_path))
    assert sorted(res["tamano"].unique()) == [20, 35] and len(res) == 6        # 50 está incompleto
    assert sorted(p.relative_to(tmp_path / "results").as_posix() for p in (tmp_path / "results").glob("**/ablacion*"))         == ["20nodes/ablacion_20nodos.xlsx", "35nodes/ablacion_35nodos.xlsx"]
    import openpyxl
    ws = openpyxl.load_workbook(tmp_path / "results" / "20nodes" / "ablacion_20nodos.xlsx")["Ablación"]
    filas = [list(r) for r in ws.iter_rows(values_only=True)]
    texto = " ".join(str(v) for r in filas for v in r if v)
    assert str(filas[0][0]).startswith("CÓMO LEER") and "Brazos de precio entre sí" in texto
    datos = {r[0]: r for r in filas if isinstance(r[1], (int, float))}      # solo las filas de datos
    assert len(datos) == 3
    fila = datos["Precio aprendido − Precio mediana"]
    assert fila[3] == pytest.approx(30.0) and fila[-1] == "A gana más"
    assert ws.cell(1, 1).alignment.wrap_text and ws.column_dimensions["A"].width >= 30
