"""
test_fuente_generador.py
========================
Fuente de mercado "generador": cada episodio toma un escenario del banco (mercado/fuente_generador.py) en vez de los
días reales. Los bancos de estos tests son sintéticos (10 nodos, escenarios al azar con la forma del banco real), así
que no dependen de los bancos generados con analisis_mercado/.
"""
import os

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pytest

from conftest import N10, agente_chico, generador
from config import DEVICE, MARKET_DIAS_EPISODIO, get_val_worlds
from problem_data import orden_hubs

DIAS = 30


def escribir_banco(ruta, n=40, N=N10, regimen="entrenamiento", semilla=0, nodos=None):
    """Banco sintético con las claves y formas de analisis_mercado/codigo/escenarios_drl.py::banco."""
    rng = np.random.default_rng(semilla)
    cuant = np.sort(rng.uniform(1.0, 4.0, size=(n, DIAS, N, N, 6)).astype(np.float32), axis=-1)
    np.savez_compressed(
        ruta, nodos=orden_hubs()[:N] if nodos is None else np.asarray(nodos), regimen=np.array(regimen),
        loads=rng.integers(0, 12, size=(n, DIAS, N, N)).astype(np.int32), cuant=cuant,
        ltr=rng.uniform(5.0, 40.0, size=(n, DIAS, N)), indice=rng.normal(0.0, 0.15, size=(n, DIAS, N)),
        dow=((rng.integers(0, 7, size=(n, 1)) + np.arange(DIAS)[None, :]) % 7).astype(np.int64),
        dia0=rng.integers(0, DIAS - MARKET_DIAS_EPISODIO + 1, size=n), semilla=np.arange(1, n + 1),
        u_tarifa=rng.random(n), u_cargas=rng.random(n), u_nivel_volumen=rng.random(n), u_nivel_tarifa=rng.random(n))
    return str(ruta)


@pytest.fixture()
def banco(tmp_path):
    from mercado.fuente_generador import BancoEscenarios
    ruta = escribir_banco(tmp_path / "b.npz")
    return BancoEscenarios(ruta, nodos=orden_hubs()[:N10], regimen="entrenamiento")


def test_cada_episodio_es_una_ventana_seguida_de_un_escenario_del_banco(banco):
    B, D = 12, MARKET_DIAS_EPISODIO
    e = banco.escenarios(B, D, generador(2))
    L, Q, T, I, W = (torch.as_tensor(x) for x in (banco.loads, banco.cuant, banco.ltr, banco.indice, banco.dow))
    salidas = set()
    for b in range(B):
        hallado = [(s, d0) for s in range(banco.n) for d0 in range(DIAS - D + 1)
                   if torch.equal(L[s, d0:d0 + D], e.loads[b].cpu())]
        assert len(hallado) == 1, f"el episodio {b} no es una ventana del banco"
        s, d0 = hallado[0]
        salidas.add(d0)
        for dado, banco_t in ((e.cuant, Q), (e.ltr, T), (e.indice, I), (e.dow, W)):          # todo de la MISMA ventana
            assert torch.equal(dado[b].cpu(), banco_t[s, d0:d0 + D])
    assert len(salidas) > 1                                  # el día de salida se sortea (uniforme en 0 … 30 − D)


# ── Despacho por período en MarketProcess ───────────────────────────────────


def test_con_fuente_generador_cada_periodo_lee_su_banco(tmp_path):
    from mercado.market_process import MarketProcess
    from mercado.fuente_generador import adjuntar_fuente, ruta_banco
    market = MarketProcess(N10)
    firma_datos = market.firma_params()
    for periodo, semilla in (("train", 1), ("val", 2), ("test", 3)):
        escribir_banco(ruta_banco("entrenamiento", periodo, N10, carpeta=tmp_path), semilla=semilla)
    adjuntar_fuente(market, "generador", "entrenamiento", carpeta=tmp_path)
    assert market.firma_params() != firma_datos                    # el caché de la evaluación no mezcla fuentes
    dia0 = np.zeros(6, dtype=np.int64)
    por_periodo = {p: market.episodios(p, dia0, MARKET_DIAS_EPISODIO, 90, generador(1)) for p in ("train", "val", "test")}
    assert all(e.indice is not None and e.dia_max == MARKET_DIAS_EPISODIO - 1 for e in por_periodo.values())
    assert not torch.equal(por_periodo["train"].loads, por_periodo["val"].loads)           # bancos distintos
    assert not torch.equal(por_periodo["val"].loads, por_periodo["test"].loads)


# ── El entorno lee del escenario, no de los días reales ─────────────────────

def test_el_entorno_lee_indice_y_dia_de_la_semana_del_escenario(d10, banco):
    """Con la fuente "generador" el índice de mercado, el día de la semana de la salida y el de cada visita salen del
    escenario (ventana de días del banco), no de las tablas por día real de MarketProcess.tensores."""
    from conftest import correr_al_azar
    B, D = 40, MARKET_DIAS_EPISODIO
    esc = banco.escenarios(B, D, generador(11))
    env = d10.env()
    filas = torch.arange(B, device=DEVICE)
    avances = []

    def chequear(env, a, o, activo):
        avance = env.dias_desde_salida
        avances.append(int(avance.max()))
        assert torch.equal(env.start_dow, esc.dow[:, 0])
        assert torch.equal(env.current_dow, esc.dow[filas, avance.clamp(max=D - 1)])
        assert torch.equal(env.market_index, esc.indice[filas, env.current_day])

    correr_al_azar(env, esc, np.arange(B) % N10, semilla=3, al_paso=chequear)
    assert max(avances) > 0                       # hubo visitas en días posteriores a la salida: el chequeo no es trivial


def test_rollout_grabado_copia_indice_y_dow_en_cada_update(d10, banco, monkeypatch):
    """RolloutGrafo (sin grabar) con escenarios del generador en dos updates seguidos, sobre los mismos buffers fijos: da lo
    mismo que am_training._rollout; si no copiara indice y dow, el segundo update vería los del primero."""
    from torch.distributions import Categorical
    import am_training
    from conftest import agente_chico
    from model.critic_head import CriticHead
    from rollout_grafo import RolloutGrafo
    B = 60
    agent = agente_chico(N10)
    torch.manual_seed(0)
    critic = CriticHead(32, 4, 1, 64).to(DEVICE).eval()
    nodos = np.arange(B) % N10
    env = d10.env()
    ent = d10.entradas(env)
    grafo = RolloutGrafo(env, ent, B, capturar=False, compilar=False, cubeta=16, ruido=0.0)
    monkeypatch.setattr(Categorical, "sample", lambda self, sample_shape=torch.Size(): self.logits.argmax(-1))
    with torch.no_grad():
        for semilla in (7, 8):
            esc = banco.escenarios(B, MARKET_DIAS_EPISODIO, generador(semilla))
            tr0, g0 = am_training._rollout(agent, critic, env, esc, nodos, ent, con_greedy=True)
            tr1, g1 = grafo.rollout(agent, critic, esc, nodos)
            assert torch.equal(g0, g1) and set(tr0) == set(tr1)
            for c in tr0:
                if tr0[c].dtype.is_floating_point:
                    assert torch.allclose(tr0[c], tr1[c], atol=1e-5), c
                else:
                    assert torch.equal(tr0[c], tr1[c]), c


# ── "datos" no cambió; entrenamiento y evaluación con la fuente "generador" ─────────────────────────────────


@pytest.fixture()
def con_generador(d10, tmp_path):
    """El mercado de 10 nodos leyendo bancos sintéticos (train, val y test de ambos regímenes) de `tmp_path`; al terminar
    vuelve a "datos" (d10 es compartido por toda la sesión)."""
    from mercado.fuente_generador import adjuntar_fuente, ruta_banco
    for regimen in ("entrenamiento", "alterna"):
        for k, periodo in enumerate(("train", "val", "test")):
            if regimen == "alterna" and periodo == "train":
                continue
            escribir_banco(ruta_banco(regimen, periodo, N10, carpeta=tmp_path), n=get_val_worlds() if periodo == "val" else 40,
                           regimen=regimen, semilla=10 * k + (regimen == "alterna"))

    def usar(regimen):
        adjuntar_fuente(d10.market, "generador", regimen, carpeta=tmp_path)
        return d10.market

    yield usar
    adjuntar_fuente(d10.market, "datos")                 # fuente Y tablas de vuelta a los días reales


@pytest.mark.lento
@pytest.mark.parametrize("regimen", ["entrenamiento", "alterna"])
def test_una_evaluacion_corre_con_la_fuente_generador_en_los_dos_regimenes(d10, con_generador, regimen, s_chico):
    """El DRL y las líneas base se evalúan sobre los mismos escenarios del banco "test" del régimen; las filas llevan el día
    de la semana del escenario y ningún día absoluto."""
    import evaluation as ev
    M = 14
    market = con_generador(regimen)
    df = ev.evaluar_escenarios_simulados(agente_chico(N10, 0), market, d10.tm, d10.dist, d10.diesel, N10, d10.avail,
                                         d10.p95, M=M, verbose=False)
    assert df["escenario"].nunique() == M
    assert {"DRL", "B1", "B2", "B3"} <= set(df["metodo"])
    assert np.isfinite(df["margen"]).all() and (df["dia_abs"] == -1).all()
    # el día de la semana de cada escenario es el del banco "test" de ese régimen en su día de salida
    banco = market.banco("test")
    salida = np.minimum(banco.dia0[:M], banco.dias - MARKET_DIAS_EPISODIO)
    esperado = banco.dow[np.arange(M), salida]
    por_escenario = df.groupby("escenario")["dia_semana"].agg(["min", "max"])
    assert (por_escenario["min"] == por_escenario["max"]).all()                  # todos los métodos, el mismo día de salida
    assert np.array_equal(por_escenario["min"].to_numpy(), esperado[por_escenario.index.to_numpy()])


# ── Banco en carpeta (memmap, recortado a N): el formato de los bancos definitivos ───────────────────────────

def escribir_banco_carpeta(ruta, version=None, **kw):
    """El mismo banco sintético de `escribir_banco`, en el formato de carpeta de mercado/generar_banco.py: un .npy por arreglo y
    `meta.json` (de la versión `version`; por defecto la vigente)."""
    import json
    from mercado.fuente_generador import VERSION_BANCO
    tmp = escribir_banco(str(ruta) + ".tmp.npz", **kw)
    os.makedirs(ruta, exist_ok=True)
    with np.load(tmp) as z:
        for k in ("loads", "cuant", "ltr", "indice", "dow", "dia0", "semilla"):
            np.save(os.path.join(ruta, f"{k}.npy"), z[k])
        indice = z["indice"]                                      # el índice "de los 194": aquí, el mismo de los N nodos
        meta = dict(version=VERSION_BANCO if version is None else version, nodos=[int(x) for x in z["nodos"]], regimen=str(z["regimen"]),
                    n=len(z["semilla"]), dias=DIAS, red_completa=indice.shape[2], indice_std_194=float(indice.std()))
        json.dump(meta, open(os.path.join(ruta, "meta.json"), "w"))
    os.remove(tmp)
    return str(ruta)


def test_banco_en_carpeta_da_las_mismas_ventanas_que_el_npz(tmp_path):
    from mercado.fuente_generador import BancoEscenarios
    kw = dict(n=40, semilla=4)
    npz = BancoEscenarios(escribir_banco(tmp_path / "b.npz", **kw), nodos=orden_hubs()[:N10], regimen="entrenamiento")
    carpeta = BancoEscenarios(escribir_banco_carpeta(tmp_path / "b", **kw), nodos=orden_hubs()[:N10], regimen="entrenamiento",
                              ram_max_gb=0)                           # 0: ni lo que cabe se lee a la RAM
    assert carpeta.n == npz.n == 40 and carpeta.dias == DIAS
    assert isinstance(carpeta.loads, np.memmap) and isinstance(carpeta.cuant, np.memmap)       # no se carga entero a la RAM
    for orden in (False, True):
        a = npz.escenarios(16, MARKET_DIAS_EPISODIO, generador(3), orden=orden)
        b = carpeta.escenarios(16, MARKET_DIAS_EPISODIO, generador(3), orden=orden)
        for campo in ("loads", "cuant", "ltr", "indice", "dow", "clave", "dia0"):
            assert torch.equal(getattr(a, campo), getattr(b, campo)), (orden, campo)


def test_el_banco_copiado_al_dispositivo_da_los_mismos_episodios(banco, monkeypatch):
    """Con el banco en la GPU (`_tensores` devuelve una copia en el dispositivo del sorteo) las ventanas salen exactamente iguales y con el
    mismo flujo aleatorio. Aquí la "copia" es otra copia en la CPU: es la misma ruta de código (índices en el dispositivo del banco)."""
    antes = {orden: banco.escenarios(16, MARKET_DIAS_EPISODIO, generador(5), orden=orden) for orden in (False, True)}
    copia = {k: v.clone() for k, v in banco._t.items()}
    monkeypatch.setattr(type(banco), "_tensores", lambda self, dev: copia)
    for orden in (False, True):
        despues = banco.escenarios(16, MARKET_DIAS_EPISODIO, generador(5), orden=orden)
        for campo in ("loads", "cuant", "ltr", "indice", "dow", "clave", "dia0"):
            assert torch.equal(getattr(antes[orden], campo), getattr(despues, campo)), (orden, campo)


# ── Comprobar los bancos ANTES de borrar nada ────────────────────────────────────────────────────────────


def test_un_banco_en_carpeta_de_otra_version_o_de_otros_nodos_se_rechaza_antes_de_entrenar(tmp_path):
    from mercado.fuente_generador import ruta_banco, verificar_bancos
    carpeta = lambda r, p: ruta_banco(r, p, N10, carpeta=tmp_path)[:-len(".npz")]
    for periodo in ("train", "val", "test"):
        escribir_banco_carpeta(carpeta("entrenamiento", periodo), version=3 if periodo == "val" else None)     # el de val, del generador de numpy
    with pytest.raises(ValueError, match="versión"):
        verificar_bancos(N10, "generador", "entrenamiento", "generador", carpeta=tmp_path)
    escribir_banco_carpeta(carpeta("entrenamiento", "val"))
    escribir_banco_carpeta(carpeta("entrenamiento", "test"), nodos=orden_hubs()[1:N10 + 1])     # otros hubs que los 10 del DRL
    with pytest.raises(ValueError, match="nodos"):
        verificar_bancos(N10, "generador", "entrenamiento", "generador", carpeta=tmp_path)


def test_main_comprueba_los_bancos_antes_de_borrar_los_resultados_anteriores(tmp_path, monkeypatch):
    """Con FUENTE_MERCADO=generador y un banco que falta, main() se detiene antes de `_limpiar_salidas_previas` (que borra los
    resultados y checkpoints del tamaño): hoy el banco se leería recién al empezar a entrenar, con lo anterior ya borrado."""
    import sys
    import config
    import main
    monkeypatch.setattr(config, "FUENTE_MERCADO", "generador")
    monkeypatch.setattr(config, "REGIMEN_MERCADO", "entrenamiento")
    monkeypatch.setattr(config, "BANCOS_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["main.py"])
    for k in ("PRECIO", "EVAL_ONLY", "SOLO_BASELINES", "SOLO_ENTRENAR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NODOS", "20")
    monkeypatch.setenv("GENERAR_BANCOS", "0")                  # sin generar: el banco que falta se avisa
    monkeypatch.setattr(main, "_imprimir_entorno", lambda: None)

    def no_debe_llamarse(*a, **k):
        raise AssertionError("se borraron resultados antes de comprobar los bancos")

    monkeypatch.setattr(main, "_limpiar_salidas_previas", no_debe_llamarse)
    with pytest.raises(FileNotFoundError, match="banco_entrenamiento_train_194nodos"):
        main.main()
