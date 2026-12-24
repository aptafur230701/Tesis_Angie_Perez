"""
test_solo.py
============
Las dos corridas parciales de main.py para repartir el trabajo entre máquinas:
  · SOLO_ENTRENAR=1   entrena y guarda, sin tabla de B3, sin evaluación y sin tabla de la ablación;
  · SOLO_BASELINES=1  tabla de B3, baselines y cota en el caché de la evaluación, sin modelo y sin borrar nada.
"""

import os

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pandas as pd
import pytest

import evaluation as ev
import main
from conftest import agente_chico

N = 10


@pytest.fixture(autouse=True)
def sin_variables(monkeypatch):
    for nombre in ("SOLO_ENTRENAR", "SOLO_BASELINES", "EVAL_ONLY", "PRECIO", "NODOS"):
        monkeypatch.delenv(nombre, raising=False)


def _prohibido(que):
    def f(*a, **kw):
        raise AssertionError(f"no debía llamarse: {que}")
    return f


# ── SOLO_ENTRENAR ────────────────────────────────────────────────────────────

def test_solo_entrenar_guarda_el_entrenamiento_y_no_evalua(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLO_ENTRENAR", "1")
    monkeypatch.setattr(main, "build_agent_for_training", lambda *a, **kw: (None, None))
    monkeypatch.setattr(main, "_run_am", lambda *a, **kw: (None, None, [1.0], [1.0], 123.4, [{"update": 1}]))
    monkeypatch.setattr(main, "plot_ppo_diagnostics", lambda *a, **kw: None)
    monkeypatch.setattr(main, "_evaluate_and_report", _prohibido("la evaluación"))
    salida = str(tmp_path)
    main._entrenar_y_evaluar(20, salida, False, True, False, False, [], salida, salida, None, None, None, None, 1.0,
                             None, None, None, "mediana")
    assert not list(tmp_path.glob("training_log*"))
    assert main._tiempo_entrenamiento_previo(salida) == 123.4          # lo que reportará la evaluación posterior


def test_solo_entrenar_no_lanza_la_tabla_de_b3(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLO_ENTRENAR", "1")
    monkeypatch.setattr(main.TablaB3EnParalelo, "lanzar", _prohibido("la tabla de B3 en paralelo"))
    monkeypatch.setattr(main, "load_matrices", lambda n: (None,) * 8)
    monkeypatch.setattr(main, "asegurar_parametros", lambda: None)

    class Mercado:
        def __init__(self, n): pass
        def estadisticas_dow(self, *a): return None

    monkeypatch.setattr(main, "MarketProcess", Mercado)
    llamadas = []
    monkeypatch.setattr(main, "_entrenar_y_evaluar", lambda *a, **kw: llamadas.append(a))
    main._run_one_size(20, str(tmp_path), False, True, False, False)
    assert len(llamadas) == 1


@pytest.mark.parametrize("solo", [True, False])
def test_solo_entrenar_no_encola_la_tabla_ni_compara_los_brazos(tmp_path, monkeypatch, solo):
    if solo:
        monkeypatch.setenv("SOLO_ENTRENAR", "1")
    comandos, consolidadas = [], []
    monkeypatch.setattr(main, "asegurar_parametros", lambda: None)
    monkeypatch.setattr(main, "gpus_fisicas", lambda: ["0"])
    monkeypatch.setattr(main, "_correr_con_prefijo", lambda cmd, e, prefijo, log: comandos.append(prefijo) or 0)

    def consolidar(raiz):
        consolidadas.append(raiz)
        return pd.DataFrame()

    monkeypatch.setattr(main.comparar_ablacion, "consolidar", consolidar)
    ok = main._correr_brazos({"precio_mediana": {"PRECIO": "mediana"}}, [20, 50], str(tmp_path))
    assert ok == ["precio_mediana"]
    if solo:
        assert comandos == ["precio_mediana"] and not consolidadas
    else:                                                  # sin la variable, como siempre
        assert comandos == ["tabla B3 20n", "tabla B3 50n", "precio_mediana"] and consolidadas


# ── SOLO_BASELINES ───────────────────────────────────────────────────────────

def test_la_evaluacion_reutiliza_los_baselines_calculados_sin_modelo(d10, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ub_im", lambda market, esc, *a, **kw: np.full(esc.B, 1e6))
    ruta = str(tmp_path / "base.pkl")
    previo = ev.calcular_baselines(d10.market, None, d10.tm, d10.dist, d10.diesel, N, M=7, verbose=False,
                                   cache_path=ruta)
    assert set(previo["metodo"]) == {"B1", "B2"} and len(previo) == 14
    monkeypatch.setattr(ev, "ub_im", _prohibido("UB-IM"))
    monkeypatch.setattr(ev, "_correr_baselines", _prohibido("los baselines"))
    df = ev.evaluar_escenarios_simulados(agente_chico(N), d10.market, None, d10.tm, d10.dist, d10.diesel, N,
                                         d10.avail, d10.p95, M=7, verbose=False, cache_path=ruta)
    for metodo in ("B1", "B2"):
        np.testing.assert_array_equal(df[df.metodo == metodo].sort_values("escenario")["margen"].to_numpy(),
                                      previo[previo.metodo == metodo].sort_values("escenario")["margen"].to_numpy())
    assert (df[df.metodo == "DRL"]["ub_im"] == 1e6).all()


def test_solo_baselines_no_borra_ni_entrena(monkeypatch):
    monkeypatch.setenv("SOLO_BASELINES", "1")
    monkeypatch.setenv("NODOS", "20,100")                  # 100 sin el checkpoint de 50: no hace falta ningún modelo
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    monkeypatch.setattr(main, "_imprimir_entorno", lambda: None)
    for nombre in ("_limpiar_salidas_previas", "_limpiar_brazos", "_run_one_size", "_correr_brazos"):
        monkeypatch.setattr(main, nombre, _prohibido(nombre))
    pedidos = []
    monkeypatch.setattr(main, "_baselines_de_un_tamano", pedidos.append)
    main.main()
    assert pedidos == [20, 100]


def test_solo_baselines_sigue_con_los_demas_tamanos_si_uno_falla(monkeypatch):
    monkeypatch.setenv("SOLO_BASELINES", "1")
    monkeypatch.setenv("NODOS", "20,50")
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    monkeypatch.setattr(main, "_imprimir_entorno", lambda: None)
    pedidos = []

    def uno(n):
        pedidos.append(n)
        if n == 20:
            raise RuntimeError("falla a propósito")

    monkeypatch.setattr(main, "_baselines_de_un_tamano", uno)
    with pytest.raises(SystemExit):
        main.main()
    assert pedidos == [20, 50]


@pytest.mark.parametrize("entorno", [
    {"SOLO_BASELINES": "1", "SOLO_ENTRENAR": "1"},
    {"SOLO_BASELINES": "1", "EVAL_ONLY": "1"},
    {"SOLO_BASELINES": "1", "PRECIO": "mediana"},
    {"SOLO_ENTRENAR": "1", "EVAL_ONLY": "1"},
])
def test_combinaciones_sin_sentido_fallan_antes_de_borrar(monkeypatch, entorno):
    for k, v in entorno.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    monkeypatch.setattr(main, "_imprimir_entorno", lambda: None)
    for nombre in ("_limpiar_salidas_previas", "_limpiar_brazos", "_run_one_size", "_correr_brazos",
                   "_baselines_de_un_tamano"):
        monkeypatch.setattr(main, nombre, _prohibido(nombre))
    with pytest.raises(ValueError, match="SOLO_"):
        main.main()


# ── Entrenar en una máquina y evaluar en otra ────────────────────────────────

def test_la_evaluacion_posterior_recibe_las_curvas_para_el_grafico_de_entrenamiento(tmp_path, monkeypatch):
    """DRL_Training_Diagnostics_AM.png necesita las curvas del entrenamiento (máquina que entrena) y la evaluación (la
    otra): con SOLO_ENTRENAR=1 quedan guardadas y EVAL_ONLY=1 las entrega a la evaluación."""
    monkeypatch.setenv("SOLO_ENTRENAR", "1")
    monkeypatch.setattr(main, "build_agent_for_training", lambda *a, **kw: (None, None))
    monkeypatch.setattr(main, "_run_am",
                        lambda *a, **kw: (None, None, [1.5, 2.5, 3.5], [0.5, 0.25], 123.4, [{"update": 1}]))
    monkeypatch.setattr(main, "plot_ppo_diagnostics", lambda *a, **kw: None)
    salida = str(tmp_path)
    args = (salida, salida, None, None, None, None, 1.0, None, None, None, "mediana")
    main._entrenar_y_evaluar(20, salida, False, True, False, False, [], *args)
    monkeypatch.delenv("SOLO_ENTRENAR")
    recibido = []
    monkeypatch.setattr(main, "_load_agent", lambda *a, **kw: (None, None))
    monkeypatch.setattr(main, "_evaluate_and_report", lambda *a, **kw: recibido.append(a))
    main._entrenar_y_evaluar(20, salida, True, True, False, False, [], *args)
    ep_r, ep_l, t = recibido[0][5:8]
    assert (ep_r, ep_l, t) == ([1.5, 2.5, 3.5], [0.5, 0.25], 123.4)


# ── Tiempos por método ───────────────────────────────────────────────────────

def test_los_tiempos_de_los_baselines_sobreviven_al_cache(d10, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ub_im", lambda market, esc, *a, **kw: np.full(esc.B, 1e6))
    original, tabla_lista = ev.ejecutar_lote, []

    def espiar(politica, *a, **kw):
        if politica.nombre == "B2":
            tabla_lista.append(politica.p._V is not None)       # armada antes: no entra en los ms por decisión
        return original(politica, *a, **kw)

    monkeypatch.setattr(ev, "ejecutar_lote", espiar)
    ruta = str(tmp_path / "base.pkl")
    ev.calcular_baselines(d10.market, None, d10.tm, d10.dist, d10.diesel, N, M=7, verbose=False, cache_path=ruta)
    df = ev.evaluar_escenarios_simulados(agente_chico(N), d10.market, None, d10.tm, d10.dist, d10.diesel, N,
                                         d10.avail, d10.p95, M=7, verbose=False, cache_path=ruta)
    assert tabla_lista == [True]
    por = df.groupby("metodo")[["t_prep_s", "t_eval_s", "t_ub_im_s"]].first()
    assert (por.loc[["B1", "B2", "DRL"], "t_eval_s"] > 0).all()
    assert por.loc["B2", "t_prep_s"] > 0 and np.isnan(por.loc["B1", "t_prep_s"])
    assert por.loc["B1", "t_ub_im_s"] >= 0


def test_la_hoja_de_tiempos_pone_cada_tiempo_en_su_metodo(tmp_path):
    import openpyxl
    from excel_report import agregar_hoja_tiempos
    filas = []
    for metodo, prep, evalu, ms in (("DRL", np.nan, 2.0, 0.5), ("B1", np.nan, 1.0, 0.1), ("B2", 3.0, 1.5, 0.2),
                                    ("B3", 120.0, 1.9, 0.3)):
        for e in range(3):
            filas.append(dict(metodo=metodo, escenario=e, ms_decision=ms, t_prep_s=prep, t_eval_s=evalu,
                              t_ub_im_s=np.nan if metodo == "DRL" else 245.0))
    ruta = str(tmp_path / "r.xlsx")
    openpyxl.Workbook().save(ruta)
    agregar_hoja_tiempos(ruta, pd.DataFrame(filas), 3018.3)
    hoja = openpyxl.load_workbook(ruta)["Tiempos"]
    t = {f[0]: f for f in hoja.iter_rows(values_only=True) if f[0] in ("DRL", "B1", "B2", "B3", "UB-IM")}
    # columnas: método, preparación, preparación (s), (h), evaluación total (s), escenarios, ms por decisión
    assert t["DRL"][2] == 3018.3 and t["DRL"][4] == 2.0 and t["DRL"][6] == 0.5
    assert t["B1"][2] is None and t["B2"][2] == 3.0 and t["B3"][2] == 120.0
    assert t["B3"][3] == pytest.approx(120.0 / 3600.0) and t["B3"][5] == 3
    assert t["UB-IM"][4] == 245.0 and t["UB-IM"][6] is None


def test_un_error_de_un_intento_anterior_se_archiva_cuando_el_entrenamiento_reanudado_termina_bien(tmp_path):
    """Tras una reanudación exitosa, ERROR_ENTRENAMIENTO.txt ya no marca los resultados como de una corrida cortada,
    pero el traceback queda (renombrado) como evidencia; varios intentos no se pisan."""
    main._archivar_fallo_previo(str(tmp_path))                           # sin error previo: no hace nada
    assert os.listdir(tmp_path) == []
    for n, texto in enumerate(("primer fallo", "segundo fallo"), start=1):
        (tmp_path / main.ARCHIVO_FALLO).write_text(texto, encoding="utf-8")
        main._archivar_fallo_previo(str(tmp_path))
        assert not (tmp_path / main.ARCHIVO_FALLO).exists()
        assert (tmp_path / f"ERROR_ENTRENAMIENTO_reanudado_{n}.txt").read_text(encoding="utf-8") == texto
