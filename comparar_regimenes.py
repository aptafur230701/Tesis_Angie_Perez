"""
comparar_regimenes.py
=====================
El MISMO agente (entrenado con la fuente "generador", régimen "entrenamiento") y las MISMAS líneas base evaluados en tres mercados,
con las mismas semillas, para ver si el desempeño relativo del DRL frente a las líneas base se sostiene:

  entrenamiento  episodios de los bancos del régimen "entrenamiento" (el mercado en el que se entrenó)
  alterna        episodios de los bancos de la configuración alterna (tipo septiembre-octubre; solo se evalúa, nunca se entrena)
  datos          días reales: salidas en septiembre (validación) y octubre (prueba), con el sorteo de siempre (NegBin y cuantiles
                 remuestreados de ese día real)

Las tablas que el agente y las líneas base conocen del mercado (estadísticas por lane y día de la semana, disponibilidad esperada,
P95 del reward, desviación del índice, días de B2 y B3) son SIEMPRE las del generador (los días de referencia del banco de
entrenamiento): son lo que el agente vio al entrenar, también cuando se evalúa en "alterna" o en días reales. La tabla V de B3 se
calcula una vez y se reutiliza.

Por (condición, período) se reportan, para el DRL, B1, B2, B3 y la cota UB-IM, el margen medio (USD), su error estándar
(desviación muestral / √n sobre escenarios) y la diferencia pareada con el DRL en los mismos escenarios con su error estándar.
Además de "val" y "test" se evalúa el DRL en el período "train" del régimen de entrenamiento (escenarios del banco con el que se
entrenó): si rinde mucho menos en validación que ahí, y las líneas base no, el banco es pequeño y hay que ampliarlo (K, en
config.get_train_scenarios) o generar escenarios durante el entrenamiento.

Uso (después de entrenar con FUENTE_MERCADO=generador python main.py; los checkpoints están en checkpoints/):
  python comparar_regimenes.py --nodos 20,50
  python comparar_regimenes.py --nodos 194 --condiciones alterna,datos --periodos test

Deja results/<N>nodes/comparacion_regimenes.csv (el resumen) y comparacion_regimenes_escenarios.csv (una fila por escenario y método).
"""
import argparse
import os
import time

import torch  # noqa: F401  (antes que pandas)
import numpy as np
import pandas as pd

import config
from config import MARKET_SEED_EVAL, MARKET_SEED_TRAIN, MARKET_SEED_VAL
from stats_analysis import gap_pct

# Condición → (fuente, régimen) de los episodios. Las tablas son siempre las del generador.
CONDICIONES = {
    "entrenamiento": dict(fuente="generador", regimen="entrenamiento"),
    "alterna": dict(fuente="generador", regimen="alterna"),
    "datos": dict(fuente="datos", regimen="entrenamiento"),
}
PERIODOS = ("train", "val", "test")
# La misma semilla de evaluación en las tres condiciones (diseño de los episodios y clave de los competidores).
SEMILLAS = {"train": MARKET_SEED_TRAIN, "val": MARKET_SEED_VAL, "test": MARKET_SEED_EVAL}
ORDEN_METODOS = ("DRL", "B1", "B2", "B3")
CALCULAR = object()                         # `tabla=CALCULAR`: la tabla V de B3 se carga o se calcula con las tablas del generador
COLUMNAS_ESCENARIOS = ("condicion", "periodo", "escenario", "nodo_inicio", "dia_semana", "metodo", "margen", "ub_im")


def error_estandar(valores) -> float:
    """Desviación muestral / √n de `valores` (sin los NaN); NaN con menos de dos."""
    v = np.asarray(valores, dtype=float)
    v = v[~np.isnan(v)]
    return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    """Margen medio y su error estándar por método de la evaluación `df` (una fila por escenario y método), la diferencia pareada con el
    DRL (método − DRL en los mismos escenarios: negativa = por debajo del DRL) con su error estándar, y el gap contra UB-IM. La cota
    UB-IM va como una fila más (una vez por escenario)."""
    drl = df[df["metodo"] == "DRL"].set_index("escenario")["margen"]

    def fila(metodo, serie, ub=None):
        d = (serie - drl).dropna() if len(drl) else pd.Series(dtype=float)
        propio = metodo == "DRL"
        return {"metodo": metodo, "n": int(serie.notna().sum()), "margen_medio": float(serie.mean()),
                "error_estandar": error_estandar(serie),
                "dif_vs_drl": 0.0 if propio else (float(d.mean()) if len(d) else float("nan")),
                "dif_error_estandar": 0.0 if propio else error_estandar(d),
                "gap_ub_im_pct": float("nan") if ub is None else gap_pct(ub, serie)}

    presentes = set(df["metodo"])
    metodos = [m for m in ORDEN_METODOS if m in presentes] + sorted(presentes - set(ORDEN_METODOS))
    filas = []
    for metodo in metodos:
        g = df[df["metodo"] == metodo].set_index("escenario")
        filas.append(fila(metodo, g["margen"], g["ub_im"].to_numpy()))
    cota = df.groupby("escenario")["ub_im"].first()
    if cota.notna().any():
        filas.append(fila("UB-IM", cota))
    return pd.DataFrame(filas)


def avisos_generalizacion(resumen: pd.DataFrame, umbral: float = 0.10, extra: float = 0.05) -> list:
    """Avisos si el DRL rinde mucho menos en validación que en el período "train" del régimen de entrenamiento y las líneas base no.

    caída(método) = (margen en train − margen en val) / |margen en train|. Aviso si la caída del DRL pasa de `umbral` (10 %) y supera en
    más de `extra` (5 puntos) la caída media de las líneas base: si todos caen igual, es que los escenarios de validación son más
    difíciles, no que el DRL se sobreajuste al banco de entrenamiento. Es una regla práctica, no una prueba estadística."""
    r = resumen[resumen["condicion"] == "entrenamiento"]
    tr = r[r["periodo"] == "train"].set_index("metodo")["margen_medio"]
    va = r[r["periodo"] == "val"].set_index("metodo")["margen_medio"]
    comunes = [m for m in tr.index if m in va.index and tr[m] != 0]
    if "DRL" not in comunes:
        return []
    caida = {m: float((tr[m] - va[m]) / abs(tr[m])) for m in comunes}
    base = [caida[m] for m in comunes if m in ("B1", "B2", "B3")]
    caida_base = float(np.mean(base)) if base else 0.0
    if caida["DRL"] > umbral and caida["DRL"] - caida_base > extra:
        return [f"El DRL rinde {100 * caida['DRL']:.0f} % menos en validación que en los escenarios del banco de entrenamiento "
                f"({tr['DRL']:,.0f} → {va['DRL']:,.0f} USD) y las líneas base {100 * caida_base:.0f} %: se está sobreajustando al "
                f"banco. Amplía el banco de entrenamiento (config.get_train_scenarios) o genera escenarios nuevos durante el "
                f"entrenamiento."]
    return []


def comparar(agent, market, num_nodes, time_matrix, distance_arr, diesel_arr, avail_expected_arr, reward_global_p95, carpeta=None,
             condiciones=tuple(CONDICIONES), periodos=PERIODOS, M=None, tabla=CALCULAR, precio="aprendido", ruta_cache=None,
             verbose=True) -> tuple:
    """(resumen, escenarios): el DRL y las líneas base en cada condición y período pedidos.

    resumen    una fila por (condicion, periodo, metodo), con `resumir`.
    escenarios una fila por (condicion, periodo, escenario, metodo) con el margen y la cota.
    carpeta    de los bancos (por defecto config.BANCOS_DIR). M: escenarios por evaluación (por defecto los del banco, o
               MARKET_M_EVAL_WORLDS con días reales). tabla: la tabla V de B3 (CALCULAR la carga o la calcula; None = sin B3).
    ruta_cache: función (num_nodes, market, periodo) → ruta del caché de B1-B3 y UB-IM, o None para no usar caché.
    Deja `market` con la última condición adjunta."""
    import evaluation as ev
    from baselines.dp_relajada import cargar_o_calcular_tabla
    from mercado.fuente_generador import adjuntar_fuente
    for c in condiciones:
        if c not in CONDICIONES:
            raise ValueError(f"condición desconocida: {c!r} (usa {', '.join(CONDICIONES)})")
    ref, del_agente, resumenes, escenarios = None, None, [], []
    for cond in condiciones:
        pedidos = [p for p in periodos if not (p == "train" and cond != "entrenamiento")]       # train solo en el régimen de entrenamiento
        if not pedidos:
            continue
        adjuntar_fuente(market, CONDICIONES[cond]["fuente"], CONDICIONES[cond]["regimen"], carpeta=carpeta, tablas="generador")
        if ref is not None:
            market.fuente_tablas["ref"] = ref                    # los mismos días de referencia: se leen del banco una sola vez
        if del_agente is None:
            del_agente = market.tablas_del_agente(distance_arr, diesel_arr, avail_expected_arr, reward_global_p95)
            ref = market.fuente_tablas["ref"]
        if tabla is CALCULAR:
            tabla = cargar_o_calcular_tabla(market, time_matrix, distance_arr, diesel_arr)
        avail, p95 = del_agente
        for periodo in pedidos:
            if verbose:
                print(f"\n=== {cond} / {periodo} ({num_nodes} nodos) ===", flush=True)
            df = ev.evaluar_escenarios_simulados(
                agent, market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes, avail, p95, periodo=periodo, M=M,
                verbose=verbose, cache_path=None if ruta_cache is None else ruta_cache(num_nodes, market, periodo),
                semilla_eval=SEMILLAS[periodo], precio_drl=precio)
            r = resumir(df)
            r.insert(0, "condicion", cond)
            r.insert(1, "periodo", periodo)
            resumenes.append(r)
            escenarios.append(df.assign(condicion=cond, periodo=periodo)[list(COLUMNAS_ESCENARIOS)])
    if not resumenes:
        raise ValueError(f"nada que evaluar: condiciones={tuple(condiciones)} periodos={tuple(periodos)}")
    return pd.concat(resumenes, ignore_index=True), pd.concat(escenarios, ignore_index=True)


def imprimir(resumen: pd.DataFrame, num_nodes: int) -> None:
    """Una tabla por (condición, período): media ± error estándar del margen y diferencia pareada con el DRL."""
    for (cond, periodo), g in resumen.groupby(["condicion", "periodo"], sort=False):
        print(f"\n  {num_nodes} nodos · {cond} · {periodo}   (margen en USD: media ± error estándar)")
        print(f"    {'método':<7}{'n':>6}{'margen medio':>15}{'± e.e.':>9}{'Δ vs DRL':>11}{'± e.e.':>9}{'gap UB-IM %':>13}")
        for _, f in g.iterrows():
            print(f"    {f['metodo']:<7}{f['n']:>6}{f['margen_medio']:>15,.0f}{f['error_estandar']:>9,.0f}"
                  f"{f['dif_vs_drl']:>+11,.0f}{f['dif_error_estandar']:>9,.0f}{f['gap_ub_im_pct']:>13.1f}")


def ruta_cache_baselines(num_nodes: int, market, periodo: str) -> str:
    """Caché de B1-B3 y UB-IM de (tamaño, condición, período): el de `main.py` para la prueba (se reutiliza el que dejó la corrida) y
    uno propio con el sufijo del período para validación y entrenamiento."""
    from main import _cache_baselines
    base = _cache_baselines(num_nodes, market)
    return base if periodo == "test" else base[:-len(".pkl")] + f"_{periodo}.pkl"


def _lista(valor: str, validos, nombre: str) -> tuple:
    out = tuple(x.strip() for x in valor.split(",") if x.strip())
    malos = [x for x in out if x not in validos]
    if malos or not out:
        raise SystemExit(f"{nombre}: {malos or valor!r} no es válido (usa {', '.join(validos)})")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="comparar_regimenes.py", allow_abbrev=False, description=__doc__.split("\n\n")[0])
    ap.add_argument("--nodos", default=os.environ.get("NODOS", "20"), help="tamaños de red, separados por comas (por defecto NODOS o 20)")
    ap.add_argument("--condiciones", default=",".join(CONDICIONES), help=f"de {', '.join(CONDICIONES)}")
    ap.add_argument("--periodos", default=",".join(PERIODOS), help=f"de {', '.join(PERIODOS)}")
    ap.add_argument("--precio", default=os.environ.get("PRECIO") or "aprendido", help="regla de precio con la que se entrenó el DRL")
    ap.add_argument("--checkpoints", default="checkpoints", help="carpeta de los checkpoints (por defecto checkpoints/)")
    ap.add_argument("--ultimo", action="store_true", help="evalúa el último update en vez del mejor de validación")
    ap.add_argument("--m", type=int, default=None, help="escenarios por evaluación (por defecto los del banco; más chico = prueba rápida)")
    ap.add_argument("--carpeta-bancos", default=None, help="por defecto, config.BANCOS_DIR")
    ap.add_argument("--salida", default=None, help="carpeta de los CSV (por defecto results/<N>nodes/)")
    ap.add_argument("--sin-cache", action="store_true", help="no lee ni escribe el caché de B1-B3 y UB-IM (datos/cache_eval/)")
    args = ap.parse_args(argv)
    nodos = [int(n) for n in args.nodos.split(",") if n.strip()]
    condiciones = _lista(args.condiciones, tuple(CONDICIONES), "--condiciones")
    periodos = _lista(args.periodos, PERIODOS, "--periodos")

    from mercado.fuente_generador import verificar_bancos
    faltan = []
    for cond in condiciones:                                    # todos los bancos que faltan, antes de cargar nada
        c = CONDICIONES[cond]
        try:
            verificar_bancos(nodos, c["fuente"], c["regimen"], "generador", args.carpeta_bancos, entrenar=False,
                             periodos=[p for p in periodos if not (p == "train" and cond != "entrenamiento")])
        except FileNotFoundError as e:
            faltan.append(f"{cond}: {e}")
    if faltan:
        raise SystemExit("\n".join(faltan))

    from main import _checkpoint_path, _load_agent
    from mercado.market_process import MarketProcess, asegurar_parametros
    from problem_data import load_matrices
    raiz = os.path.dirname(os.path.abspath(__file__))
    for N in nodos:
        t0 = time.time()
        print(f"\n{'=' * 70}\n  Comparación de regímenes — {N} nodos (precio: {args.precio})\n{'=' * 70}", flush=True)
        config.configurar_hp(N)
        config.set_seeds(config.SEED)
        time_matrix, _, _, distance_arr, diesel_arr, _, avail, p95 = load_matrices(N)
        asegurar_parametros()
        market = MarketProcess(N)
        carpeta_ckpt = args.checkpoints if os.path.isabs(args.checkpoints) else os.path.join(raiz, args.checkpoints)
        mejor = not args.ultimo and os.path.exists(_checkpoint_path(carpeta_ckpt, N, True))
        print("  Se evalúa " + ("el mejor update de validación." if mejor else "el último update."))
        agent, _ = _load_agent(carpeta_ckpt, N, best=mejor, precio=args.precio)
        resumen, escenarios = comparar(agent, market, N, time_matrix, distance_arr, diesel_arr, avail, p95, carpeta=args.carpeta_bancos,
                                       condiciones=condiciones, periodos=periodos, M=args.m, precio=args.precio,
                                       ruta_cache=None if args.sin_cache else ruta_cache_baselines)
        imprimir(resumen, N)
        for aviso in avisos_generalizacion(resumen):
            print(f"\n  AVISO: {aviso}")
        salida = args.salida or os.path.join(raiz, "results", f"{N}nodes")
        os.makedirs(salida, exist_ok=True)
        resumen.to_csv(os.path.join(salida, "comparacion_regimenes.csv"), index=False, encoding="utf-8-sig")
        escenarios.to_csv(os.path.join(salida, "comparacion_regimenes_escenarios.csv"), index=False, encoding="utf-8-sig")
        print(f"\n  {N} nodos: {(time.time() - t0) / 60:.1f} min → {os.path.join(salida, 'comparacion_regimenes.csv')}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
