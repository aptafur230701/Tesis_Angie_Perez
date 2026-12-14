"""
validate_pricing.py
===================
Validación de la decisión de precio del DRL ya entrenado.
Corre en escenarios simulados con salida en el período de PRUEBA (octubre, como la evaluación) y su propia semilla
(PRICING_VAL_SEED, distinta de entrenamiento y de evaluación), con el mismo arnés de evaluation.py (`ejecutar_lote`,
en la GPU), así que el margen es el mismo de la evaluación.

  (a) Nivel cotizado por el DRL según el estado. En cada cotización se registra el nivel elegido, el LTR del
      nodo de origen (y la ubicación a de la aceptación), el momento del ciclo (fracción de tiempo restante) y el
      índice de mercado del origen y del destino. Se reporta el nivel medio y la tasa de
      aceptación por quintil de cada variable, con la correlación de Spearman. Lo esperado: un LTR más alto
      (a mayor: más fácil ganar) lleva a cotizar más alto (Spearman positivo con el LTR).

  (c) Margen de mejora del precio a ruta fija (`headroom_precio`): el DRL contra sus mismos destinos con (i) la regla
      miope y (ii) el precio óptimo del plan de B3 (diagnóstico "DRL-dest+dp"; solo con la fuente "generador", donde B3 corre). Si
      DRL-dest+dp supera al DRL, el precio del DRL tiene margen; si no, la brecha con B3 está en el ruteo.

  (d) El precio del plan de B3 en los mismos estados (`precio_drl_vs_dp`; solo donde corre B3). En cada cotización del DRL, sin
      cambiarla, se consulta al plan: el nivel que cotizaría (u_dp) y cuánto cree perder con el nivel del DRL (perdida_dp_usd:
      valor de su mejor opción − valor de la del DRL, con la aceptación creída). Resume el total, los quintiles de LTR y los rechazos
      previos. Cuesta una pasada más de B3 sobre las rutas del DRL.

  (e) El valor del resto del ciclo (`valor_critico_vs_dp`; solo donde corre B3 y con el crítico del checkpoint). En los estados en que el
      DRL cotiza se compara lo que vale el resto del ciclo según el crítico del DRL, según el plan de B3 y lo que el DRL ganó de verdad
      desde ahí. Dice si el DRL valora bien el futuro y en qué momentos del ciclo se aparta del plan.

  Barrido de sensibilidad de la aceptación (`barrido_aceptacion`, aparte: `--barrido`). Los parámetros a0, b y γ son
      supuestos, así que se evalúa la política YA ENTRENADA y los baselines en otros mundos de aceptación, sin reentrenar.
      Solo cambia el mundo (sorteo de ganar, precio del competidor, reward); la creencia queda fija en la de la corrida
      (config.CREENCIA), así que el DRL, B1, B2 y B3 deciden con lo que sabían al entrenar (B2 y B3 planifican con esa creencia).
      Rejilla: el caso base, una variable a la vez alrededor de él (VARIACIONES) y unas esquinas (ESQUINAS). Por celda
      y método: margen, fracción de millas cargadas, tasa de aceptación y fracción de cotizaciones en p90 (si a0 sube, el
      tope p90 puede limitar la política); y la brecha pareada del DRL frente a B3.

Cuánto aporta aprender el precio (DRL entrenado con cada regla) es la ablación: comparar_ablacion.py.

Salidas: <output_dir>/pricing_val/tables/*.csv y <output_dir>/pricing_val/figures/*.png
  (a)    : cotizaciones_drl, nivel_por_quintil, spearman_nivel
  (c)    : headroom_precio
  (d)    : precio_drl_vs_dp (y u_dp, dp_prefiere_vacio, perdida_dp_usd en cotizaciones_drl)
  (e)    : valor_critico_vs_dp (y v_critico_usd, v_dp_usd, retorno_real_usd en cotizaciones_drl)
  barrido: barrido_aceptacion, barrido_brecha_drl_b3
(output_dir por defecto results/<N>nodes). main.py corre (a) y (c) al final de cada tamaño
(`validar_pricing`); el barrido no lo corre main.py. No escribe en el Excel de resultados.

Uso aparte (sobre un checkpoint ya entrenado)
---------------------------------------------
    python validate_pricing.py --num-nodes 10 [--checkpoint RUTA] [--quick]
    python validate_pricing.py --num-nodes 10 --barrido [--checkpoint RUTA] [--quick]
"""

import argparse
import os

import torch  # noqa: F401  (antes que pandas: en algunos Windows importar pandas primero rompe c10.dll de torch)
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    MAX_DURATION, PRICING_VAL_SEED, MARKET_M_EVAL_WORLDS, ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA,
    AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF,
)
import evaluation as ev
from pricing import N_NIVELES, U_NIVELES_ARR
from mercado.market_process import MarketProcess, asegurar_parametros
from problem_data import load_matrices
from stats_analysis import ic_bootstrap_media
from transfer_learning import load_checkpoint_compatible

N_QUINTILES = 5

CASO_BASE = (ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA)
# Barrido de sensibilidad: valores alternativos de cada parámetro (los demás en el caso base) …
VARIACIONES = {"a0": (-1.5, -0.5, 0.0, 0.5), "b": (0.8, 2.0), "gamma": (0.0, 0.5, 1.5)}
# … y esquinas (a0, b, γ) donde se mueven varios a la vez.
ESQUINAS = ((-1.5, 2.0, 0.0),      # difícil ganar en la mediana, brokers homogéneos, el L/T no ayuda
            (0.5, 0.8, 1.5),       # fácil ganar, brokers dispersos, el L/T pesa mucho
            (0.5, 2.0, 0.0))       # fácil ganar en la mediana pero la P cae rápido con el precio, sin efecto del L/T


def celdas_barrido() -> list:
    """Celdas del barrido: dict(celda, a0, b, gamma) con el caso base primero, una variable a la vez y las esquinas."""
    claves = ("a0", "b", "gamma")
    celdas = [dict(celda="base", **dict(zip(claves, CASO_BASE)))]
    for n, clave in enumerate(claves):
        for v in VARIACIONES[clave]:
            if v != CASO_BASE[n]:
                terna = CASO_BASE[:n] + (v,) + CASO_BASE[n + 1:]
                celdas.append(dict(celda=f"{clave}={v:g}", **dict(zip(claves, terna))))
    celdas += [dict(celda=f"esquina {i}", **dict(zip(claves, e))) for i, e in enumerate(ESQUINAS, 1)]
    return celdas


def _cotizaciones(res: list, casos, modo: str, metodo: str) -> list:
    """Una fila por cotización (nivel elegido y estado del mercado en la decisión) de los resultados del lote `res`."""
    filas = []
    for m in range(casos.M):
        for p in res[m]["pasos"]:
            if not p["accion"].startswith("cotiza"):
                continue
            filas.append(dict(
                modo=modo, metodo=metodo, dia_abs=p["dia_abs"], escenario=m, nodo=p["desde"],
                destino=p["hacia"], nivel=p["nivel"], u=p["u"], ltr=p["ltr"], a=p["a_creida"],
                frac_tiempo_restante=max(0.0, 1.0 - p["horas_transcurridas"] / MAX_DURATION),
                indice_origen=p["indice_origen"], indice_destino=p["indice_destino"],
                rechazos_previos=p["rechazos_previos"], gano=p["accion"] == "cotiza y gana",
                **{k: p[k] for k in ("u_dp", "dp_prefiere_vacio", "perdida_dp_usd", "v_dp_usd", "v_critico_usd", "retorno_real_usd")
                   if k in p},    # solo con sombra_dp (los dos últimos, además, con el crítico)
            ))
    return filas


def _correr(ctx, casos, metodos, modo="simulado", registrar_metodos=(), sombra_dp=False) -> tuple:
    """Margen por (escenario, método) y las cotizaciones de `registrar_metodos`, con el arnés de la evaluación.
    sombra_dp: el método "DRL" registra además, en cada cotización, lo que el plan de B3 cotizaría en ese mismo estado."""
    filas, cot = [], []
    for nombre in metodos:
        politica = ev.PoliticaDRL(ctx, "drl", sombra_dp=True) if (sombra_dp and nombre == "DRL") else ctx.politica(nombre)
        res = ev.ejecutar_lote(politica, ctx.env, casos.escenarios, casos.nodos, ctx.dist, progreso=nombre)
        for m, r in enumerate(res):
            filas.append(dict(modo=modo, escenario=m, dia_abs=int(casos.dia0[m]), metodo=nombre,
                              margen=r["margen"], violacion=r["violacion"], n_cotizaciones=r["n_cotizaciones"],
                              n_ganadas=r["n_ganadas"], nivel_medio=np.mean(r["niveles"]) if r["niveles"]
                              else np.nan, n_p90=sum(o == N_NIVELES - 1 for o in r["niveles"]),
                              frac_millas_cargadas=r["frac_millas_cargadas"], horas_rechazo=r["horas_rechazo"]))
        if nombre in registrar_metodos:
            cot.extend(_cotizaciones(res, casos, modo, nombre))
    return pd.DataFrame(filas), pd.DataFrame(cot)


_COMPARACIONES_PRECIO = (("DRL", "DRL-dest+miope"), ("DRL-dest+dp", "DRL"), ("DRL-dest+dp", "DRL-dest+miope"))


def headroom_precio(marg: pd.DataFrame, B: int = 2000, semilla: int = 20261127) -> pd.DataFrame:
    """Diferencia pareada de margen (USD por ciclo) entre variantes de precio sobre las MISMAS rutas del DRL.

    marg : columnas modo, escenario, metodo y margen. IC 95 % bootstrap sobre escenarios.
    Filas: A − B para (DRL, miope), (dp, DRL) y (dp, miope); las de "dp" solo existen si B3 corre."""
    rng = np.random.default_rng(semilla)
    filas = []
    for modo, g in marg.groupby("modo", sort=False):
        p = g.pivot_table(index="escenario", columns="metodo", values="margen")
        cluster = pd.Series(p.index.to_numpy(), index=p.index)
        for a, b in _COMPARACIONES_PRECIO:
            if a not in p or b not in p:
                continue
            dif = (p[a] - p[b]).dropna()
            s = dif.groupby(cluster.loc[dif.index].to_numpy()).agg(["sum", "count"])
            idx = rng.integers(0, len(s), size=(B, len(s)))
            est = s["sum"].to_numpy()[idx].sum(1) / s["count"].to_numpy()[idx].sum(1)
            filas.append(dict(modo=modo, comparacion=f"{a} − {b}", n=len(dif), n_clusters=len(s),
                              margen_a=float(p.loc[dif.index, a].mean()), margen_b=float(p.loc[dif.index, b].mean()),
                              dif_media_usd=float(dif.mean()), ic95_inf=float(np.percentile(est, 2.5)),
                              ic95_sup=float(np.percentile(est, 97.5)), frac_a_mejor=float((dif > 0).mean())))
    return pd.DataFrame(filas)


def valor_critico_vs_dp(cot: pd.DataFrame) -> pd.DataFrame:
    """Lo que vale el resto del ciclo en los estados en que el DRL cotiza, según tres fuentes: el crítico del DRL (`v_critico_usd`), el plan
    de B3 (`v_dp_usd`, con la aceptación creída) y lo que el DRL ganó de verdad desde ahí hasta el final del ciclo (`retorno_real_usd`).
    Todo en USD de margen restante, medido ANTES de decidir (incluye la cotización de ese momento).

    Cómo se lee:
      · sesgo_critico = V_crítico − real: el crítico estima el valor del DRL sobre su propia política, así que debería ser ≈ 0; si no, el
        DRL valora mal el futuro (y su política se apoya en eso). corr_critico_real y rmse_critico dicen cuánto acierta estado por estado.
      · dp_menos_critico = V_DP − V_crítico: cuánto más cree el plan que se puede ganar desde ese mismo estado que lo que el DRL espera
        ganar. Es la brecha de valor entre B3 y el DRL, sobre los estados que visita el DRL; mezcla política y error de modelo del plan.
      · sesgo_dp = V_DP − real: el plan valora con su creencia, y desde estados del DRL (no suyos), así que es optimista si el DRL deja valor.
    Filas: el total, los quintiles de tiempo restante del ciclo (1 = al inicio, 5 = al final) y los rechazos previos en la visita
    (0, 1, 2, 3 o más). Se necesita el crítico del DRL en el contexto (columna v_critico_usd)."""
    d = cot.dropna(subset=["v_critico_usd", "v_dp_usd", "retorno_real_usd"])

    def fila(g, grupo, valor):
        e_c, e_d = g["v_critico_usd"] - g["retorno_real_usd"], g["v_dp_usd"] - g["retorno_real_usd"]
        corr = lambda x: float(np.corrcoef(g[x], g["retorno_real_usd"])[0, 1]) if len(g) > 2 and g[x].nunique() > 1 else np.nan
        return dict(grupo=grupo, valor=valor, n=len(g), v_critico=g["v_critico_usd"].mean(), v_dp=g["v_dp_usd"].mean(),
                    real=g["retorno_real_usd"].mean(), sesgo_critico=e_c.mean(), rmse_critico=float(np.sqrt((e_c ** 2).mean())),
                    sesgo_dp=e_d.mean(), rmse_dp=float(np.sqrt((e_d ** 2).mean())), dp_menos_critico=(g["v_dp_usd"] - g["v_critico_usd"]).mean(),
                    corr_critico_real=corr("v_critico_usd"), corr_dp_real=corr("v_dp_usd"))
    if d.empty:
        return pd.DataFrame()
    filas = [fila(d, "total", "")]
    if d["frac_tiempo_restante"].nunique() >= 2:
        q = pd.qcut(d["frac_tiempo_restante"].rank(method="first", ascending=False), min(N_QUINTILES, d["frac_tiempo_restante"].nunique()), labels=False)
        filas += [fila(g, "quintil_tiempo", int(b) + 1) for b, g in d.groupby(q)]
    filas += [fila(g, "rechazos_previos", int(r)) for r, g in d.groupby(d["rechazos_previos"].clip(upper=3))]
    return pd.DataFrame(filas)


def niveles_por_estado(cot: pd.DataFrame) -> tuple:
    """(tabla por quintil, tabla de Spearman) del nivel cotizado según cada variable de estado."""
    variables = ("ltr", "a", "frac_tiempo_restante", "indice_origen", "indice_destino")
    por_q, rho = [], []
    for v in variables:
        d = cot.dropna(subset=[v])
        if d[v].nunique() < 2:
            continue
        q = pd.qcut(d[v].rank(method="first"), min(N_QUINTILES, d[v].nunique()), labels=False)
        for b, g in d.groupby(q):
            por_q.append(dict(variable=v, quintil=int(b) + 1, desde=g[v].min(), hasta=g[v].max(), n=len(g),
                              nivel_medio=g["nivel"].mean(), tasa_aceptacion=g["gano"].mean()))
        r, p = spearmanr(d[v], d["nivel"])
        rho.append(dict(variable=v, n=len(d), spearman_nivel=float(r), p=float(p)))
    return pd.DataFrame(por_q), pd.DataFrame(rho)


def precio_drl_vs_dp(cot: pd.DataFrame, n_escenarios: int) -> pd.DataFrame:
    """El precio del DRL frente al del plan de B3 en los MISMOS estados: cada cotización del DRL trae `u_dp` (el nivel que cotizaría el
    plan en ese estado y destino; NaN si prefiere ir vacío) y `perdida_dp_usd` (cuánto cree el plan que se pierde con el nivel del DRL:
    valor de su mejor opción − valor de la del DRL, con la aceptación creída y lo que vale el resto del ciclo).

    cot: cotizaciones del DRL con sombra_dp (columnas u, u_dp, dp_prefiere_vacio, perdida_dp_usd, ltr, rechazos_previos).
    Filas: el total, los quintiles de LTR y los rechazos previos en la visita (0, 1, 2, 3 o más). u_drl y u_dp son medias sobre las
    cotizaciones en que el plan sí cotiza; perdida_usd_por_ciclo = suma de pérdidas / escenarios (es el tamaño del margen que el plan ve
    en el precio, no un margen medido: el medido es DRL-dest+dp − DRL, en headroom_precio)."""
    cot = cot.assign(dp_prefiere_vacio=cot["dp_prefiere_vacio"].astype(float))     # bool/NaN mezclados al unir los métodos

    def fila(g, grupo, valor):
        v = g[g["u_dp"].notna()]
        return dict(grupo=grupo, valor=valor, n=len(g), u_drl=v["u"].mean(), u_dp=v["u_dp"].mean(),
                    dp_menos_drl=(v["u_dp"] - v["u"]).mean(), frac_igual=(v["u_dp"] == v["u"]).mean(),
                    frac_dp_mas_alto=(v["u_dp"] > v["u"]).mean(), frac_dp_mas_bajo=(v["u_dp"] < v["u"]).mean(),
                    frac_dp_vacio=g["dp_prefiere_vacio"].mean(), perdida_media_usd=g["perdida_dp_usd"].mean(),
                    perdida_p90_usd=g["perdida_dp_usd"].quantile(0.9), perdida_usd_por_ciclo=g["perdida_dp_usd"].sum() / max(n_escenarios, 1))
    filas = [fila(cot, "total", "")]
    v = cot[cot["u_dp"].notna()]
    if v["ltr"].nunique() > 1 and v["u_dp"].nunique() > 1:
        filas[0].update(spearman_ltr_drl=float(spearmanr(v["ltr"], v["u"])[0]), spearman_ltr_dp=float(spearmanr(v["ltr"], v["u_dp"])[0]))
    if cot["ltr"].nunique() >= 2:
        q = pd.qcut(cot["ltr"].rank(method="first"), min(N_QUINTILES, cot["ltr"].nunique()), labels=False)
        filas += [fila(g, "quintil_ltr", int(b) + 1) for b, g in cot.groupby(q)]
    filas += [fila(g, "rechazos_previos", int(r)) for r, g in cot.groupby(cot["rechazos_previos"].clip(upper=3))]
    return pd.DataFrame(filas)


def resumen_por_metodo(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("metodo", sort=False)
    out = g.agg(n_escenarios=("margen", "size"), margen_medio=("margen", "mean"),
                violaciones=("violacion", "mean"), nivel_medio=("nivel_medio", "mean"),
                frac_millas_cargadas=("frac_millas_cargadas", "mean"), horas_rechazo=("horas_rechazo", "mean"),
                cot=("n_cotizaciones", "sum"), gan=("n_ganadas", "sum"), p90=("n_p90", "sum")).reset_index()
    out["tasa_aceptacion"] = out["gan"] / out["cot"].where(out["cot"] > 0)
    out["frac_cot_p90"] = out["p90"] / out["cot"].where(out["cot"] > 0)
    return out.drop(columns=["cot", "gan", "p90"])


def brecha_vs_b3(marg: pd.DataFrame) -> dict:
    """Diferencia pareada por escenario DRL − B3 (USD por ciclo) con su IC 95 % bootstrap, y como % del margen de B3.
    marg: columnas escenario, metodo, margen. Sin B3 (o sin DRL) todo es NaN."""
    p = marg.pivot_table(index="escenario", columns="metodo", values="margen")
    if "DRL" not in p or "B3" not in p:
        return dict(dif_media_usd=np.nan, ic95_inf=np.nan, ic95_sup=np.nan, brecha_pct=np.nan)
    dif = (p["DRL"] - p["B3"]).dropna()
    bajo, alto = ic_bootstrap_media(dif.to_numpy())
    b3 = abs(p.loc[dif.index, "B3"].mean())
    return dict(dif_media_usd=float(dif.mean()), ic95_inf=bajo, ic95_sup=alto,
                brecha_pct=float(100.0 * dif.mean() / b3) if b3 > 0 else np.nan)


def _figuras(cot, por_q, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(cot["nivel"], bins=np.arange(N_NIVELES + 1) - 0.5, rwidth=0.85)
    ax.set_xticks(range(N_NIVELES), [f"{u:.1f}" for u in U_NIVELES_ARR])
    ax.set_xlabel("nivel cotizado (percentil u)")
    ax.set_ylabel("cotizaciones")
    ax.set_title("Niveles cotizados por el DRL")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "histograma_niveles.png"), dpi=150)
    plt.close(fig)

    vs = [v for v in ("ltr", "frac_tiempo_restante", "indice_destino") if v in set(por_q["variable"])]
    if not vs:
        return
    fig, axes = plt.subplots(1, len(vs), figsize=(3.2 * len(vs), 3), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), vs):
        g = por_q[por_q["variable"] == v]
        ax.plot(g["quintil"], g["nivel_medio"], marker="o")
        ax.set_xlabel(f"quintil de {v}")
        ax.set_xticks(g["quintil"])
    np.atleast_1d(axes)[0].set_ylabel("nivel medio")
    fig.suptitle("Nivel cotizado por el DRL según el estado")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "nivel_por_estado.png"), dpi=150)
    plt.close(fig)


def validar_pricing(agent, n, tm, dist, diesel, avail, p95, market, out,
                    M=MARKET_M_EVAL_WORLDS, critic=None) -> dict:
    """Corre (a), (c) y (d) con `agent` y escribe <out>/pricing_val/{tables,figures}. Devuelve las tablas. Con `critic` (el del checkpoint)
    y B3, agrega (e): el valor del resto del ciclo según el crítico, el plan de B3 y lo ganado de verdad (`valor_critico_vs_dp`)."""
    tab_dir, fig_dir = (os.path.join(out, "pricing_val", d) for d in ("tables", "figures"))
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    casos = _casos_de_prueba(n, M, market)
    print(f"\n--- Validación del precio ({n} nodos, {M} escenarios de prueba, semilla PRICING_VAL_SEED) ---")

    ctx = ev.ContextoEval(agent, market, tm, dist, diesel, n, avail, p95, critic=critic)
    metodos = ("DRL", "DRL-dest+miope") + (("DRL-dest+dp",) if "B3" in ctx.politicas else ())   # dp: solo donde corre B3
    if "B3" not in ctx.politicas:
        print("  (sin B3 con la fuente \"datos\": no se calcula DRL-dest+dp)")
    con_b3 = "B3" in ctx.politicas
    marg_sim, cot = _correr(ctx, casos, metodos, registrar_metodos=metodos, sombra_dp=con_b3)

    # (a) nivel cotizado por el DRL según el estado
    cot_sim = cot[cot["metodo"] == "DRL"]
    por_q, rho = niveles_por_estado(cot_sim)

    # (c) margen de mejora del precio a ruta fija: DRL vs miope vs precio del plan de B3, sobre las rutas del DRL
    head = headroom_precio(marg_sim)

    tablas = {"cotizaciones_drl": cot_sim.drop(columns=["modo", "metodo", "dia_abs"]),
              "nivel_por_quintil": por_q, "spearman_nivel": rho, "headroom_precio": head}
    # (d) el precio del plan de B3 en los mismos estados que cotiza el DRL
    if con_b3 and "u_dp" in cot_sim:
        tablas["precio_drl_vs_dp"] = precio_drl_vs_dp(cot_sim, casos.M)
    # (e) el valor del resto del ciclo: crítico del DRL vs plan de B3 vs lo ganado de verdad
    if con_b3 and "v_critico_usd" in cot_sim:
        vcv = valor_critico_vs_dp(cot_sim)
        if len(vcv):
            tablas["valor_critico_vs_dp"] = vcv
    for nombre, t in tablas.items():
        t.to_csv(os.path.join(tab_dir, f"{nombre}.csv"), index=False)
    if len(cot_sim):
        _figuras(cot_sim, por_q, fig_dir)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print("\nNivel cotizado por el DRL vs estado (Spearman):\n", rho.to_string(index=False))
        print("\nMargen de mejora del precio a ruta fija (USD/ciclo; A − B):\n", head.to_string(index=False))
        if "precio_drl_vs_dp" in tablas:
            print("\nPrecio del DRL vs el del plan de B3 en los mismos estados (u = percentil cotizado; pérdida = lo que el plan cree "
                  "perder con el nivel del DRL):\n", tablas["precio_drl_vs_dp"].round(3).to_string(index=False))
        if "valor_critico_vs_dp" in tablas:
            print("\nValor del resto del ciclo (USD) en los estados en que el DRL cotiza: crítico del DRL, plan de B3 y lo ganado de verdad:\n",
                  tablas["valor_critico_vs_dp"].round(2).to_string(index=False))
    print(f"\nTablas → {tab_dir}\nFiguras → {fig_dir}")
    return tablas


def _casos_de_prueba(n: int, M: int, market):
    """Los M escenarios de prueba (semilla PRICING_VAL_SEED). Se sortean una vez: cargas y uniformes de los competidores
    no dependen de la aceptación, así que todas las celdas del barrido enfrentan los mismos."""
    dis = ev.disenar_escenarios(n, M, market, periodo="test", semilla=PRICING_VAL_SEED)
    escenarios = ev.escenarios_eval(market, dis["start_day"], dis["dia_max"], PRICING_VAL_SEED)
    return ev._Casos.desde_diseno(dis, escenarios)


def barrido_aceptacion(agent, n, tm, dist, diesel, avail, p95, market, out,
                       M=MARKET_M_EVAL_WORLDS, celdas: list = None) -> dict:
    """Sensibilidad a la aceptación: la política entrenada y los baselines, sin reentrenar, en cada mundo de `celdas`
    (por defecto `celdas_barrido()`). La creencia queda fija en la que tiene `market` al entrar (la de la corrida) y solo cambia el
    mundo, así que los planes de B2 y B3 son los de siempre. Escribe <out>/pricing_val/tables/{barrido_aceptacion,
    barrido_brecha_drl_b3}.csv y los devuelve. Al terminar el mercado queda con el mundo y la creencia que tenía."""
    celdas = celdas_barrido() if celdas is None else celdas
    tab_dir = os.path.join(out, "pricing_val", "tables")
    os.makedirs(tab_dir, exist_ok=True)
    mundo = (market.a0, market.b, market.gamma)
    creencia = market.creencia              # la de la corrida; se fija (con creencia = mundo, el mundo cambia y ella no)
    filas, brechas = [], []
    try:
        market.fijar_creencia(*creencia)
        ctx = ev.ContextoEval(agent, market, tm, dist, diesel, n, avail, p95)   # el pronóstico de B2 y B3: una vez
        casos = _casos_de_prueba(n, M, market)
        metodos = ("DRL",) + ctx.baselines
        print(f"\n--- Barrido de sensibilidad de la aceptación ({n} nodos, {M} escenarios, {len(celdas)} celdas; "
              f"creencia fija en la de la corrida) ---")
        for c in celdas:
            market.a0, market.b, market.gamma = c["a0"], c["b"], c["gamma"]
            marg, _ = _correr(ctx, casos, metodos)
            r = resumen_por_metodo(marg)
            for col, v in reversed(list(c.items())):
                r.insert(0, col, v)
            filas.append(r)
            de = r.set_index("metodo")
            brechas.append(dict(c, **brecha_vs_b3(marg),
                                **{f"{col}_drl": de.loc["DRL", col] for col in ("frac_millas_cargadas", "frac_cot_p90")},
                                frac_millas_cargadas_b3=de.loc["B3", "frac_millas_cargadas"] if "B3" in de.index
                                else np.nan))
            print(f"  {c['celda']:<12} a0={c['a0']:g} b={c['b']:g} γ={c['gamma']:g}: DRL "
                  f"{de.loc['DRL', 'margen_medio']:,.0f} USD, DRL − B3 {brechas[-1]['dif_media_usd']:,.0f} USD, "
                  f"cotizaciones en p90 {de.loc['DRL', 'frac_cot_p90']:.0%}", flush=True)
    finally:
        market.fijar_creencia(*creencia)
        market.a0, market.b, market.gamma = mundo
    tablas = {"barrido_aceptacion": pd.concat(filas, ignore_index=True),
              "barrido_brecha_drl_b3": pd.DataFrame(brechas)}
    for nombre, t in tablas.items():
        t.to_csv(os.path.join(tab_dir, f"{nombre}.csv"), index=False)
    print(f"\nTablas → {tab_dir}")
    return tablas


def main():
    ap = argparse.ArgumentParser(description="Validación de la decisión de precio del DRL.")
    ap.add_argument("--num-nodes", type=int, default=10)
    ap.add_argument("--checkpoint", help="default: checkpoints/am_checkpoint_<N>nodes.pt")
    ap.add_argument("--output-dir", help="default: results/<N>nodes")
    ap.add_argument("--quick", action="store_true", help="pocos escenarios (prueba rápida)")
    ap.add_argument("--barrido", action="store_true",
                    help="barrido de sensibilidad de la aceptación (cambia solo el mundo; creencia fija en la de la corrida)")
    args = ap.parse_args()
    n = args.num_nodes
    cwd = os.path.dirname(os.path.abspath(__file__))
    ckpt = args.checkpoint or os.path.join(cwd, "checkpoints", f"am_checkpoint_{n}nodes.pt")
    out = args.output_dir or os.path.join(cwd, "results", f"{n}nodes")

    asegurar_parametros()
    tm, _, _, dist, diesel, _, avail, p95 = load_matrices(n)
    market = MarketProcess(n)
    from mercado.fuente_generador import adjuntar_fuente
    adjuntar_fuente(market)                          # config.FUENTE_MERCADO / TABLAS_MERCADO, como main.py
    from mercado.creencia import aplicar_creencia
    print(aplicar_creencia(market))                  # la misma creencia (config.CREENCIA) con la que se entrenó el checkpoint
    avail, p95 = market.tablas_del_agente(dist, diesel, avail, p95)
    agent, critic = load_checkpoint_compatible(ckpt, n, AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, verbose=False)
    agent.eval()
    critic.eval()
    print(f"Checkpoint: {ckpt}")
    M = 28 if args.quick else MARKET_M_EVAL_WORLDS
    if args.barrido:
        barrido_aceptacion(agent, n, tm, dist, diesel, avail, p95, market, out, M=M)
        return
    validar_pricing(agent, n, tm, dist, diesel, avail, p95, market, out, M=M, critic=critic)


if __name__ == "__main__":
    main()
