"""
stats_analysis.py
=================
Comparación estadística pareada del DRL, escenario a escenario, contra B1, B2 y B3 (familia "ruteo": el baseline elige
destino y cotiza con su regla). El aporte del precio se mide aparte, con la ablación (comparar_ablacion.py).

Unidad de análisis: la diferencia de margen (USD) DRL − método en un mismo escenario.
  · Diferencia media pareada con intervalo del 95 % por bootstrap sobre escenarios
    (BOOTSTRAP_B remuestreos, semilla fija; Agarwal et al., 2021).
  · Wilcoxon de rangos con signo, pareado y de una cola (H1: DRL > método), con
    corrección de Holm por las comparaciones de cada (modo, familia) (Accorsi, Lodi y Vigo).
  · Si la DP es "no tratable" a ese tamaño, B3 no está en los datos y simplemente no se compara.
  · gap_pct: (UB-IM − método) / |UB-IM| · 100 sobre los promedios de los mismos escenarios (lo usa el Resumen).

Los escenarios comparados son los de prueba (salidas en octubre, evaluation.evaluar_escenarios_simulados).
"""

import numpy as np
import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import pandas as pd
from scipy.stats import wilcoxon

from config import BOOTSTRAP_B, BOOTSTRAP_SEED

REFERENCIA = "DRL"
BASELINES = ("B1", "B2", "B3")
DIAGNOSTICOS_B3 = ("B3-1cot", "B3-tablero-medio", "B3-mundo")   # = nombres de baselines.b2_b3_memoria.VARIANTES_B3
FAMILIAS = {"ruteo": BASELINES, "diagnostico_b3": DIAGNOSTICOS_B3}   # una familia sin métodos presentes no produce filas


def gap_pct(ub, x) -> float:
    """(media UB − media método) / |media UB| · 100 sobre los escenarios con cota disponible."""
    ub, x = np.asarray(ub, dtype=float), np.asarray(x, dtype=float)
    ok = ~np.isnan(ub)
    if not ok.any() or ub[ok].mean() == 0:
        return float("nan")
    return float((ub[ok].mean() - x[ok].mean()) / abs(ub[ok].mean()) * 100.0)


def _indices_bootstrap(n: int, B: int, rng) -> np.ndarray:
    return rng.integers(0, n, size=(B, n))


def ic_bootstrap_media(valores, B: int = BOOTSTRAP_B, rng=None, semilla: int = BOOTSTRAP_SEED) -> tuple:
    """IC del 95 % (percentiles 2,5 y 97,5) de la media por bootstrap sobre escenarios.

    Remuestrea con reemplazo B veces; con `rng` None usa un Generator nuevo de semilla fija.
    Devuelve (bajo, alto); (nan, nan) si no hay valores.
    """
    v = np.asarray(valores, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = rng if rng is not None else np.random.Generator(np.random.PCG64(semilla))
    medias = v[_indices_bootstrap(len(v), B, rng)].mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def holm(p: np.ndarray) -> np.ndarray:
    """p-valores ajustados por Holm-Bonferroni (mismo orden que la entrada)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    orden = np.argsort(p)
    ajustado = np.empty(m)
    maximo = 0.0
    for rango, i in enumerate(orden):
        maximo = max(maximo, min(1.0, (m - rango) * p[i]))
        ajustado[i] = maximo
    return ajustado


def _wilcoxon_mayor(dif: np.ndarray) -> tuple:
    """Wilcoxon pareado de una cola (H1: la diferencia es positiva). (estadístico, p)."""
    if len(dif) < 1 or np.allclose(dif, 0):
        return float("nan"), 1.0 if len(dif) else float("nan")
    try:
        r = wilcoxon(dif, alternative="greater")
        return float(r.statistic), float(r.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def comparar_con_baselines(df: pd.DataFrame, referencia: str = REFERENCIA, familias=FAMILIAS,
                           B: int = BOOTSTRAP_B, semilla: int = BOOTSTRAP_SEED,
                           alpha: float = 0.05) -> pd.DataFrame:
    """Diferencia media pareada (referencia − método) con IC bootstrap y Wilcoxon + Holm por familia.

    df       : DataFrame largo de evaluation (columnas modo, escenario, metodo, margen).
    familias : {nombre: métodos}; Holm se aplica dentro de cada (modo, familia).
    """
    rng = np.random.Generator(np.random.PCG64(semilla))
    filas = []
    for modo, g in df.groupby("modo", sort=False):
        ancho = g.pivot(index="escenario", columns="metodo", values="margen")
        if referencia not in ancho:
            continue
        for familia, metodos in familias.items():
            filas.extend(_bloque_pareado(ancho, modo, familia, metodos, referencia, B, rng, alpha))
    return pd.DataFrame(filas)


def _bloque_pareado(ancho, modo, familia, metodos, referencia, B, rng, alpha) -> list:
    bloque = []
    for b in metodos:
        if b not in ancho:
            continue
        par = ancho[[referencia, b]].dropna()
        dif = (par[referencia] - par[b]).to_numpy()
        n = len(dif)
        if n == 0:
            continue
        medias = dif[_indices_bootstrap(n, B, rng)].mean(axis=1)
        stat, p = _wilcoxon_mayor(dif)
        bloque.append({
            "modo": modo, "familia": familia,
            "comparacion": f"{referencia} − {b}", "n_escenarios": n,
            "dif_media_usd": float(dif.mean()),
            "ic95_inf": float(np.percentile(medias, 2.5)),
            "ic95_sup": float(np.percentile(medias, 97.5)),
            "wilcoxon_stat": stat, "p_una_cola": p,
        })
    if bloque:
        p_holm = holm(np.array([f["p_una_cola"] for f in bloque]))
        for f, ph in zip(bloque, p_holm):
            f["p_holm"] = float(ph)
            f[f"significativo (Holm, α={alpha})"] = bool(ph < alpha)
    return bloque


def append_comparacion_to_excel(excel_path: str, sim_df: pd.DataFrame) -> None:
    """Agrega al Excel la hoja 'Comparación': DRL − cada método, una fila por (modo, comparación).
    familia "ruteo" = B1, B2, B3."""
    pareada = comparar_con_baselines(sim_df).drop(columns=["wilcoxon_stat", "p_una_cola"], errors="ignore")
    from excel_report import escribir_comparacion
    escribir_comparacion(excel_path, pareada)
    print(f"Hoja 'Comparación' agregada → {excel_path}")
