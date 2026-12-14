"""
b3_sin_memoria.py  —  SCRIPT TEMPORAL (no es parte del repositorio definitivo; borrar tras leer el resultado)
==============================================================================================================
¿Cuánto vale la persistencia del mercado para B3?  Corre, sobre los MISMOS escenarios de prueba:

  · B3 con el pronóstico de siempre (condicionado en el tablero de hoy, con memoria), y
  · B3 SIN memoria: el tablero de HOY se ve igual (el plan de hoy y la replanificación diaria no cambian), pero los días
    futuros se sortean de los días de referencia del banco de entrenamiento con el mismo día de la semana, sin condicionar
    en hoy (la distribución no condicional del día de la semana). Es lo que hacía un B3 sin pronóstico.

No entrena nada ni usa el DRL. Imprime el margen medio de cada uno y la diferencia pareada (B3 sin memoria − B3) con su
intervalo del 95 % (normal sobre la media pareada) y guarda los márgenes por escenario en un CSV.

Uso (en el servidor, desde la raíz del proyecto; mismas variables de entorno que main.py):
    NODOS=20 python b3_sin_memoria.py
    NODOS=20 CREENCIA=estimada:500 python b3_sin_memoria.py      # con la creencia con la que se corrió el experimento
Opcional: M_EVAL=50 para una prueba rápida con 50 escenarios (por defecto, los mismos 1000 de la evaluación).
Máquina nueva: el script genera lo que falte, igual que main.py (`verificar_bancos`): el banco único de 194 nodos de entrenamiento
y el de prueba (el de validación no se usa), y ajusta el pronóstico de B3 al banco de entrenamiento (se guarda en baselines/datos/,
que está versionado: tras correr, `git status` lo mostrará modificado). GENERAR_BANCOS=0 desactiva la generación (falla si falta alguno).
La referencia: el "B3" de aquí debe parecerse al de la evaluación (resultados_20nodos: 2518). Si el generador no es bit a bit
reproducible entre máquinas, el banco nuevo puede dar un B3 algo distinto de 2518; la diferencia pareada "sin memoria − B3" sigue
siendo válida porque ambos corren sobre los mismos escenarios.
"""

import os
import time

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np
import pandas as pd

from config import MARKET_SEED_EVAL
from problem_data import load_matrices
from mercado.market_process import MarketProcess, asegurar_parametros
from mercado.fuente_generador import adjuntar_fuente, verificar_bancos
from baselines.b2_b3_memoria import PoliticaB3
from baselines.pronostico_mercado import TablerosPronostico
from evaluation import ContextoEval, PoliticaBaseline, _calentar, _casos_simulados, ejecutar_lote, mundos_de_evaluacion


class ModeloSinMemoria:
    """Misma interfaz que `ModeloPronostico` (`tableros`, `firma`), sin persistencia: el día de hoy (rezago 0) es el del
    modelo con memoria (lo observado); cada día futuro es un día de referencia del banco de entrenamiento, sorteado entre
    los que tienen el mismo día de la semana, con sus cargas, cuantiles y LTR."""

    def __init__(self, base, tablas):
        self.base, self.tablas = base, tablas
        self._tt = {}

    def firma(self) -> str:
        return "sin-memoria|" + self.base.firma()

    def _tensores(self, dev):
        k = str(dev)
        if k not in self._tt:
            T = self.tablas
            self._tt[k] = dict(
                loads=torch.as_tensor(np.asarray(T.loads), dtype=torch.int32, device=dev),
                cuant=torch.as_tensor(np.asarray(T.cuant), dtype=torch.float32, device=dev),
                ltr=torch.as_tensor(np.asarray(T.ltr), dtype=torch.float64, device=dev),
                dias=[torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev) for a in T.dias_por_dow])
        return self._tt[k]

    def tableros(self, estado, fila: int, n_lags: int, S: int, semilla: int, device) -> TablerosPronostico:
        dev = torch.device(device)
        hoy = self.base.tableros(estado, fila, 1, S, semilla, dev)          # rezago 0: lo observado, igual que B3
        if n_lags == 1:
            return hoy
        t = self._tensores(dev)
        g = torch.Generator(device=dev)
        g.manual_seed(int(semilla))
        dow0 = int(estado.dow[fila])
        loads, cuant, ltr = [hoy.loads], [hoy.cuant], [hoy.ltr]
        for l in range(1, n_lags):
            dias = t["dias"][(dow0 + l) % 7]
            sel = dias[torch.randint(0, len(dias), (S,), generator=g, device=dev)]
            loads.append(t["loads"][sel][None])
            cuant.append(t["cuant"][sel][None])
            ltr.append(t["ltr"][sel][None])
        return TablerosPronostico(loads=torch.cat(loads), cuant=torch.cat(cuant), ltr=torch.cat(ltr))


def _margenes(ctx, casos, politica) -> tuple:
    """(margen por escenario, violaciones por escenario, segundos) de `politica` sobre `casos`."""
    _calentar(politica, ctx.env, casos)
    t0 = time.perf_counter()
    res = ejecutar_lote(politica, ctx.env, casos.escenarios, casos.nodos, ctx.dist)
    seg = time.perf_counter() - t0
    return (np.array([r["margen"] for r in res], dtype=float), np.array([bool(r["violacion"]) for r in res]), seg)


def main():
    N = int(os.environ.get("NODOS", "20"))
    time_matrix, _, _, distance_arr, diesel_arr, *_ = load_matrices(N)
    asegurar_parametros()
    # Bancos de entrenamiento y prueba: los que falten se generan en la GPU (un solo banco de 194 nodos por período).
    verificar_bancos(N, periodos=("train", "test"), generar=os.environ.get("GENERAR_BANCOS", "1") != "0")
    market = MarketProcess(N)
    adjuntar_fuente(market)                                   # config.FUENTE_MERCADO / TABLAS_MERCADO, como main.py
    if os.environ.get("CREENCIA"):                            # sin CREENCIA: el mundo (como la evaluación de resultados_20nodos)
        from mercado.creencia import aplicar_creencia         # (solo existe si ese módulo está en el servidor)
        print(aplicar_creencia(market, os.environ["CREENCIA"]), flush=True)
    if market.fuente_tablas is None:
        raise SystemExit("B3 con pronóstico necesita las tablas del generador (TABLAS_MERCADO=generador y sus bancos).")

    ctx = ContextoEval(None, market, time_matrix, distance_arr, diesel_arr, N, None, None)
    M = int(os.environ["M_EVAL"]) if os.environ.get("M_EVAL") else mundos_de_evaluacion(market, "test")
    casos, _, _ = _casos_simulados(ctx, N, M, "test", MARKET_SEED_EVAL)
    print(f"{N} nodos · {M} escenarios de prueba · semilla de evaluación {MARKET_SEED_EVAL}", flush=True)

    b3 = ctx.politicas["B3"]
    sin = PoliticaB3(market, ctx.T, distance_arr, diesel_arr, ModeloSinMemoria(b3.modelo, market.tablas))
    salida = {}
    for nombre, pol in (("B3", b3), ("B3 sin memoria", sin)):
        m, v, seg = _margenes(ctx, casos, PoliticaBaseline(pol, nombre))
        salida[nombre] = (m, v)
        print(f"  {nombre:<15} margen medio {m.mean():8.1f} USD · violaciones {100 * v.mean():4.1f} % · {seg:.0f} s", flush=True)

    d = salida["B3 sin memoria"][0] - salida["B3"][0]
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"\n  B3 sin memoria − B3 (pareado, {len(d)} escenarios): {d.mean():+.1f} USD  "
          f"IC95 [{d.mean() - 1.96 * se:+.1f}, {d.mean() + 1.96 * se:+.1f}]")
    print("  Negativo y lejos de 0: la persistencia vale esa cantidad para B3 (parte de su ventaja sobre el DRL).")
    print("  Cerca de 0: B3 casi no usa la memoria; quitársela (o no dársela al DRL) cuesta poco.")

    ruta = f"b3_sin_memoria_{N}nodos.csv"
    pd.DataFrame({"escenario": np.arange(len(d)), "nodo": casos.nodos, "b3": salida["B3"][0],
                  "b3_sin_memoria": salida["B3 sin memoria"][0], "dif": d}).to_csv(ruta, index=False)
    print(f"  Margen por escenario: {ruta}")


if __name__ == "__main__":
    main()
