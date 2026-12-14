"""Fija con las ventanas de 30 días del entrenamiento (tablas/ventanas_02_resumen.csv, media de las 7 ventanas) los valores del generador que no
salen de una estimación directa (hoy solo la escala de la desviación del residuo de la lane por tamaño). Uso: python calibrar_extras.py [iteraciones]   (parte de lo ya escrito y escribe insumos_generador/ajustes.csv).
  escala_sd_<variable>_<tamaño>   factor sobre la desviación del residuo de la lane por tamaño (objetivo: desviación media de las ventanas)"""
import sys

import numpy as np
import pandas as pd

import fidelidad as f
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado, INS, TAMANOS

n_it = int(sys.argv[1]) if len(sys.argv) > 1 else 3
arch = INS / "ajustes.csv"
g = GeneradorMercado()
g.fijar_episodio_tipico()        # episodio promedio: memoria propia y nivel en el centro del sorteo
ctx = f.contexto(g, m.cargar_panel_hub())
V = pd.read_csv(TABLAS / "ventanas_02_resumen.csv").set_index(["métrica", "grupo"])["entrenamiento_media"]
OBJ_SD = {(k, t): V[(f"L desviación del residuo de la lane, {k}", t)] for k in ("cargas", "tarifa") for t in TAMANOS}
ex = g.ajustes
for k in ("cargas", "tarifa"):
    for t in TAMANOS:
        ex.setdefault(f"escala_sd_{k}_{t}", 1.0)


def guardar():
    pd.DataFrame({"clave": list(ex), "valor": list(ex.values())}).to_csv(arch, index=False, float_format="%.5f")


for it in range(n_it):
    meds = [f.medir_replica(g.simular(s), ctx) for s in (900, 901, 902, 903)]
    med = {k: float(np.mean([x[k] for x in meds])) for k in meds[0]}
    sd_med = {(k, t): med[(f"L desviación del residuo de la lane, {k}", t)] for k in ("cargas", "tarifa") for t in TAMANOS}
    print(f"it {it}: " + " ".join(f"{k[0][:2]}-{k[1][:3]} {sd_med[k]:.3f}/{OBJ_SD[k]:.3f}" for k in OBJ_SD), flush=True)
    for k in ("cargas", "tarifa"):
        for t in TAMANOS:
            ex[f"escala_sd_{k}_{t}"] *= OBJ_SD[(k, t)] / sd_med[(k, t)]
        g.fijar_escala_sd(k, [ex[f"escala_sd_{k}_{t}"] for t in TAMANOS])
    guardar()
print({k: round(v, 4) for k, v in ex.items()})
