"""Genera réplicas de 30 días, mide con metricas.py/fidelidad.py y arma la tabla de fidelidad (reglas A y B, ver metricas_fidelidad.md).
Uso: python comprobar_generador.py [n_réplicas] [evaluar | semilla_inicial]   -> tablas/fidelidad_01<sufijo>.csv y fidelidad_01_replicas<sufijo>.csv
  evaluar          no genera: reevalúa las réplicas ya guardadas
  semilla_inicial  con un valor mayor que 1, AGREGA réplicas al archivo existente a partir de esa semilla
Variables de entorno: FID_U y FID_V fijan u_tarifa y u_cargas (por omisión se sortean por episodio); FID_NIVEL = ninguno (sin cambio de nivel) o dos posiciones
en el rango, p. ej. 0.5,0.5 (por omisión se sortea); FID_SUF añade un sufijo a los archivos de salida."""
import os
import sys
import time

import pandas as pd

import fidelidad as f
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
solo_evaluar = len(sys.argv) > 2 and sys.argv[2] == "evaluar"
semilla0 = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
SUF = os.environ.get("FID_SUF", "")
arch = TABLAS / f"fidelidad_01_replicas{SUF}.csv"
nivel = os.environ.get("FID_NIVEL")
U = {"u_tarifa": float(os.environ["FID_U"]) if "FID_U" in os.environ else None, "u_cargas": float(os.environ["FID_V"]) if "FID_V" in os.environ else None,
     "u_nivel": None if nivel is None else ("ninguno" if nivel == "ninguno" else tuple(float(x) for x in nivel.split(",")))}

if not solo_evaluar:
    g = GeneradorMercado()
    ctx = f.contexto(g, m.cargar_panel_hub())
    filas = pd.read_csv(arch).to_dict("records") if semilla0 > 1 and arch.exists() else []
    for s in range(semilla0, semilla0 + n):
        t0 = time.time()
        med = f.medir_replica(g.simular(s, **U), ctx)
        filas += [{"semilla": s, "métrica": k[0], "grupo": k[1], "valor": v} for k, v in med.items()]
        pd.DataFrame(filas).to_csv(arch, index=False, float_format="%.6g")
        print(f"semilla {s}: {time.time() - t0:.0f} s", flush=True)

tab = f.evaluar(pd.read_csv(arch), f.referencias())
tab.to_csv(TABLAS / f"fidelidad_01{SUF}.csv", index=False, float_format="%.4g")
ev = tab.dropna(subset=["pasa"])
print(f"{int(ev['pasa'].sum())} de {len(ev)} pasan")
print(ev.groupby("métrica")["pasa"].agg(["sum", "count"]).to_string())
