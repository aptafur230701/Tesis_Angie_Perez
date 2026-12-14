"""Fija la correlación latente entre hubs por (misma región o no, banda de distancia) para que la correlación MEDIDA en las réplicas
(la misma de metricas.matriz_hub, con la referencia de entrenamiento) coincida con la media de las 7 ventanas de entrenamiento (métrica 7 de ventanas_02_resumen.csv).
Uso: python calibrar_dependencia.py [rondas]. Parte de lo ya escrito y escribe insumos_generador/dependencia_bandas.csv."""
import sys

import numpy as np
import pandas as pd

import fidelidad as f
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado, INS, sigma_por_bandas

rondas = int(sys.argv[1]) if len(sys.argv) > 1 else 4
g = GeneradorMercado()
g.fijar_episodio_tipico()
panel = m.cargar_panel_hub()
refs = {k: m.referencia_hub(panel, v) for k, v in m.VARS_HUB.items()}
DP = f._distancias()
VW = pd.read_csv(TABLAS / "ventanas_02_resumen.csv")
ETQ = f.ETQ
obj = {}
for k in ("cargas", "tarifa"):
    for _, x in VW[VW["métrica"] == f"7 correlación según distancia ({k})"].iterrows():
        tipo, etq = ("misma región", x["grupo"][len("misma región "):]) if x["grupo"].startswith("misma") else ("otra región", x["grupo"][len("otra región "):])
        obj[(k, tipo == "misma región", ETQ.index(etq))] = float(x["entrenamiento_media"])
# celdas de partida: lo ya fijado o, si no existe, la correlación de la base paramétrica (promedio en esas celdas)
b_idx = np.digitize(g.DP_hub, [250, 500, 1000, 1500, 2000])
arch = INS / "dependencia_bandas.csv"
ini = pd.read_csv(arch) if arch.exists() else None
T = {}
for (k, same, b) in obj:
    if ini is not None:
        T[(k, same, b)] = float(ini[(ini["variable"] == k) & (ini["misma"] == same) & (ini["banda"] == b)]["valor"].iloc[0])
    else:
        T[(k, same, b)] = float(g.S_param[k][(g.misma_hub == same) & (b_idx == b) & ~np.eye(len(g.hubs), dtype=bool)].mean())


def medir(semillas):
    acum = {c: [] for c in obj}
    for s in semillas:
        H = g.simular(s, con_lanes=False)["hubs"]
        for k, var_ in (("cargas", "log_cargas"), ("tarifa", "log_q2")):
            M, pdia = m.matriz_hub(H, var_, refs[k])
            Z = np.nan_to_num(M.loc[pdia.loc[M.index] == "replica"].values)
            cols = np.array(M.columns, dtype=int)
            C = np.corrcoef(Z, rowvar=False)
            iu = np.triu_indices(len(cols), 1)
            c, dd = C[iu], DP[cols[iu[0]] - 1, cols[iu[1]] - 1]
            reg = pd.Series(g.region_hub, index=g.hubs).reindex(cols).values
            same = reg[iu[0]] == reg[iu[1]]
            bb = np.digitize(dd, [250, 500, 1000, 1500, 2000])
            for (kk, sm, b) in obj:
                if kk == k:
                    acum[(kk, sm, b)].append(np.nanmean(c[(same == sm) & (bb == b)]))
    return {c: float(np.mean(v)) for c, v in acum.items()}


def aplicar():
    for k in ("cargas", "tarifa"):
        g.fijar_sigma(k, sigma_por_bandas(g.DP_hub, g.misma_hub, {(sm, b): v for (kk, sm, b), v in T.items() if kk == k}, g.S_param[k]))


for r in range(rondas):
    aplicar()
    med = medir(range(2000, 2012))
    err = {c: med[c] - obj[c] for c in obj}
    print(f"ronda {r}: error absoluto máx {max(abs(x) for x in err.values()):.3f}, medio {np.mean([abs(x) for x in err.values()]):.3f}", flush=True)
    for c in obj:                                   # actualización multiplicativa amortiguada; piso para que una celda no quede en 0
        T[c] = float(np.clip(T[c] * (obj[c] / max(med[c], 0.02)) ** 0.8, 0.0, 0.97))
aplicar()
med = medir(range(2100, 2112))
print("final: error absoluto máx {:.3f}, medio {:.3f}".format(max(abs(med[c] - obj[c]) for c in obj), np.mean([abs(med[c] - obj[c]) for c in obj])))
pd.DataFrame([{"variable": k, "misma": sm, "banda": b, "etiqueta": ETQ[b], "valor": v, "objetivo_medido": obj[(k, sm, b)], "medido": med[(k, sm, b)]}
              for (k, sm, b), v in T.items()]).to_csv(arch, index=False, float_format="%.5f")
