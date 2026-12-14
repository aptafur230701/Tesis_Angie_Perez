"""Ajusta la forma de la tarifa a las ventanas de 30 días del entrenamiento (media de las 7 ventanas, tablas/ventanas_02_resumen.csv).
forma.py estima el nivel de cada forma por lane con la mediana de todo el entrenamiento y la memoria con los residuos de 78 días; al ordenar q1 ≤ q2 ≤ q3 ≤ p90 ≤ máximo
y medir en una ventana de 30 días, la forma simulada sale más ancha y con más memoria que la de las ventanas. Aquí se corrige en ciclo cerrado:
  ajuste  desplazamiento (log) de cada forma, hasta que la mediana del cociente respecto a q2 (S1) iguale la de las ventanas;
  phi     memoria de un día de mínimo y máximo (S4) y, juntas, de q1 y q3 (memoria de log(q3/q1));
  b       coeficiente sobre el residuo de q2 de cada forma (S3: correlación con ese residuo);
  escala  factor sobre la desviación propia de q1 y q3 (S5: desviación de log(q3/q1)).
Uso: python calibrar_forma.py [iteraciones]. Escribe insumos_generador/forma_param.csv (columnas b, phi, ajuste y escala)."""
import sys

import numpy as np
import pandas as pd

import forma as fm
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado, INS

n_it = int(sys.argv[1]) if len(sys.argv) > 1 else 3
g = GeneradorMercado()
g.fijar_episodio_tipico()
V = pd.read_csv(TABLAS / "ventanas_02_resumen.csv").set_index(["métrica", "grupo"])["entrenamiento_media"]
S1, S4 = "S1 mediana del cociente respecto a q2 (%)", "S4 memoria de un día de la forma"
ETQ = dict(zip(fm.COLS, fm.ETQ))
tam = pd.read_csv(INS / "lane_universo.csv").set_index("lane")["g_tam"]
par = pd.read_csv(INS / "forma_param.csv").set_index("k")
m0 = g.forma["m"] - par["ajuste"].to_numpy(dtype="float32")[None, :]           # nivel estimado, sin el ajuste
sd_base = g.forma["sd"] / par["escala"].to_numpy(dtype="float32")[None, :]           # desviación por tamaño sin la escala (la cargada ya la trae)
for it in range(n_it):
    g.forma["m"] = (m0 + par["ajuste"].to_numpy(dtype="float32")[None, :]).astype("float32")
    g.forma["phi"] = par["phi"].to_numpy(dtype="float32")
    g.forma["b"] = par["b"].to_numpy(dtype="float32")
    g.forma["sd"] = (sd_base * par["escala"].to_numpy(dtype="float32")[None, :]).astype("float32")
    res = []
    for s in (900, 901, 902, 903):
        L = g.simular(s)["lanes"]
        R = L[L["periodo"] == "replica"].copy()
        R["g_tam"] = R["lane"].map(tam)
        res.append(fm.medir_forma(R))
    med = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    e1 = {c: V[(S1, ETQ[c])] - med[(S1, ETQ[c])] for c in fm.COLS}
    e4 = {n: V[(S4, n)] - med[(S4, n)] for n in ("mínimo", "máximo", "log(q3/q1)")}
    print(f"it {it}: S1 error (pp) " + " ".join(f"{c} {e:+.2f}" for c, e in e1.items()) + " | S4 error " + " ".join(f"{n} {e:+.3f}" for n, e in e4.items()), flush=True)
    S3, S5 = "S3 correlación con el residuo de q2", "S5 desviación de la dispersión log(q3/q1)"
    s5 = V[(S5, "lane-días")] / med[(S5, "lane-días")]
    print("          S3 medido/objetivo " + " ".join(f"{c} {med[(S3, ETQ[c])]:+.3f}/{V[(S3, ETQ[c])]:+.3f}" for c in fm.COLS) + f" | S5 {med[(S5, 'lane-días')]:.4f}/{V[(S5, 'lane-días')]:.4f}", flush=True)
    for c in fm.COLS:           # S1 en %: log((1 + objetivo) / (1 + medido))
        par.loc[c, "ajuste"] += np.log1p(V[(S1, ETQ[c])] / 100) - np.log1p(med[(S1, ETQ[c])] / 100)
    for c in fm.COLS:
        par.loc[c, "b"] *= (V[(S3, ETQ[c])] / med[(S3, ETQ[c])]) ** 0.8
    par.loc[["q1", "q3"], "escala"] *= s5 ** 0.8
    par.loc["min", "phi"] += 0.8 * e4["mínimo"]
    par.loc["max", "phi"] += 0.8 * e4["máximo"]
    par.loc[["q1", "q3"], "phi"] += 0.8 * e4["log(q3/q1)"]
    par["phi"] = par["phi"].clip(0.05, 0.95)
    par.reset_index().to_csv(INS / "forma_param.csv", index=False, float_format="%.5g")
print(par.round(4).to_string())
