"""Fija los valores de la presencia de lanes: efecto por día de la semana (7 valores) y valor propio de la cadena por tamaño (3 valores).
Objetivo: media de las 7 ventanas de entrenamiento (tablas/ventanas_02_resumen.csv): transiciones por tamaño y % de lanes con cargas por día de la semana.
Escribe insumos_generador/presencia.csv."""
import numpy as np
import pandas as pd

from comun import TABLAS
from generador_mercado import GeneradorMercado, INS, TAMANOS

g = GeneradorMercado()
V = pd.read_csv(TABLAS / "ventanas_02_resumen.csv").set_index(["métrica", "grupo"])["entrenamiento_media"]
obj = pd.DataFrame({"si_ayer": [V[("L presencia: con cargas hoy si tuvo ayer (%)", t)] for t in TAMANOS], "no_ayer": [V[("L presencia: con cargas hoy si no tuvo ayer (%)", t)] for t in TAMANOS]},
                   index=TAMANOS) / 100
obj_dow = np.array([V[("L presencia: % de lanes con cargas por día de la semana", n)] for n in ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]]) / 100
fechas = pd.date_range("2026-07-20", periods=70)          # 20 días de calentamiento y 50 medidos
dow = fechas.dayofweek.to_numpy()
tam = g._tam_idx
lg = lambda x: np.log(x / (1 - x))
for it in range(1, 13):
    pres = np.concatenate([g._presencia(np.random.default_rng(100 + s), len(fechas), dow)[20:][None] for s in range(3)]).astype(float)   # 3 x T x lanes
    d = dow[20:]
    sim_dow = np.array([pres[:, d == k].mean() for k in range(7)])
    hoy, ayer = pres[:, 1:], pres[:, :-1]
    sim = {}
    for i, t in enumerate(TAMANOS):
        m = tam == i
        sim[t] = (hoy[:, :, m][ayer[:, :, m] == 1].mean(), hoy[:, :, m][ayer[:, :, m] == 0].mean())
    rho = g.rho_tam + 0.7 * np.array([(obj.loc[t, "si_ayer"] - obj.loc[t, "no_ayer"]) - (sim[t][0] - sim[t][1]) for t in TAMANOS])
    g.fijar_presencia(g.delta_dow + 0.8 * (lg(obj_dow) - lg(sim_dow)), np.clip(rho, 0.05, 0.95))      # el nivel medio lo fija p_presencia
    err = np.abs(sim_dow - obj_dow).max()
    print(it, f"max |dif dow| = {100 * err:.2f} pts", {t: (round(100 * sim[t][0], 1), round(100 * sim[t][1], 1)) for t in TAMANOS}, flush=True)
out = [("dow", k, v) for k, v in enumerate(g.delta_dow)] + [("rho", t, v) for t, v in zip(TAMANOS, g.rho_tam)]
pd.DataFrame(out, columns=["tipo", "clave", "valor"]).to_csv(INS / "presencia.csv", index=False, float_format="%.5f")
print("objetivo", {t: (round(100 * obj.loc[t, "si_ayer"], 1), round(100 * obj.loc[t, "no_ayer"], 1)) for t in TAMANOS})
print("dow objetivo", np.round(100 * obj_dow, 1), "\ndow simulado", np.round(100 * sim_dow, 1))
