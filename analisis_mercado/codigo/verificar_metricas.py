"""Comprueba que metricas.py reproduce las cifras del informe (tablas/*.csv) antes de usarlo en el simulado.
Uso: python verificar_metricas.py [hub|lane|todo]   (por defecto todo). Escribe tablas/verificacion_metricas.csv."""
import sys

import numpy as np
import pandas as pd

import metricas as m
from comun import TABLAS

modo = sys.argv[1] if len(sys.argv) > 1 else "todo"
filas = []


def anota(grupo, nombre, periodo, calculado, informe):
    filas.append({"grupo": grupo, "métrica": nombre, "periodo": periodo, "calculado": calculado, "informe": informe,
                  "diferencia": calculado - informe})


if modo in ("hub", "todo"):
    panel = m.cargar_panel_hub()
    acf = pd.read_csv(TABLAS / "persistencia_01_acf.csv")
    reg = pd.read_csv(TABLAS / "robustez_04_memoria_por_region.csv")
    nombres = {"cargas": "Cargas salientes", "ltr": "LTR", "tarifa": "Tarifa mediana (q2)"}
    for k, var in m.VARS_HUB.items():
        ref = m.referencia_hub(panel, var)
        for lag in ([1, 2, 3] if k == "cargas" else [1]):
            r = m.memoria_hub(panel, var, ref, lag=lag)
            for _, f in r.iterrows():
                v = acf[(acf["variable"] == nombres[k]) & (acf["versión del residuo"] == "ciclo semanal + nivel reciente")
                        & (acf["periodo"] == f["periodo"]) & (acf["rezago"] == lag)]["acf"].iloc[0]
                anota("hub global", f"{k} rezago {lag}", f["periodo"], f["acf"], v)
        r = m.memoria_hub(panel, var, ref, lag=1, por_region=True)
        for _, f in r.iterrows():
            v = reg[(reg["variable"] == nombres[k]) & (reg["región"] == f["grupo"].title()) & (reg["periodo"] == f["periodo"])]["acf"].iloc[0]
            anota("hub región", f"{k} {f['grupo'].title()}", f["periodo"], f["acf"], v)

if modo in ("lane", "todo"):
    LL = m.cargar_lanes()
    LL["r_car"] = m.lane_residuo(LL, "x_car")
    LL["r_tar"] = m.lane_residuo(LL, "y")
    LL["e_car"] = m.componente_propio(LL, "r_car")
    LL["e_tar"] = m.componente_propio(LL, "r_tar")
    mem = pd.read_csv(TABLAS / "lane_02_memoria.csv")
    desc = pd.read_csv(TABLAS / "lane_01_descomposicion.csv")
    g = m.grupos_lane(LL)
    LL["g_tam"], LL["g_reg"] = g["g_tam"], g["g_reg"]
    for var, nom, col, ecol in [("cargas", "Cargas", "r_car", "e_car"), ("tarifa", "Tarifa", "r_tar", "e_tar")]:
        consultas = [("todas", "todas las lanes", LL, col), ("todas", "solo el componente propio", LL, ecol)]
        consultas += [("tamaño", t, LL[LL["g_tam"] == t], col) for t in ["pequeñas", "medianas", "grandes"]]
        consultas += [("región de origen", r, LL[LL["g_reg"] == r], col) for r in ["Northeast", "Midwest", "Southeast", "Southwest", "West"]]
        for eje, grupo, d, c in consultas:
            for p, (e_, lo, hi) in m.lane_memoria(d, c).items():
                v = mem[(mem["variable"] == nom) & (mem["eje"] == eje) & (mem["grupo"] == grupo) & (mem["periodo"] == p)]["acf"].iloc[0]
                anota("lane memoria", f"{var} {eje}: {grupo}", p, e_, v)
        for p in m.PERIODOS:
            d = LL[LL["periodo"] == p]
            c = m.lane_componentes(pd.DataFrame({"r": d[col], "fecha": d["fecha"], "origin": d["origin"], "destination": d["destination"]}))
            v = desc[(desc["variable"] == nom) & (desc["muestra"] == "todas las lanes") & (desc["periodo"] == p)].iloc[0]
            for parte in ["todo el país", "hub de origen", "hub de destino", "propia de la lane"]:
                anota("lane varianza", f"{var} {parte}", p, c[parte], v[parte])

out = pd.DataFrame(filas)
out.to_csv(TABLAS / f"verificacion_metricas_{modo}.csv", index=False, float_format="%.5g")
print(f"{len(out)} cifras comparadas; |diferencia| máxima = {out['diferencia'].abs().max():.5f}")
print(out.groupby("grupo")["diferencia"].agg(lambda s: s.abs().max()).round(5).to_string())
