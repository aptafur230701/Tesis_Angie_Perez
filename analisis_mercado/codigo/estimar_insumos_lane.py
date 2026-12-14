"""Paso 5 (insumos a nivel lane): patrón semanal por lane, universo de lanes, presencia, escala y pesos de los componentes.
Solo entrenamiento. Escribe en insumos_generador/: lane_universo.csv, lane_patron_semanal.csv, lane_escala.csv, lane_pesos.csv, presencia_dow.csv."""
import numpy as np
import pandas as pd

import metricas as m
from comun import SALIDA, TABLAS, PROCESADOS

OUT = SALIDA / "insumos_generador"
DIAS_ENT = 78

LL = m.cargar_lanes(min_dias_ent=20)
g = m.grupos_lane(LL)
LL["g_tam"] = g["g_tam"]
ent = LL[LL["periodo"] == "entrenamiento"]

# Universo: lanes con 20 días o más con cargas en entrenamiento (el de las secciones 9 y 10 del informe)
u = ent.groupby("lane").agg(origin=("origin", "first"), destination=("destination", "first"), region=("region", "first"),
                            dias_ent=("fecha", "size"), mu_log_cargas=("x_car", "mean"), mu_log_q2=("y", "mean"))
u["p_presencia"] = u["dias_ent"] / DIAS_ENT
u["g_tam"] = LL.groupby("lane")["g_tam"].first()
u.to_csv(OUT / "lane_universo.csv", float_format="%.6g")
R = pd.read_csv(PROCESADOS / "region_dia.csv")
cobertura = ent["load_availability"].sum() / R[R["periodo"] == "entrenamiento"]["cargas_salientes"].sum()
print(f"lanes en el universo: {len(u):,}; cobertura de las cargas de entrenamiento: {100 * cobertura:.1f} %")

# Patrón semanal por lane (entre días con cargas): cargas y tarifa
pc, pt = m.referencia_lane(LL, "x_car")["s"], m.referencia_lane(LL, "y")["s"]
pd.DataFrame({"dow": range(7), "log_patron_cargas": pc.reindex(range(7)).values, "log_patron_tarifa": pt.reindex(range(7)).values}).to_csv(
    OUT / "lane_patron_semanal.csv", index=False, float_format="%.5g")

# Escala por tamaño (escala_01, entrenamiento) y transiciones de presencia por tamaño (presencia_01, entrenamiento)
esc = pd.read_csv(TABLAS / "escala_01_por_tamano.csv").set_index("lanes")
pre = pd.read_csv(TABLAS / "presencia_01_transiciones.csv")
pre = pre[pre["periodo"] == "entrenamiento"].set_index("lanes")
tab = pd.DataFrame({"sd_cargas": esc["desv. est. cargas (ent.)"], "sd_tarifa": esc["desv. est. tarifa (ent.)"],
                    "p_si_ayer": pre["con cargas hoy, si tuvo ayer"] / 100, "p_si_no_ayer": pre["con cargas hoy, si no tuvo ayer"] / 100,
                    "presencia": pre["con cargas en el día"] / 100}).loc[["pequeñas", "medianas", "grandes", "todas"]]
tab.index.name = "tamano"
tab.to_csv(OUT / "lane_escala.csv", float_format="%.5g")

# Pesos de la varianza del residuo de la lane (lane_01, "todas las lanes", entrenamiento) y memoria de la parte propia (lane_02)
d01 = pd.read_csv(TABLAS / "lane_01_descomposicion.csv")
d01 = d01[(d01["muestra"] == "todas las lanes") & (d01["periodo"] == "entrenamiento")].set_index("variable")
d02 = pd.read_csv(TABLAS / "lane_02_memoria.csv")
filas = []
for var, nom in [("cargas", "Cargas"), ("tarifa", "Tarifa")]:
    mp = d02[(d02["variable"] == nom) & (d02["grupo"] == "solo el componente propio") & (d02["periodo"] == "entrenamiento")]["acf"].iloc[0]
    filas.append({"variable": var, "w_pais": d01.loc[nom, "todo el país"], "w_origen": d01.loc[nom, "hub de origen"],
                  "w_destino": d01.loc[nom, "hub de destino"], "w_propia": d01.loc[nom, "propia de la lane"], "memoria_propia": mp})
pd.DataFrame(filas).to_csv(OUT / "lane_pesos.csv", index=False, float_format="%.5g")

# Presencia según el día de la semana: desplazamiento logit respecto al promedio de la semana
p2 = pd.read_csv(TABLAS / "presencia_02_dia_semana.csv")
pr = p2["lanes con cargas (%)"].to_numpy() / 100
lg = lambda p: np.log(p / (1 - p))
pd.DataFrame({"dow": range(7), "presencia": pr, "delta_logit": lg(pr) - lg(pr.mean())}).to_csv(OUT / "presencia_dow.csv", index=False, float_format="%.5g")
print(tab.round(3).to_string())
print(pd.DataFrame(filas).round(3).to_string())
