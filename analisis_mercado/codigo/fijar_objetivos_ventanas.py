"""Pasa los objetivos del generador a ventanas de 30 días dentro del entrenamiento (ventanas_referencia.py resumen -> tablas/ventanas_02_resumen.csv).
Escribe en insumos_generador/:
  memoria_objetivo.csv: memoria de un día del hub (cargas y tarifa) por región = media de las 7 ventanas;
  memoria_lane_ventanas.csv: memoria de la parte propia de la lane (cargas y tarifa): media, desviación y extremos del sorteo (media ± raíz de 3 desviaciones);
  hub_sd_ventanas.csv: desviación del residuo por hub en ventanas de 30 días (objetivo de la escala por hub).
Septiembre y octubre no se usan como objetivo."""
import numpy as np
import pandas as pd

from comun import TABLAS
from generador_mercado import INS

T = pd.read_csv(TABLAS / "ventanas_02_resumen.csv").set_index(["métrica", "grupo"])
nh = pd.read_csv(TABLAS / "robustez_04_memoria_por_region.csv").drop_duplicates("región").set_index("región")["hubs"]
mo = pd.DataFrame([{"region": r.upper(), "hubs": nh[r], "memoria_cargas": T.loc[("1 memoria de un día, cargas (hub)", r.upper()), "entrenamiento_media"],
                    "memoria_tarifa": T.loc[("3 memoria de un día, tarifa (hub)", r.upper()), "entrenamiento_media"]} for r in nh.index])
mo.to_csv(INS / "memoria_objetivo.csv", index=False, float_format="%.4f")
print(mo.round(3).to_string())
# memoria de la parte propia de la lane en cada ventana (ventanas_01_valores.csv): extremos del sorteo por episodio = media ± raíz de 3 desviaciones (uniforme con la misma media y desviación)
VW = pd.read_csv(TABLAS / "ventanas_01_valores.csv")
VW = VW[VW["ventana"].str.startswith("entrenamiento_")]
filas = []
for var, k in [("cargas", "L memoria de un día por lane, cargas"), ("tarifa", "L memoria de un día por lane, tarifa")]:
    v = VW[(VW["métrica"] == k) & (VW["grupo"] == "solo el componente propio")]["valor"]
    mu, sd = v.mean(), v.std(ddof=1)
    filas.append({"variable": var, "media": mu, "sd": sd, "desde": mu - np.sqrt(3) * sd, "hasta": mu + np.sqrt(3) * sd, "ventanas": ", ".join(f"{x:.3f}" for x in v)})
pd.DataFrame(filas).to_csv(INS / "memoria_lane_ventanas.csv", index=False, float_format="%.4f")
print(pd.read_csv(INS / "memoria_lane_ventanas.csv").to_string())

# Desviación del residuo por hub en ventanas de 30 días (objetivo de la escala del componente de origen de cada hub): el residuo se calcula sobre todo el panel real
# (en cada día solo usa los 15 días anteriores) y se promedia su varianza dentro de cada una de las 7 ventanas de entrenamiento; el objetivo es la raíz del promedio.
import metricas as m

P = m.cargar_panel_hub()
res = {}
for nombre, var in [("sd_res_log_cargas", "log_cargas"), ("sd_res_log_q2", "log_q2")]:
    r = m.residuo_hub(P, var, m.referencia_hub(P, var))
    d = P.loc[r.index, ["fecha", "origen"]].assign(r2=r ** 2)
    por_vent = []
    for i in range(7):
        a = pd.Timestamp("2026-06-15") + pd.Timedelta(days=7 * i)
        w = d[(d["fecha"] >= a) & (d["fecha"] <= a + pd.Timedelta(days=29))]
        por_vent.append(w.groupby("origen")["r2"].mean())
    res[nombre] = np.sqrt(pd.concat(por_vent, axis=1).mean(axis=1))
hub = pd.read_csv(INS / "hub.csv").set_index("origen").sort_index()
S = pd.DataFrame(res).reindex(hub.index)
S.to_csv(INS / "hub_sd_ventanas.csv", float_format="%.5g")
print("sd del residuo por hub: ventanas frente a 78 días (mediana del cociente)",
      {"cargas": round(float((S["sd_res_log_cargas"] / hub["sd_res_log_cargas"]).median()), 3), "tarifa": round(float((S["sd_res_log_q2"] / hub["sd_res_log_q2"]).median()), 3)})
