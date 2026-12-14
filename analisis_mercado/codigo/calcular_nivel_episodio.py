"""Rango del cambio de nivel que se sortea por episodio (volumen y tarifa), con las ventanas de 30 días del entrenamiento solamente.
Para cada ventana (ventanas_referencia.VENT, 7 ventanas que empiezan el 15 de jun y avanzan de 7 en 7 días) se mide log(promedio de la ventana / promedio de todo
el entrenamiento) del volumen diario (suma de cargas salientes) y de la tarifa (promedio de q2 ponderada). El generador parte del nivel promedio del entrenamiento
(`lane_universo.csv`), así que el nivel del episodio es ese cambio. Se sortea uniforme con la misma media y desviación que las ventanas: media ± raíz de 3 desviaciones.
Septiembre y octubre no se usan. Escribe insumos_generador/nivel_episodio.csv (variable, media, sd, desde, hasta)."""
import numpy as np
import pandas as pd

import metricas as m
from comun import SALIDA

P = m.cargar_panel_hub()
ini_e, fin_e = pd.Timestamp("2026-06-15"), pd.Timestamp("2026-08-31")
filas = []
for nombre, serie in [("cargas", P.groupby("fecha")["cargas_salientes"].sum()), ("tarifa", P.groupby("fecha")["q2_pond"].mean())]:
    ent = serie[(serie.index >= ini_e) & (serie.index <= fin_e)]
    niv = []
    for i in range(7):
        a = ini_e + pd.Timedelta(days=7 * i)
        w = serie[(serie.index >= a) & (serie.index <= a + pd.Timedelta(days=29))]
        niv.append(np.log(w.mean() / ent.mean()))
    mu, sd = float(np.mean(niv)), float(np.std(niv, ddof=1))
    filas.append({"variable": nombre, "media": mu, "sd": sd, "desde": mu - np.sqrt(3) * sd, "hasta": mu + np.sqrt(3) * sd, "ventanas": ", ".join(f"{x:.3f}" for x in niv)})
T = pd.DataFrame(filas)
T.to_csv(SALIDA / "insumos_generador" / "nivel_episodio.csv", index=False, float_format="%.5g")
print(T.to_string())
