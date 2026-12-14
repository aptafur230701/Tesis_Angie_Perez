"""Referencias reales en ventanas de 30 días, medidas con LA MISMA función que las réplicas (fidelidad.medir_replica).
Las réplicas del generador son ventanas de 30 días (con 20 días previos de calentamiento para el nivel regional reciente); las referencias del informe
para el entrenamiento están medidas en 78 días, y una ventana más larga da una memoria más alta aunque el mercado se comporte igual. Aquí cada ventana
real se mide como una réplica:
  entrenamiento: 7 ventanas de 30 días que empiezan el 15 de junio y avanzan de 7 en 7 días (la última empieza el 27 de julio y termina el 25 de agosto);
  validación: 1 a 30 de septiembre; prueba: 1 a 30 de octubre.
Los 20 días previos a cada ventana se marcan como calentamiento (los que existan: antes del 15 de junio no hay datos).
Uso: python ventanas_referencia.py <índices de ventana separados por coma | todas>   -> agrega a tablas/ventanas_01_valores.csv
El resumen por métrica (media, mínimo y máximo de las ventanas de entrenamiento; septiembre; octubre) lo arma `python ventanas_referencia.py resumen`."""
import sys
import time

import numpy as np
import pandas as pd

import fidelidad as f
import forma as fm
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado, INS

VENT = [(f"entrenamiento_{i + 1}", pd.Timestamp("2026-06-15") + pd.Timedelta(days=7 * i)) for i in range(7)] + [("validacion", pd.Timestamp("2026-09-01")), ("prueba", pd.Timestamp("2026-10-01"))]
ARCH = TABLAS / "ventanas_01_valores.csv"

if sys.argv[1] == "resumen":
    V = pd.read_csv(ARCH)
    V["periodo"] = V["ventana"].str.replace(r"_\d+$", "", regex=True)
    ent = V[V["periodo"] == "entrenamiento"].groupby(["métrica", "grupo"])["valor"].agg(entrenamiento_media="mean", entrenamiento_min="min", entrenamiento_max="max", ventanas="size")
    otros = V[V["periodo"] != "entrenamiento"].pivot_table(index=["métrica", "grupo"], columns="periodo", values="valor")
    T = ent.join(otros).reset_index()
    T.to_csv(TABLAS / "ventanas_02_resumen.csv", index=False, float_format="%.5g")
    print(T.round(3).to_string())
    sys.exit()

sel = range(len(VENT)) if sys.argv[1] == "todas" else [int(x) for x in sys.argv[1].split(",")]
g = GeneradorMercado()
H0 = m.cargar_panel_hub()
ctx = f.contexto(g, H0)
t0 = time.time()
L0 = fm.cargar_real()
reg = pd.read_csv(INS / "hub.csv").set_index("origen")["region"]
L0["origin"], L0["destination"] = L0["origin"].astype("int32"), L0["destination"].astype("int32")
L0["region"] = L0["origin"].map(reg)
L0["dow"] = L0["fecha"].dt.dayofweek
L0["x_car"] = np.log(L0["load_availability"].astype("float64"))
L0["y"] = np.log(L0["q2"].astype("float64"))
print(f"lanes reales: {len(L0)} filas, {time.time() - t0:.0f} s", flush=True)
previo = pd.read_csv(ARCH) if ARCH.exists() else pd.DataFrame(columns=["métrica", "grupo", "ventana", "inicio", "valor"])
for i in sel:
    nombre, a = VENT[i]
    b = a + pd.Timedelta(days=29)
    ini = a - pd.Timedelta(days=20)
    t1 = time.time()
    H = H0[(H0["fecha"] >= ini) & (H0["fecha"] <= b)].copy()
    L = L0[(L0["fecha"] >= ini) & (L0["fecha"] <= b)].copy()
    for D in (H, L):
        D["periodo"] = np.where(D["fecha"] < a, "calentamiento", "replica")
    med = f.medir_replica({"hubs": H, "lanes": L}, ctx)
    nuevo = pd.DataFrame([{"métrica": k[0], "grupo": k[1], "ventana": nombre, "inicio": a.date(), "valor": v} for k, v in med.items()])
    previo = pd.concat([previo[previo["ventana"] != nombre], nuevo], ignore_index=True)
    previo.to_csv(ARCH, index=False, float_format="%.6g")
    print(f"{nombre} ({a.date()} a {b.date()}): {len(nuevo)} métricas, {time.time() - t1:.0f} s", flush=True)
