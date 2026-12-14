"""Fidelidad del generador en ventanas de 7 días (la escala a la que decide el agente: un ciclo dura como máximo 77 horas).
Mismas métricas y misma función de medición que en ventanas de 30 días (fidelidad.medir_replica), aplicadas a semanas de lunes a domingo:
  reales: 11 semanas consecutivas del entrenamiento, que empiezan el 15 de junio (lunes) y avanzan de 7 en 7 días (la última termina el 30 de agosto);
  réplicas: de cada réplica de 30 días se toman 3 semanas que empiezan en lunes (días 6, 13 y 20 de la réplica, que empieza el martes 1 de septiembre).
Cada semana lleva hasta 20 días previos marcados como calentamiento (los que existan en los datos reales). Se excluye la pendiente (7 días no la identifican).
Uso: python fidelidad_semanal.py real                 -> tablas/semanal_01_valores_reales.csv
     python fidelidad_semanal.py replicas <a> <b>     -> agrega las semillas a..b a tablas/semanal_02_valores_replicas.csv
     python fidelidad_semanal.py evaluar              -> tablas/semanal_03_fidelidad.csv (misma regla A y B que fidelidad.evaluar)"""
import sys
import time

import numpy as np
import pandas as pd

import fidelidad as f
import forma as fm
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado, INS

DIAS, PREVIOS, MIN_DIAS_LANE = 7, 20, 4      # una lane entra en la memoria si tuvo cargas al menos 4 de los 7 días
REALES = [(f"entrenamiento_{i + 1}", pd.Timestamp("2026-06-15") + pd.Timedelta(days=7 * i)) for i in range(11)]
OFFSETS = (6, 13, 20)                      # lunes dentro de una réplica que empieza el martes 1 de septiembre
EXCLUIR = {"11 pendiente por 30 días (%)"}
A_REAL, A_REP, A_EVAL = TABLAS / "semanal_01_valores_reales.csv", TABLAS / "semanal_02_valores_replicas.csv", TABLAS / "semanal_03_fidelidad.csv"


def recortar(H, L, a):
    """Semana que empieza en `a` con hasta PREVIOS días de calentamiento antes."""
    b, ini = a + pd.Timedelta(days=DIAS - 1), a - pd.Timedelta(days=PREVIOS)
    H, L = H[(H["fecha"] >= ini) & (H["fecha"] <= b)].copy(), L[(L["fecha"] >= ini) & (L["fecha"] <= b)].copy()
    for D in (H, L):
        D["periodo"] = np.where(D["fecha"] < a, "calentamiento", "replica")
    return {"hubs": H, "lanes": L}


def medir(sim, ctx):
    return {k: v for k, v in f.medir_replica(sim, ctx, min_dias_lane=MIN_DIAS_LANE).items() if k[0] not in EXCLUIR}


modo = sys.argv[1]
if modo == "evaluar":
    V = pd.read_csv(A_REAL).dropna(subset=["valor"])       # la primera semana (15 jun) no tiene historia previa para los hubs: sus métricas de hub quedan vacías
    R = {(met, grupo): dict(zip(d["ventana"], d["valor"])) for (met, grupo), d in V.groupby(["métrica", "grupo"], sort=False)}
    tab = f.evaluar(pd.read_csv(A_REP), R)
    tab["razon_sd"] = tab["sd_replicas"] / tab["sd_ventanas"]
    tab.to_csv(A_EVAL, index=False, float_format="%.4g")
    ev = tab.dropna(subset=["pasa"])
    print(f"{int(ev['pasa'].sum())} de {len(ev)} pasan; réplicas: {int(tab['réplicas'].max())} semanas; razón mediana de dispersiones (réplicas / reales): {tab['razon_sd'].median():.2f}")
    print(ev[~ev["pasa"].astype(bool)][["métrica", "grupo", "mediana", "p5", "p95", "real_min", "real_max"]].round(3).to_string())
    sys.exit()

g = GeneradorMercado()
H0 = m.cargar_panel_hub()
ctx = f.contexto(g, H0)
if modo == "real":
    t0 = time.time()
    L0 = fm.cargar_real()
    reg = pd.read_csv(INS / "hub.csv").set_index("origen")["region"]
    L0["origin"], L0["destination"] = L0["origin"].astype("int32"), L0["destination"].astype("int32")
    L0["region"] = L0["origin"].map(reg)
    L0["dow"] = L0["fecha"].dt.dayofweek
    L0["x_car"] = np.log(L0["load_availability"].astype("float64"))
    L0["y"] = np.log(L0["q2"].astype("float64"))
    filas = []
    for nombre, a in REALES:
        med = medir(recortar(H0, L0, a), ctx)
        filas += [{"métrica": k[0], "grupo": k[1], "ventana": nombre, "inicio": a.date(), "valor": v} for k, v in med.items()]
        print(f"{nombre} ({a.date()}): {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(filas).to_csv(A_REAL, index=False, float_format="%.6g")
else:
    a0, b0 = int(sys.argv[2]), int(sys.argv[3])
    filas = pd.read_csv(A_REP).to_dict("records") if A_REP.exists() else []
    hechas = {r["semilla"] for r in filas}
    for s in range(a0, b0 + 1):
        if s in hechas:
            continue
        t0 = time.time()
        sim = g.simular(s)
        for off in OFFSETS:
            med = medir(recortar(sim["hubs"], sim["lanes"], pd.Timestamp("2026-09-01") + pd.Timedelta(days=off)), ctx)
            filas += [{"semilla": s, "ventana": off, "métrica": k[0], "grupo": k[1], "valor": v} for k, v in med.items()]
        pd.DataFrame(filas).to_csv(A_REP, index=False, float_format="%.6g")
        print(f"semilla {s}: {time.time() - t0:.0f} s", flush=True)
