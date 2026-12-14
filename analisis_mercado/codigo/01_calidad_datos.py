"""Paso 1 del plan: calidad de datos y construcción de los paneles.

Entradas : los 153 CSV diarios de mercado y hubs_id.xlsx (solo lectura).
Salidas  : tablas/calidad_*.csv y datos_procesados/{hub_dia,region_dia}.csv

Ejecutar:  python 01_calidad_datos.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import (COLUMNAS_NUM, FERIADOS, PROCESADOS, TABLAS, cargar_distancias,
                   cargar_hubs, cargar_lane_dia, periodo)

warnings.filterwarnings("ignore", category=RuntimeWarning)

res = []  # tabla resumen: (bloque, chequeo, valor, detalle)


def r(bloque, chequeo, valor, detalle=""):
    res.append({"bloque": bloque, "chequeo": chequeo, "valor": valor, "detalle": detalle})


df = cargar_lane_dia()
hubs = cargar_hubs().rename(columns={"id": "hub"})
N = hubs.shape[0]

# ---------------------------------------------------------------- 1. Estructura
fechas = np.sort(df["fecha"].unique())
D = len(fechas)
rango = pd.date_range(fechas.min(), fechas.max())
r("estructura", "filas totales", len(df))
r("estructura", "archivos (días)", D, f"{pd.Timestamp(fechas.min()).date()} a {pd.Timestamp(fechas.max()).date()}")
r("estructura", "días calendario faltantes", len(rango) - D)
filas_dia = df.groupby("fecha").size()
r("estructura", "filas por día (mín–máx)", f"{filas_dia.min()}–{filas_dia.max()}", f"esperado {N}x{N}={N*N}")
r("estructura", "lanes duplicadas (fecha, origen, destino)", int(df.duplicated(["fecha", "origen", "destino"]).sum()))
r("estructura", "start_date distinto de la fecha del archivo", int((df["start_date"] != df["fecha"]).sum()))
for c in ["approved", "equip", "resolution_org", "resolution_dest"]:
    r("estructura", f"columna constante: {c}", df[c].nunique() == 1, str(df[c].unique()[:3]))
df["diagonal"] = df["origen"] == df["destino"]
r("estructura", "filas con origen = destino", int(df["diagonal"].sum()),
  f"{df.loc[df.diagonal,'load_availability'].gt(0).mean():.1%} con cargas; distancia media {df.loc[df.diagonal,'distance'].mean():.0f} mi")

# ---------------------------------------------------------------- 2. Hubs y regiones
hub_set_datos = set(df["origen"]) | set(df["destino"])
r("hubs", "hubs en datos / en hubs_id.xlsx", f"{len(hub_set_datos)} / {N}",
  f"fuera de hubs_id: {sorted(hub_set_datos - set(hubs.hub))[:5]}")
reg = hubs.set_index("hub")["region"]
inc_reg = (df["region_destino"] != df["destino"].map(reg)).sum()
inc_st = (df["state"] != df["destino"].map(hubs.set_index("hub")["state"])).sum()
r("hubs", "región del destino distinta de hubs_id.xlsx (filas)", int(inc_reg))
r("hubs", "estado del destino distinto de hubs_id.xlsx (filas)", int(inc_st))
r("hubs", "hubs por región", hubs["region"].value_counts().to_dict())
r("hubs", "coordenadas faltantes", int(hubs[["lat", "lng"]].isna().sum().sum()))

# ---------------------------------------------------------------- 3. Tensores [día, origen, destino]
df = df.sort_values(["fecha", "origen", "destino"]).reset_index(drop=True)
ok_grilla = (len(df) == D * N * N) and (df["origen"].min() == 1) and (df["origen"].max() == N)
r("estructura", "grilla completa día x origen x destino", bool(ok_grilla))
if not ok_grilla:
    raise SystemExit("La grilla no es completa: revisar antes de continuar.")


def T(col):
    return df[col].to_numpy(dtype="float64").reshape(D, N, N)


L, DIST, MIN, Q1, Q2, Q3, P90, MAX, MEAN = (T(c) for c in
    ["load_availability", "distance", "min", "q1", "q2", "q3", "p90", "max", "mean"])
LTRt, TR = T("load_to_truck_ratio"), T("trucks")
off = ~np.eye(N, dtype=bool)  # lanes sin la diagonal

# ---------------------------------------------------------------- 4. Columnas
filas_col = []
for c in COLUMNAS_NUM:
    s = df[c]
    filas_col.append({"columna": c, "tipo": str(s.dtype), "n_nan": int(s.isna().sum()),
                      "n_cero": int((s == 0).sum()), "n_negativo": int((s < 0).sum()),
                      "min": s.min(), "p01": s.quantile(.01), "mediana": s.median(),
                      "p99": s.quantile(.99), "p999": s.quantile(.999), "max": s.max()})
pd.DataFrame(filas_col).to_csv(TABLAS / "calidad_04_columnas.csv", index=False)

# ---------------------------------------------------------------- 5. Distancia
cte = np.nanmax(DIST, axis=0) - np.nanmin(DIST, axis=0)
r("distancia", "lanes cuya distancia cambia entre días", int((cte > 0).sum()))
asim = np.abs(DIST[0] - DIST[0].T)[off]
r("distancia", "pares con |d(i→j) − d(j→i)| > 1 milla", f"{(asim > 1).mean():.2%}",
  f"máx {asim.max():.1f} mi")
r("distancia", "distancia ≤ 0 fuera de la diagonal", int((DIST[:, off] <= 0).sum()))

# ---------------------------------------------------------------- 6. Cargas y ceros
cero = (L == 0)
r("cargas", "% de lane-días sin cargas (todas)", f"{cero.mean():.1%}")
r("cargas", "% de lane-días sin cargas (sin diagonal)", f"{cero[:, off].mean():.1%}")
dia_cero = cero[:, off].mean(axis=1)
r("cargas", "% sin cargas por día (mín–máx, sin diagonal)", f"{dia_cero.min():.1%}–{dia_cero.max():.1%}")
r("cargas", "cargas negativas o no enteras", int(((L < 0) | (L != np.round(L))).sum()))
r("cargas", "tarifa presente en lane-días sin cargas", f"{(~np.isnan(Q2[cero])).mean():.1%}",
  "las tarifas de lanes sin cargas no son observaciones de mercado ese día")

# ¿Las tarifas de lanes sin cargas se arrastran del día previo?
ig = (Q2[1:] == Q2[:-1])
ig_cero = ig[cero[1:] & off].mean()
ig_pos = ig[(~cero[1:]) & (~cero[:-1]) & off].mean()
ig_0pos = ig[(~cero[1:]) & cero[:-1] & off].mean()
r("cargas", "q2 idéntico al del día previo: lane sin cargas hoy", f"{ig_cero:.2%}")
r("cargas", "q2 idéntico al del día previo: cargas hoy y ayer", f"{ig_pos:.2%}")
r("cargas", "q2 idéntico al del día previo: cargas hoy, sin cargas ayer", f"{ig_0pos:.2%}")

# ---------------------------------------------------------------- 7. Cuantiles
orden = {
    "min > q1": MIN > Q1 + 1e-9, "q1 > q2": Q1 > Q2 + 1e-9, "q2 > q3": Q2 > Q3 + 1e-9,
    "q3 > p90": Q3 > P90 + 1e-9, "p90 > max": P90 > MAX + 1e-9,
    "mean fuera de [min, max]": (MEAN < MIN - 1e-9) | (MEAN > MAX + 1e-9)}
for k, v in orden.items():
    r("tarifa", f"violación de orden: {k}", int(v.sum()))
iguales = (Q1 == Q3)[:, off]
r("tarifa", "lane-días con q1 = q3 (sin dispersión)", f"{iguales.mean():.1%}",
  f"entre lane-días con cargas: {(Q1 == Q3)[~cero & off].mean():.1%}")

# ---------------------------------------------------------------- 8. LTR y camiones
ltr_hub = np.nanmax(LTRt, axis=2)                 # valor por origen y día
ltr_cte = (np.nanmax(LTRt, axis=2) - np.nanmin(LTRt, axis=2) == 0).all()
r("ltr_camiones", "LTR constante dentro de cada (origen, día)", bool(ltr_cte))
pos = (LTRt > 0) & (L >= 0)
dif = np.abs(TR - L / np.where(LTRt > 0, LTRt, np.nan))
r("ltr_camiones", "máx |camiones − cargas/LTR| (lane con LTR>0)", f"{np.nanmax(dif):.2e}",
  "los camiones por lane no son una variable independiente: = cargas / LTR del origen")
r("ltr_camiones", "hub-días con LTR = 0", int((ltr_hub == 0).sum()), f"{(ltr_hub == 0).mean():.2%} de {D*N}")
r("ltr_camiones", "hub-días con LTR = 0 y cargas salientes > 0", int(((ltr_hub == 0) & (L.sum(axis=2) > 0)).sum()))
r("ltr_camiones", "filas con camiones = NaN", int(np.isnan(TR).sum()),
  f"{int((np.isnan(TR) & ~cero).sum())} con cargas>0; origen-días: {int(np.isnan(TR).any(axis=2).sum())}")
lp = ltr_hub[ltr_hub > 0]
q1l, q3l = np.quantile(np.log(lp), [.25, .75])
cerca = np.exp(q3l + 3 * (q3l - q1l))
r("ltr_camiones", "LTR por hub-día: mediana / p99 / p99,9 / máx",
  f"{np.median(lp):.1f} / {np.quantile(lp, .99):.1f} / {np.quantile(lp, .999):.1f} / {lp.max():.0f}")
r("ltr_camiones", "hub-días con LTR sobre la cerca de Tukey en log (3·IQR)", int((lp > cerca).sum()),
  f"cerca = {cerca:.1f}")
r("ltr_camiones", "hub-días con LTR idéntico al del día previo", f"{(ltr_hub[1:] == ltr_hub[:-1])[ltr_hub[1:] > 0].mean():.2%}")

# ---------------------------------------------------------------- 9. Atípicos de tarifa (q2, lanes con cargas)
Q2c = np.where(~cero & off, Q2, np.nan)
n_obs = np.sum(~np.isnan(Q2c), axis=0)
med = np.nanmedian(Q2c, axis=0)
mad = np.nanmedian(np.abs(Q2c - med), axis=0)
# Escala robusta con piso del 5 % de la mediana de la lane: evita que lanes casi
# constantes (MAD ≈ 0) marquen como atípica cualquier variación pequeña.
escala = np.maximum(1.4826 * mad, 0.05 * med)
z = (Q2c - med) / escala
valido = (n_obs >= 20)[None, :, :] & ~np.isnan(z)
atip = valido & (np.abs(z) > 8)
r("atipicos", "lane-días con |z robusto de q2| > 8 (escala con piso 5 % de la mediana; lanes con ≥20 días con cargas)",
  int(atip.sum()), f"{atip.sum() / valido.sum():.3%} de {int(valido.sum())}")
rat = Q2c[1:] / Q2c[:-1]
sal = np.nansum((rat > 1.5) | (rat < 1 / 1.5))
r("atipicos", "saltos diarios de q2 mayores a ±50 % (cargas hoy y ayer)", int(sal),
  f"{sal / np.sum(~np.isnan(rat)):.3%} de los pares")
di, io, jo = np.where(atip)
orden_idx = np.argsort(-np.abs(z[di, io, jo]))[:200]
top = pd.DataFrame({"fecha": pd.to_datetime(fechas[di[orden_idx]]), "origen": io[orden_idx] + 1,
                    "destino": jo[orden_idx] + 1, "q2": Q2[di[orden_idx], io[orden_idx], jo[orden_idx]],
                    "mediana_lane": med[io[orden_idx], jo[orden_idx]],
                    "z_robusto": z[di[orden_idx], io[orden_idx], jo[orden_idx]],
                    "cargas": L[di[orden_idx], io[orden_idx], jo[orden_idx]]})
top.to_csv(TABLAS / "calidad_05_atipicos_tarifa_top200.csv", index=False)

# ---------------------------------------------------------------- 10. Tabla por día
f = pd.to_datetime(fechas)
Lo = np.where(off, L, 0)
por_dia = pd.DataFrame({
    "fecha": f, "dia_semana": f.day_name(), "periodo": periodo(pd.Series(f)).to_numpy(),
    "feriado": [FERIADOS.get(x, "") for x in f],
    "filas": filas_dia.reindex(f).to_numpy(),
    "lanes_con_cargas": ((L > 0) & off).sum(axis=(1, 2)),
    "pct_lanes_sin_cargas": cero[:, off].mean(axis=1),
    "cargas_totales_sin_diag": Lo.sum(axis=(1, 2)),
    "hubs_con_cargas_salientes": (Lo.sum(axis=2) > 0).sum(axis=1),
    "hubs_con_ltr_cero": (ltr_hub == 0).sum(axis=1),
    "hubs_con_camiones_nan": np.isnan(TR).any(axis=2).sum(axis=1),
    "q2_mediana_lanes_con_cargas": np.nanmedian(np.where(~cero & off, Q2, np.nan).reshape(D, -1), axis=1),
})
por_dia.to_csv(TABLAS / "calidad_02_por_dia.csv", index=False)

# ---------------------------------------------------------------- 11. Tabla por hub
hub_id = np.arange(1, N + 1)
por_hub = hubs[["hub", "name", "state", "region", "lat", "lng"]].copy()
por_hub["dias_con_cargas_salientes"] = (Lo.sum(axis=2) > 0).sum(axis=0)
por_hub["dias_con_cargas_entrantes"] = (Lo.sum(axis=1) > 0).sum(axis=0)
por_hub["cargas_salientes_media_dia"] = Lo.sum(axis=2).mean(axis=0)
por_hub["cargas_entrantes_media_dia"] = Lo.sum(axis=1).mean(axis=0)
por_hub["dias_ltr_cero"] = (ltr_hub == 0).sum(axis=0)
por_hub["dias_camiones_nan"] = np.isnan(TR).any(axis=2).sum(axis=0)
por_hub["pct_lanes_con_cargas"] = ((L > 0) & off).sum(axis=(0, 2)) / (D * (N - 1))
por_hub.to_csv(TABLAS / "calidad_03_por_hub.csv", index=False)
r("hubs", "hubs sin cargas salientes en ningún día", int((por_hub.dias_con_cargas_salientes == 0).sum()))
r("hubs", "hubs sin cargas entrantes en ningún día", int((por_hub.dias_con_cargas_entrantes == 0).sum()))
r("hubs", "hubs con cargas salientes en menos del 50 % de los días", int((por_hub.dias_con_cargas_salientes < D / 2).sum()))
r("hubs", "cargas salientes diarias por hub: mediana / p90 / máx",
  f"{por_hub.cargas_salientes_media_dia.median():.0f} / {por_hub.cargas_salientes_media_dia.quantile(.9):.0f} / {por_hub.cargas_salientes_media_dia.max():.0f}")
tot = por_hub.cargas_salientes_media_dia.sort_values(ascending=False)
r("hubs", "hubs que concentran el 80 % de las cargas salientes", int((tot.cumsum() / tot.sum() < .8).sum() + 1))

# ---------------------------------------------------------------- 12. Paneles
ff = np.repeat(f.to_numpy(), N)
oo = np.tile(hub_id, D)
cargas_ext = Lo.sum(axis=2)                           # salientes sin diagonal
cargas_tot = L.sum(axis=2)                            # salientes con diagonal
entr_ext = Lo.sum(axis=1)                             # entrantes sin diagonal
n_lanes = ((L > 0) & off).sum(axis=2)
w = np.where(off & (L > 0), L, 0.0)
q2_pond = np.where(w.sum(axis=2) > 0, (w * np.nan_to_num(Q2)).sum(axis=2) / np.where(w.sum(axis=2) > 0, w.sum(axis=2), 1), np.nan)
q2_med = np.nanmedian(np.where(off & (L > 0), Q2, np.nan), axis=2)
q1_pond = np.where(w.sum(axis=2) > 0, (w * np.nan_to_num(Q1)).sum(axis=2) / np.where(w.sum(axis=2) > 0, w.sum(axis=2), 1), np.nan)
q3_pond = np.where(w.sum(axis=2) > 0, (w * np.nan_to_num(Q3)).sum(axis=2) / np.where(w.sum(axis=2) > 0, w.sum(axis=2), 1), np.nan)
mean_pond = np.where(w.sum(axis=2) > 0, (w * np.nan_to_num(MEAN)).sum(axis=2) / np.where(w.sum(axis=2) > 0, w.sum(axis=2), 1), np.nan)
ltr_pan = np.where(ltr_hub > 0, ltr_hub, np.nan)      # LTR = 0 se trata como dato faltante
camiones = np.where(ltr_hub > 0, cargas_tot / np.where(ltr_hub > 0, ltr_hub, 1), np.nan)
# La distancia de cada lane sale de datos/distance.csv (fija, filas = origen, columnas = destino), no de la columna diaria.
_Dm = cargar_distancias()
DIST_FIJA = _Dm.reindex(index=hub_id, columns=hub_id).to_numpy(dtype="float64")
dist_pond = np.where(w.sum(axis=2) > 0, (w * DIST_FIJA[None, :, :]).sum(axis=2) / np.where(w.sum(axis=2) > 0, w.sum(axis=2), 1), np.nan)

hub = pd.DataFrame({
    "fecha": ff, "origen": oo,
    "cargas_salientes": cargas_ext.ravel(), "cargas_salientes_con_diag": cargas_tot.ravel(),
    "cargas_entrantes": entr_ext.ravel(), "lanes_con_cargas": n_lanes.ravel(),
    "ltr": ltr_pan.ravel(), "camiones": camiones.ravel(),
    "q1_pond": q1_pond.ravel(), "q2_pond": q2_pond.ravel(), "q3_pond": q3_pond.ravel(),
    "mean_pond": mean_pond.ravel(),
    "q2_mediana_lanes": q2_med.ravel(), "distancia_pond": dist_pond.ravel()})
hub = hub.merge(hubs[["hub", "name", "state", "region"]].rename(
    columns={"hub": "origen", "name": "nombre", "state": "estado", "region": "region_origen"}), on="origen")
hub["periodo"] = periodo(hub["fecha"]).to_numpy()
hub["dia_semana"] = hub["fecha"].dt.dayofweek
hub["feriado"] = hub["fecha"].map(FERIADOS).fillna("")
hub = hub.sort_values(["fecha", "origen"])
hub.to_csv(PROCESADOS / "hub_dia.csv", index=False, float_format="%.6g")

g = hub.groupby(["fecha", "region_origen"])
reg_dia = g.agg(cargas_salientes=("cargas_salientes", "sum"), cargas_con_diag=("cargas_salientes_con_diag", "sum"),
                hubs=("origen", "size"), hubs_con_ltr=("ltr", "count")).reset_index()
hh = hub.dropna(subset=["ltr"])
cam = hh.groupby(["fecha", "region_origen"]).agg(
    camiones=("camiones", "sum"), cargas_hubs_con_ltr=("cargas_salientes_con_diag", "sum")).reset_index()
reg_dia = reg_dia.merge(cam, on=["fecha", "region_origen"], how="left")
reg_dia["ltr_region"] = reg_dia["cargas_hubs_con_ltr"] / reg_dia["camiones"]
x = hub.dropna(subset=["q2_pond"])
x = x.assign(wq=x["q2_pond"] * x["cargas_salientes"])
q = x.groupby(["fecha", "region_origen"]).agg(wq=("wq", "sum"), w=("cargas_salientes", "sum")).reset_index()
q["q2_pond_region"] = q["wq"] / q["w"].replace(0, np.nan)
reg_dia = reg_dia.merge(q[["fecha", "region_origen", "q2_pond_region"]], on=["fecha", "region_origen"], how="left")
reg_dia["periodo"] = periodo(reg_dia["fecha"]).to_numpy()
reg_dia["dia_semana"] = reg_dia["fecha"].dt.dayofweek
reg_dia["feriado"] = reg_dia["fecha"].map(FERIADOS).fillna("")
reg_dia.to_csv(PROCESADOS / "region_dia.csv", index=False, float_format="%.6g")
r("paneles", "hub_dia: filas / hub-días con cargas salientes > 0", f"{len(hub)} / {(hub.cargas_salientes > 0).mean():.1%}")
r("paneles", "hub_dia: hub-días con LTR faltante (LTR = 0)", int(hub["ltr"].isna().sum()))
r("paneles", "hub_dia: hub-días sin tarifa (sin cargas)", int(hub["q2_pond"].isna().sum()))
r("paneles", "region_dia: filas", len(reg_dia))
r("paneles", "días por periodo", df.drop_duplicates("fecha").assign(p=lambda x: periodo(x["fecha"])).p.value_counts().to_dict())

pd.DataFrame(res).to_csv(TABLAS / "calidad_01_resumen.csv", index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 120, "display.max_rows", 200)
print(pd.DataFrame(res).to_string(index=False))
