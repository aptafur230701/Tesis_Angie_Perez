"""Insumos del generador de mercado, estimados SOLO con el entrenamiento (15 de junio a 31 de agosto de 2026).

Escribe en insumos_generador/:
  hub.csv              por hub: media y desviación del residuo de cargas, LTR y tarifa (log), región
  dependencia.csv      factor nacional y dependencia por distancia (cargas y tarifa): a + b·exp(-d/L)
y un diagnóstico en tablas/insumos_01_diagnostico.csv. Los objetivos de memoria por región salen de las ventanas (fijar_objetivos_ventanas.py). No usa nada del simulador del DRL.
"""
import numpy as np
import pandas as pd

import metricas as m
from comun import SALIDA, TABLAS, cargar_distancias

OUT = SALIDA / "insumos_generador"
OUT.mkdir(exist_ok=True)
diag = []


def anota(bloque, nombre, valor, informe=np.nan, nota=""):
    diag.append({"bloque": bloque, "cifra": nombre, "estimada": valor, "informe": informe, "nota": nota})


# ───────────── Hubs: nivel, patrón semanal y escala del ruido ─────────────
panel = m.cargar_panel_hub()
ent = panel["periodo"] == "entrenamiento"
hubs = panel.drop_duplicates("origen").set_index("origen")["region_origen"].sort_index()
tabla_hub = pd.DataFrame({"region": hubs})
for k, var in m.VARS_HUB.items():
    ref = m.referencia_hub(panel, var)
    r = m.residuo_hub(panel, var, ref)
    x = panel.loc[r.index, var] - panel.loc[r.index, "origen"].map(ref["mu"])
    tr = ent.loc[r.index]
    tabla_hub[f"mu_{var}"] = ref["mu"]
    tabla_hub[f"sd_res_{var}"] = r[tr].groupby(panel.loc[r.index, "origen"][tr]).std()
    tabla_hub[f"sd_total_{var}"] = x[tr].groupby(panel.loc[r.index, "origen"][tr]).std()   # alrededor de la media del hub, sin quitar patrón ni nivel regional
    if k == "cargas":
        s = ref["s_glob"]
        fac = np.exp(s)
        pf = pd.read_csv(TABLAS / "patron_semanal_02_factores_por_periodo.csv")
        pf = pf[(pf["variable"] == "Cargas salientes") & (pf["periodo"] == "entrenamiento")].set_index("dow")["factor"]
        anota("patrón semanal", "factor del lunes", fac[0], pf[0], "informe: factor por periodo, patron_semanal_02")
        anota("patrón semanal", "factor del domingo", fac[6], pf[6])
tabla_hub.to_csv(OUT / "hub.csv", float_format="%.5g")
anota("hub", "hubs", len(tabla_hub))

# ───────────── Dependencia entre hubs: factor nacional + decaimiento con la distancia ─────────────
D = cargar_distancias().reindex(index=range(1, 195), columns=range(1, 195)).to_numpy(dtype="float64")
DP = (D + D.T) / 2
BAN = [0, 250, 500, 1000, 1500, 2000, np.inf]
ETIQ = ["< 250", "250-500", "500-1.000", "1.000-1.500", "1.500-2.000", "> 2.000"]
esp9 = pd.read_csv(TABLAS / "espacial_09_correlacion_segun_distancia.csv")
dep = []
for k, var, nombre in [("cargas", "log_cargas", "Cargas salientes"), ("tarifa", "log_q2", "Tarifa mediana (q2)")]:
    M, per_dia = m.matriz_hub(panel, var, m.referencia_hub(panel, var))
    Z = np.nan_to_num(M.loc[per_dia.loc[M.index] == "entrenamiento"].values)
    cols = np.array(M.columns, dtype=int)
    C = np.corrcoef(Z, rowvar=False)
    iu = np.triu_indices(len(cols), 1)
    c, d = C[iu], DP[cols[iu[0]] - 1, cols[iu[1]] - 1]
    misma = (hubs.reindex(cols).values[iu[0]] == hubs.reindex(cols).values[iu[1]])
    mejor = None
    for L in np.geomspace(25, 3000, 80):
        kk = np.exp(-d / L)
        a, b = np.linalg.lstsq(np.column_stack([np.ones_like(kk), kk]), c, rcond=None)[0]
        if b < 0:
            a, b = c.mean(), 0.0
        if a < 0:
            a, b = 0.0, (kk @ c) / (kk @ kk)
        sse = ((c - a - b * kk) ** 2).sum()
        if mejor is None or sse < mejor[0]:
            mejor = (sse, a, b, L)
    _, a, b, L = mejor
    ajust = a + b * np.exp(-d / L)
    Sigma = a + b * np.exp(-DP[np.ix_(cols - 1, cols - 1)] / L)
    np.fill_diagonal(Sigma, 1.0)
    dep.append({"variable": k, "a_nacional": a, "b_local": b, "L_millas": L, "pepita": 1 - a - b,
                "autovalor_minimo": np.linalg.eigvalsh(Sigma).min(), "pares": len(c), "R2_pares": 1 - ((c - ajust) ** 2).sum() / ((c - c.mean()) ** 2).sum()})
    banda = pd.cut(d, BAN, labels=ETIQ, right=False)
    for etq in ETIQ:
        for tipo, sel in [("misma región", misma), ("otra región", ~misma)]:
            s = (banda == etq) & sel
            ref_ = esp9[(esp9["variable"] == nombre) & (esp9["periodo"] == "entrenamiento") & (esp9["tramo (millas)"] == etq) & (esp9["pares"] == tipo)]["correlación media"]
            if s.sum() >= 100:
                anota("dependencia", f"{k}: correlación media en {etq}, {tipo} (ajustada)", ajust[s].mean(), float(ref_.iloc[0]), f"observada en los mismos pares: {c[s].mean():.3f}")
    anota("dependencia", f"{k}: correlación media dentro de la región (ajustada)", ajust[misma].mean(), np.nan, f"observada: {c[misma].mean():.3f}")
pd.DataFrame(dep).to_csv(OUT / "dependencia.csv", index=False, float_format="%.5g")

# ───────────── Lanes: elasticidad y modelo de respaldo (solo diagnóstico en tablas/insumos_01_diagnostico.csv) ─────────────
LL = m.cargar_lanes(min_dias_ent=1)
e = LL[LL["periodo"] == "entrenamiento"]
ln = e.groupby("lane").agg(origin=("origin", "first"), destination=("destination", "first"), dias_ent=("fecha", "size"),
                           mu_log_cargas=("x_car", "mean"), mu_log_q2=("y", "mean"))
ln["dist"] = DP[ln["origin"].to_numpy().astype(int) - 1, ln["destination"].to_numpy().astype(int) - 1]
ln["log_dist"] = np.log(ln["dist"])
anota("lanes", "lanes con al menos un día con cargas en entrenamiento", len(ln), 35392, "elasticidad del informe: lanes de entrenamiento")
anota("lanes", "lanes con 20 días o más", int((ln["dias_ent"] >= 20).sum()))


def disenio(df):
    """Intercepto, log de la distancia, efecto de origen y efecto de destino (se omite el hub 1 de cada uno)."""
    X = np.zeros((len(df), 2 + 2 * 193))
    X[:, 0], X[:, 1] = 1.0, df["log_dist"].to_numpy()
    o, dd = df["origin"].to_numpy().astype(int), df["destination"].to_numpy().astype(int)
    X[np.arange(len(df))[o > 1], 2 + o[o > 1] - 2] = 1.0
    X[np.arange(len(df))[dd > 1], 2 + 193 + dd[dd > 1] - 2] = 1.0
    return X


# Elasticidad (sin efecto fijo) y modelo de respaldo con efectos de origen y destino
rng = np.random.default_rng(1)
par = ln.assign(par=np.minimum(ln["origin"], ln["destination"]) * 256 + np.maximum(ln["origin"], ln["destination"]))
fold = pd.Series(rng.integers(0, 5, size=par["par"].nunique()), index=par["par"].unique()).reindex(par["par"]).to_numpy()
coef_filas = []
for var, nombre, ref_el in [("mu_log_q2", "tarifa", -0.2462), ("mu_log_cargas", "cargas", np.nan)]:
    y = ln[var].to_numpy()
    beta0 = np.polyfit(ln["log_dist"], y, 1)[0]
    anota("lanes", f"elasticidad de {nombre} a la distancia (sin efecto fijo)", beta0, ref_el, "informe: espacial_06, entrenamiento" if nombre == "tarifa" else "")
    X = disenio(ln)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    anota("lanes", f"elasticidad de {nombre} con efecto de origen y de destino", coef[1], np.nan)
    coef_filas.append(pd.DataFrame({"variable": nombre, "termino": ["intercepto", "log_dist"] + [f"origen_{i}" for i in range(2, 195)] + [f"destino_{i}" for i in range(2, 195)], "coef": coef}))
    # validación cruzada por pareja de hubs (ida y vuelta juntas), solo lanes con 20 días o más como objetivo
    pred, pred_d = np.zeros(len(ln)), np.zeros(len(ln))
    for f in range(5):
        tr, te = fold != f, fold == f
        cf = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        pred[te] = X[te] @ cf
        b1 = np.polyfit(ln["log_dist"][tr], y[tr], 1)
        pred_d[te] = np.polyval(b1, ln["log_dist"][te])
    ok = ln["dias_ent"].to_numpy() >= 20
    v = y[ok].var()
    anota("lanes", f"{nombre}: R² fuera de muestra del modelo de respaldo (origen + destino + distancia), lanes con 20 días o más", 1 - ((y[ok] - pred[ok]) ** 2).mean() / v)
    anota("lanes", f"{nombre}: R² fuera de muestra solo con la distancia", 1 - ((y[ok] - pred_d[ok]) ** 2).mean() / v)

d = pd.DataFrame(diag)
d.to_csv(TABLAS / "insumos_01_diagnostico.csv", index=False, float_format="%.5g")
pd.set_option("display.width", 250, "display.max_colwidth", 95)
print(d.to_string())
print(pd.DataFrame(dep).to_string())
