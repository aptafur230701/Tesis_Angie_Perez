"""Funciones de medición del mercado spot TL (real o simulado).

Son las mismas del informe_mercado_spot.ipynb (secciones 3, 4, 8 y 9), copiadas para aplicarlas igual al
mercado real y al simulado. No usan nada del simulador del DRL.

Convenciones del informe:
  - Las variables van en logaritmo.
  - Residuo del hub = log(variable) - media del hub (entrenamiento) - patrón semanal global (entrenamiento)
    - nivel reciente de la región (promedio del residuo regional de los 15 días previos, rezago de 1 día, mínimo 8).
  - Memoria de un día = autocorrelación agrupada del residuo estandarizado por serie y periodo,
    con intervalo del 95 % por bootstrap de bloques de 7 días.

Un panel simulado se mide igual que el real si trae las mismas columnas y una columna `periodo`
(por ejemplo "replica"). La referencia (media por hub y patrón semanal) se calcula SIEMPRE con el
entrenamiento real y se pasa con `ref=`; así real y simulado se restan lo mismo.

Panel de hubs: fecha, origen, region_origen, periodo, dow, log_cargas, log_ltr, log_q2.
Panel de lanes: fecha, origin, destination, lane, region, periodo, dow, x_car (log cargas), y (log q2),
                load_availability.
"""
import numpy as np
import pandas as pd

from comun import CARPETA_CSV, HUBS_XLSX, PROCESADOS, cargar_distancias, FIN_ENTRENAMIENTO, FIN_VALIDACION, FIN_EXCLUIDO

PERIODOS = ["entrenamiento", "validacion", "prueba"]
REGIONES = ["NORTHEAST", "SOUTHEAST", "MIDWEST", "SOUTHWEST", "WEST"]
VARS_HUB = {"cargas": "log_cargas", "ltr": "log_ltr", "tarifa": "log_q2"}


# ───────────────────────── Memoria: autocorrelación agrupada ─────────────────────────
def acf_agrupada(Z, lag):
    """Autocorrelación de rezago `lag` de las columnas de Z (días x series), agrupando todas las series."""
    A = Z.values
    x, y = A[:-lag], A[lag:]
    ok = ~np.isnan(x) & ~np.isnan(y)
    x0, y0 = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    return (x0 * y0).sum() / np.sqrt((x0 ** 2).sum() * (y0 ** 2).sum())


def acf_boot(Z, lag, n_boot=1000, bloque=7, seed=0):
    """Igual que acf_agrupada, con intervalo del 95 % que remuestrea bloques de 7 días consecutivos
    (los mismos días para todas las series). Copia de la sección 4 del informe."""
    A = Z.values
    x, y = A[:-lag], A[lag:]
    ok = ~np.isnan(x) & ~np.isnan(y)
    x0, y0 = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    sxy, sxx, syy = (x0 * y0).sum(1), (x0 ** 2).sum(1), (y0 ** 2).sum(1)
    est = sxy.sum() / np.sqrt(sxx.sum() * syy.sum())
    n = len(sxy)
    nb = int(np.ceil(n / bloque))
    rng = np.random.default_rng(seed)
    idx = (rng.integers(0, n - bloque + 1, size=(n_boot, nb))[:, :, None] + np.arange(bloque)).reshape(n_boot, -1)[:, :n]
    bs = sxy[idx].sum(1) / np.sqrt(sxx[idx].sum(1) * syy[idx].sum(1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def estandarizar_por_periodo(M, per_dia):
    """Media 0 y desviación 1 por columna dentro de cada periodo (M: días x series; per_dia: fecha -> periodo)."""
    M = M.copy()
    for p in per_dia.loc[M.index].unique():
        idx = M.index[per_dia.loc[M.index] == p]
        M.loc[idx] = (M.loc[idx] - M.loc[idx].mean()) / M.loc[idx].std()
    return M


# ───────────────────────── Hubs ─────────────────────────
def cargar_panel_hub():
    """Panel real hub-día (datos_procesados/hub_dia.csv) sin los días excluidos, con logaritmos y día de la semana."""
    h = pd.read_csv(PROCESADOS / "hub_dia.csv", parse_dates=["fecha"])
    h = h[h["periodo"] != "excluido"].copy()
    h["dow"] = h["fecha"].dt.dayofweek
    h["log_cargas"] = np.log(h["cargas_salientes"].where(h["cargas_salientes"] > 0))
    h["log_ltr"] = np.log(h["ltr"].where(h["ltr"] > 0))
    h["log_q2"] = np.log(h["q2_pond"])
    return h


def referencia_hub(panel, var):
    """Media del hub y patrón semanal global, fijados SOLO con el entrenamiento real."""
    d = panel.dropna(subset=[var])
    e = d[d["periodo"] == "entrenamiento"]
    mu = e.groupby("origen")[var].mean()
    s_glob = (e[var] - e["origen"].map(mu)).groupby(e["dow"]).mean()
    return {"mu": mu, "s_glob": s_glob}


def residuo_hub(panel, var, ref=None):
    """Residuo de referencia del informe (sección 3). Devuelve una Serie con el índice de `panel`."""
    ref = ref or referencia_hub(panel, var)
    d = panel.dropna(subset=[var])
    sem = d[var] - d["origen"].map(ref["mu"]) - d["dow"].map(ref["s_glob"])
    media_reg = sem.groupby([d["region_origen"], d["fecha"]]).mean().unstack(0)
    lento = media_reg.shift(1).rolling(15, min_periods=8).mean().stack().rename("lento")
    lento.index.names = ["fecha", "region_origen"]
    lento_fila = d[["region_origen", "fecha"]].join(lento, on=["fecha", "region_origen"])["lento"]
    return sem - lento_fila


def matriz_hub(panel, var, ref=None):
    """Días x hubs del residuo de referencia, estandarizado dentro de cada periodo."""
    r = residuo_hub(panel, var, ref)
    M = panel.loc[r.index, ["fecha", "origen"]].assign(r=r).pivot(index="fecha", columns="origen", values="r")
    per_dia = panel.drop_duplicates("fecha").set_index("fecha")["periodo"]
    return estandarizar_por_periodo(M, per_dia), per_dia


def memoria_hub(panel, var, ref=None, lag=1, por_region=False, n_boot=1000):
    """Memoria de `lag` días por periodo (global o por región de origen). Devuelve acf con IC; n_boot=0 solo la estimación."""
    M, per_dia = matriz_hub(panel, var, ref)
    reg = panel.drop_duplicates("origen").set_index("origen")["region_origen"].reindex(M.columns)
    grupos = {r: (reg == r).values for r in REGIONES} if por_region else {"todos": np.ones(M.shape[1], dtype=bool)}
    filas = []
    for g, sel in grupos.items():
        for p in per_dia.loc[M.index].unique():
            Z = M.loc[per_dia.loc[M.index] == p].loc[:, sel]
            if n_boot:
                e, lo, hi = acf_boot(Z, lag, n_boot=n_boot)
            else:
                e, lo, hi = acf_agrupada(Z, lag), np.nan, np.nan
            filas.append({"grupo": g, "hubs": int(sel.sum()), "periodo": p, "rezago": lag, "acf": e, "ic_inf": lo, "ic_sup": hi})
    return pd.DataFrame(filas)


# ───────────────────────── Lanes (sección 9) ─────────────────────────
def cargar_lanes(min_dias_ent=20):
    """Panel real lane-día: lanes con al menos `min_dias_ent` días con cargas en entrenamiento (como en el informe)."""
    usar = ["origin", "destination", "load_availability", "q2"]
    tipos = {"origin": "int16", "destination": "int16", "load_availability": "float32", "q2": "float32"}
    partes = []
    for f in sorted(CARPETA_CSV.glob("*.csv")):
        x = pd.read_csv(f, usecols=usar, dtype=tipos)
        x["fecha"] = pd.Timestamp(f.name.split("_")[3])
        partes.append(x)
    LD = pd.concat(partes, ignore_index=True)
    del partes
    LD = LD[(LD["origin"] != LD["destination"]) & (LD["fecha"] > FIN_EXCLUIDO) & (LD["load_availability"] > 0)].copy()
    LD["periodo"] = np.where(LD["fecha"] <= FIN_ENTRENAMIENTO, "entrenamiento",
                             np.where(LD["fecha"] <= FIN_VALIDACION, "validacion", "prueba"))
    LD["lane"] = LD["origin"].astype("int32") * 256 + LD["destination"].astype("int32")
    LD["dow"] = LD["fecha"].dt.dayofweek
    LD["y"] = np.log(LD["q2"].astype("float64"))
    LD["x_car"] = np.log(LD["load_availability"].astype("float64"))
    dias_ent = LD[LD["periodo"] == "entrenamiento"].groupby("lane").size()
    LL = LD[LD["lane"].isin(dias_ent[dias_ent >= min_dias_ent].index)].reset_index(drop=True)
    reg_hub = pd.read_excel(HUBS_XLSX).set_index("id")["region"]
    LL["region"] = LL["origin"].map(reg_hub)
    return LL


def referencia_lane(LL, col):
    """Media de la lane y patrón semanal, fijados con el entrenamiento real."""
    ent = LL["periodo"] == "entrenamiento"
    mu = LL[ent].groupby("lane")[col].mean()
    x = LL[col] - LL["lane"].map(mu)
    return {"mu": mu, "s": x[ent].groupby(LL.loc[ent, "dow"]).mean()}


def lane_residuo(LL, col, ref=None):
    """Residuo de la lane: quita media y patrón semanal de entrenamiento y el nivel reciente de la región de origen."""
    ref = ref or referencia_lane(LL, col)
    sem = LL[col] - LL["lane"].map(ref["mu"]) - LL["dow"].map(ref["s"])
    media_reg = sem.groupby([LL["region"], LL["fecha"]]).mean().unstack(0)
    lento = media_reg.shift(1).rolling(15, min_periods=8).mean().stack().rename("lento")
    lento.index.names = ["fecha", "region"]
    return sem - pd.DataFrame({"region": LL["region"], "fecha": LL["fecha"]}).join(lento, on=["fecha", "region"])["lento"]


def componente_propio(LL, col):
    """Residuo menos lo común al origen-día, al destino-día y al día; NaN si origen o destino tienen menos de 5 lanes ese día."""
    g_o, g_d = LL.groupby(["fecha", "origin"])[col], LL.groupby(["fecha", "destination"])[col]
    e = LL[col] - g_o.transform("mean") - g_d.transform("mean") + LL.groupby("fecha")[col].transform("mean")
    return e.where(~((g_o.transform("size") < 5) | (g_d.transform("size") < 5)))


def lane_pares(df, claves):
    """Suma de r_i * r_j y número de pares (i, j) de lanes que comparten las claves."""
    g, q = df.groupby(claves)["r"].agg(S="sum", n="size"), df.groupby(claves)["r2"].sum()
    return ((g["S"] ** 2 - q) / 2).sum(), (g["n"] * (g["n"] - 1) / 2).sum()


def lane_componentes(df):
    """Reparte la varianza del residuo entre lo común a todo el país, al origen, al destino y lo propio de la lane.
    `df` trae r, fecha, origin, destination de UN periodo."""
    df = df.dropna(subset=["r"]).copy()
    df["r"] -= df["r"].mean()
    df["r2"] = df["r"] ** 2
    var = df["r2"].mean()
    so, no = lane_pares(df, ["fecha", "origin"])
    sd, nd = lane_pares(df, ["fecha", "destination"])
    st, nt = lane_pares(df, ["fecha"])
    r_o, r_d, r_n = so / no / var, sd / nd / var, (st - so - sd) / (nt - no - nd) / var
    return {"todo el país": r_n, "hub de origen": r_o - r_n, "hub de destino": r_d - r_n,
            "propia de la lane": 1 - r_o - r_d + r_n, "lane-días": len(df)}


def lane_memoria(d, col, n_boot=1000, min_dias=None):
    """Memoria de un día del residuo de las lanes de `d` (estandarizado por lane y periodo), agrupando las lanes.
    Solo entran las lanes con al menos `min_dias` días con cargas en el periodo (por omisión 15 en entrenamiento y 8 en los demás; en ventanas de 7 días hay que bajarlo)."""
    out = {}
    for p in d["periodo"].unique():
        s = d.loc[d["periodo"] == p, ["fecha", "lane", col]].dropna()
        s = s[s.groupby("lane")[col].transform("size") >= (min_dias or (15 if p == "entrenamiento" else 8))]
        z = (s[col] - s.groupby("lane")[col].transform("mean")) / s.groupby("lane")[col].transform("std")
        Z = s.assign(z=z).pivot(index="fecha", columns="lane", values="z")
        out[p] = acf_boot(Z, 1, n_boot=n_boot) if n_boot else (acf_agrupada(Z, 1), np.nan, np.nan)
    return out


def grupos_lane(LL):
    """Tercios de lanes por tamaño (cargas medias por día en entrenamiento) y por distancia, como en el informe."""
    D = cargar_distancias().reindex(index=range(1, 195), columns=range(1, 195)).to_numpy(dtype="float64")
    DP = (D + D.T) / 2
    dist = DP[LL["origin"].to_numpy().astype(int) - 1, LL["destination"].to_numpy().astype(int) - 1]
    tam = LL[LL["periodo"] == "entrenamiento"].groupby("lane")["load_availability"].mean()
    q_tam, cortes_tam = pd.qcut(tam, 3, labels=["pequeñas", "medianas", "grandes"], retbins=True)
    dist_lane = pd.Series(dist, index=LL.index).groupby(LL["lane"]).first()
    q_dist, cortes_dist = pd.qcut(dist_lane, 3, labels=["cortas", "medias", "largas"], retbins=True)
    return {"g_tam": LL["lane"].map(q_tam), "g_dist": LL["lane"].map(q_dist), "g_reg": LL["region"].str.title(),
            "cortes_tam": cortes_tam, "cortes_dist": cortes_dist}
