"""Medición de fidelidad del generador: métricas por réplica, referencias reales y reglas A y B (ver metricas_fidelidad.md).
Las medidas usan metricas.py con la referencia (media y patrón semanal) del entrenamiento REAL. Las referencias reales son las 7 ventanas de 30 días del
entrenamiento, más septiembre y octubre solo para informar (ventanas_referencia.py)."""
import numpy as np
import pandas as pd

import metricas as m
from comun import TABLAS, cargar_distancias
from generador_mercado import INS

BANDAS = [0, 250, 500, 1000, 1500, 2000, np.inf]
ETQ = ["< 250", "250-500", "500-1.000", "1.000-1.500", "1.500-2.000", "> 2.000"]
TAM = ["pequeñas", "medianas", "grandes"]
REG_T = ["Northeast", "Midwest", "Southeast", "Southwest", "West"]


def _distancias():
    D = cargar_distancias().reindex(index=range(1, 195), columns=range(1, 195)).to_numpy(dtype="float64")
    return (D + D.T) / 2


def contexto(g, panel_real):
    """Objetos que no cambian entre réplicas."""
    u = pd.read_csv(INS / "lane_universo.csv").set_index("lane")
    hr = panel_real[panel_real["periodo"] == "entrenamiento"].groupby("origen")[["cargas_salientes", "cargas_entrantes"]].sum()
    return {"DP": _distancias(), "refs_hub": {k: m.referencia_hub(panel_real, v) for k, v in m.VARS_HUB.items()},
            "ref_lane": {"cargas": {"mu": pd.Series(g.mu_c, index=g.lane), "s": pd.Series(g.s_c)},
                         "tarifa": {"mu": pd.Series(g.mu_t, index=g.lane), "s": pd.Series(g.s_t)}},
            "tam_lane": u["g_tam"], "idx_real": (hr["cargas_salientes"] - hr["cargas_entrantes"]) / (hr["cargas_salientes"] + hr["cargas_entrantes"]),
            "cargas_hub_real": panel_real[panel_real["periodo"] == "entrenamiento"].groupby("origen")["cargas_salientes"].mean()}


def _pendiente(d, col):
    t = (d["fecha"] - d["fecha"].min()).dt.days.to_numpy(float)
    X = np.column_stack([np.ones(len(d)), t] + [(d["dow"].to_numpy() == k).astype(float) for k in range(1, 7)])
    return 100 * np.expm1(30 * np.linalg.lstsq(X, np.log(d[col].to_numpy()), rcond=None)[0][1])


def medir_replica(sim, ctx, min_dias_lane=None):
    """Devuelve {(métrica, grupo): valor} para una réplica (salida de GeneradorMercado.simular).
    `min_dias_lane`: días mínimos con cargas para que una lane entre en la memoria por lane (por omisión 8; en ventanas de 7 días se usa 4)."""
    H, L, DP, out = sim["hubs"], sim["lanes"], ctx["DP"], {}
    Hr = H[H["periodo"] == "replica"]
    nombre = {"cargas": "cargas", "tarifa": "tarifa", "ltr": "LTR"}
    # 1 a 4: memoria por hub
    for k, var in m.VARS_HUB.items():
        for lag in ((1, 2, 3) if k == "cargas" else (1,)):
            r = m.memoria_hub(H, var, ctx["refs_hub"][k], lag=lag, n_boot=0)
            idm = {("cargas", 1): "1 memoria de un día, cargas (hub)", ("cargas", 2): "2 autocorrelación de cargas a 2 días",
                   ("cargas", 3): "2 autocorrelación de cargas a 3 días", ("tarifa", 1): "3 memoria de un día, tarifa (hub)",
                   ("ltr", 1): "4 memoria de un día, LTR (hub)"}[(k, lag)]
            out[(idm, "global")] = float(r[r["periodo"] == "replica"]["acf"].iloc[0])
        if k != "ltr":
            r = m.memoria_hub(H, var, ctx["refs_hub"][k], lag=1, por_region=True, n_boot=0)
            for _, f in r[r["periodo"] == "replica"].iterrows():
                out[(f"{'1 memoria de un día, cargas (hub)' if k == 'cargas' else '3 memoria de un día, tarifa (hub)'}", f["grupo"])] = float(f["acf"])
    # 5: factores semanales de las cargas (media geométrica por hub)
    d = Hr.dropna(subset=["log_cargas"])
    f = np.exp((d["log_cargas"] - d.groupby("origen")["log_cargas"].transform("mean")).groupby(d["dow"]).mean())
    out[("5 factor semanal de las cargas", "lunes")], out[("5 factor semanal de las cargas", "domingo")] = float(f[0]), float(f[6])
    # 6 y 7: correlación entre hubs (misma región) y según la distancia
    for k, var in [("cargas", "log_cargas"), ("tarifa", "log_q2")]:
        M, pdia = m.matriz_hub(H, var, ctx["refs_hub"][k])
        Z = np.nan_to_num(M.loc[pdia.loc[M.index] == "replica"].values)
        cols = np.array(M.columns, dtype=int)
        C = np.corrcoef(Z, rowvar=False)
        iu = np.triu_indices(len(cols), 1)
        c, dd = C[iu], DP[cols[iu[0]] - 1, cols[iu[1]] - 1]
        reg = Hr.drop_duplicates("origen").set_index("origen")["region_origen"].reindex(cols).values
        misma = reg[iu[0]] == reg[iu[1]]
        out[("6 correlación media dentro de la región", k)] = float(c[misma].mean())
        banda = pd.cut(dd, BANDAS, labels=ETQ, right=False)
        for etq in ETQ:
            for tipo, sel in [("misma región", misma), ("otra región", ~misma)]:
                s = (banda == etq) & sel
                if s.sum() >= 100:
                    out[(f"7 correlación según distancia ({k})", f"{tipo} {etq}")] = float(c[s].mean())
    # 12: tamaño por hub frente al real
    hr = Hr.groupby("origen")["cargas_salientes"].mean()
    rr = ctx["cargas_hub_real"]
    out[("12 correlación del log de cargas medias por hub con el real", "hubs")] = float(np.corrcoef(np.log(hr.reindex(rr.index).clip(lower=1)), np.log(rr.clip(lower=1)))[0, 1])
    # 11: pendiente dentro de la ventana
    tot = Hr.groupby("fecha").agg(c=("cargas_salientes", "sum"), q=("q2_pond", "mean")).reset_index()
    tot["dow"] = tot["fecha"].dt.dayofweek
    out[("11 pendiente por 30 días (%)", "volumen")], out[("11 pendiente por 30 días (%)", "tarifa")] = _pendiente(tot, "c"), _pendiente(tot, "q")

    # ── lanes ──
    R = L[L["periodo"] == "replica"]
    # 8: elasticidad de la tarifa a la distancia
    gl = R.groupby("lane").agg(y=("y", "mean"), o=("origin", "first"), d=("destination", "first"))
    out[("8 elasticidad de la tarifa a la distancia", "entre lanes")] = float(np.polyfit(np.log(DP[gl["o"].to_numpy() - 1, gl["d"].to_numpy() - 1]), gl["y"], 1)[0])
    # 9: estabilidad del desbalance frente al entrenamiento real
    s_ = np.bincount(R["origin"] - 1, weights=R["load_availability"], minlength=194)
    l_ = np.bincount(R["destination"] - 1, weights=R["load_availability"], minlength=194)
    idx = pd.Series((s_ - l_) / (s_ + l_), index=range(1, 195)).reindex(ctx["idx_real"].index)
    out[("9 desbalance: Spearman con el entrenamiento real", "hubs")] = float(idx.rank().corr(ctx["idx_real"].rank()))
    # 10: ida y vuelta
    a = R[R["origin"] < R["destination"]][["fecha", "origin", "destination", "q2"]].rename(columns={"q2": "qij"})
    b = R[R["origin"] > R["destination"]][["fecha", "origin", "destination", "q2"]].rename(columns={"origin": "destination", "destination": "origin", "q2": "qji"})
    P = a.merge(b, on=["fecha", "origin", "destination"])
    asim = np.log(P["qij"]) - np.log(P["qji"])
    par = P["origin"] * 256 + P["destination"]
    out[("10 ida y vuelta: cociente mediano", "pareja-días")] = float(np.exp(asim.abs()).median())
    out[("10 ida y vuelta: % de la varianza que explica la pareja", "pareja-días")] = float(100 * (1 - (asim - asim.groupby(par).transform("mean")).var() / asim.var()))

    # nivel lane: residuos, memoria, varianza, presencia y escala
    Lc = L.copy()
    Lc["r_car"] = m.lane_residuo(Lc, "x_car", ctx["ref_lane"]["cargas"])
    Lc["r_tar"] = m.lane_residuo(Lc, "y", ctx["ref_lane"]["tarifa"])
    Lc["e_car"], Lc["e_tar"] = m.componente_propio(Lc, "r_car"), m.componente_propio(Lc, "r_tar")
    Lc["g_tam"] = Lc["lane"].map(ctx["tam_lane"])
    Lc["g_reg"] = Lc["region"].str.title()
    Rc = Lc[Lc["periodo"] == "replica"]
    for k, col, ecol, nom in [("cargas", "r_car", "e_car", "Cargas"), ("tarifa", "r_tar", "e_tar", "Tarifa")]:
        consultas = [("todas las lanes", Rc, col), ("solo el componente propio", Rc, ecol)]
        consultas += [(t, Rc[Rc["g_tam"] == t], col) for t in TAM] + [(r, Rc[Rc["g_reg"] == r], col) for r in REG_T]
        for grupo, d_, c_ in consultas:
            out[(f"L memoria de un día por lane, {k}", grupo)] = float(m.lane_memoria(d_, c_, n_boot=0, min_dias=min_dias_lane)["replica"][0])
        comp = m.lane_componentes(pd.DataFrame({"r": Rc[col], "fecha": Rc["fecha"], "origin": Rc["origin"], "destination": Rc["destination"]}))
        for parte in ["todo el país", "hub de origen", "hub de destino", "propia de la lane"]:
            out[(f"L reparto de la varianza de la lane, {k}", parte)] = float(100 * comp[parte])
        for t in TAM:
            out[(f"L desviación del residuo de la lane, {k}", t)] = float(Rc.loc[Rc["g_tam"] == t, col].std())
    # presencia
    fechas = sorted(Rc["fecha"].unique())
    lanes = ctx["tam_lane"].index
    A = np.zeros((len(fechas), len(lanes)), dtype=np.int8)
    A[pd.DatetimeIndex(fechas).get_indexer(Rc["fecha"]), lanes.get_indexer(Rc["lane"])] = 1
    for t in TAM + ["todas"]:
        cols = np.arange(len(lanes)) if t == "todas" else np.flatnonzero((ctx["tam_lane"] == t).to_numpy())
        M_ = A[:, cols]
        hoy, ayer = M_[1:], M_[:-1]
        out[("L presencia: con cargas hoy si tuvo ayer (%)", t)] = float(100 * hoy[ayer == 1].mean())
        out[("L presencia: con cargas hoy si no tuvo ayer (%)", t)] = float(100 * hoy[ayer == 0].mean())
    dw = pd.Series(100 * A.mean(axis=1), index=pd.DatetimeIndex(fechas)).groupby(lambda f: f.dayofweek).mean()
    for i, n in enumerate(["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]):
        out[("L presencia: % de lanes con cargas por día de la semana", n)] = float(dw[i])
    # forma de la tarifa (forma.py): cociente de los cuantiles respecto a q2, ligazón con el residuo de q2 y memoria
    if "q1" in R.columns:
        import forma as fm
        Rf = R.copy()
        Rf["g_tam"] = Rf["lane"].map(ctx["tam_lane"])
        out.update(fm.medir_forma(Rf))
    return out


# ───────────────────────── Referencias reales y reglas ─────────────────────────
# Núcleo de la prueba: 34 métricas, elegidas por los ítems «no puede faltar» de la sección 11 del informe (y no por cuáles pasan). Cada ítem queda con pocas métricas
# que lo representan; el resto se sigue midiendo (tablas/ventanas_*) pero no se puntúa ni se reporta.
# Regla A: la mediana de las réplicas cae dentro del rango de las 7 ventanas de entrenamiento. Regla B (solo «AB»): el intervalo 5-95 % de las réplicas se traslapa con ese rango.
REGLAS = {
    **{m_: "AB" for m_ in ["1 memoria de un día, cargas (hub)", "3 memoria de un día, tarifa (hub)",
                           "L memoria de un día por lane, cargas", "L memoria de un día por lane, tarifa", "L reparto de la varianza de la lane, cargas",
                           "L reparto de la varianza de la lane, tarifa", "L presencia: con cargas hoy si tuvo ayer (%)", "L presencia: con cargas hoy si no tuvo ayer (%)",
                           "L presencia: % de lanes con cargas por día de la semana", "S1 mediana del cociente respecto a q2 (%)", "S3 correlación con el residuo de q2"]},
    **{m_: "A" for m_ in ["2 autocorrelación de cargas a 2 días", "2 autocorrelación de cargas a 3 días", "5 factor semanal de las cargas",
                          "7 correlación según distancia (cargas)", "7 correlación según distancia (tarifa)", "8 elasticidad de la tarifa a la distancia",
                          "9 desbalance: Spearman con el entrenamiento real", "10 ida y vuelta: cociente mediano", "10 ida y vuelta: % de la varianza que explica la pareja"]},
}
# Grupos que se puntúan de cada métrica (None = todos)
NUCLEO = {
    "1 memoria de un día, cargas (hub)": ["global"], "2 autocorrelación de cargas a 2 días": ["global"], "2 autocorrelación de cargas a 3 días": ["global"],
    "3 memoria de un día, tarifa (hub)": ["global"], "5 factor semanal de las cargas": ["lunes", "domingo"],
    "7 correlación según distancia (cargas)": ["misma región < 250", "otra región 500-1.000", "otra región > 2.000"],
    "7 correlación según distancia (tarifa)": ["misma región < 250", "otra región 500-1.000", "otra región > 2.000"],
    "8 elasticidad de la tarifa a la distancia": None, "9 desbalance: Spearman con el entrenamiento real": None,
    "10 ida y vuelta: cociente mediano": None, "10 ida y vuelta: % de la varianza que explica la pareja": None,
    "L memoria de un día por lane, cargas": ["todas las lanes", "solo el componente propio"],
    "L memoria de un día por lane, tarifa": ["todas las lanes", "solo el componente propio"],
    "L reparto de la varianza de la lane, cargas": ["propia de la lane"], "L reparto de la varianza de la lane, tarifa": ["propia de la lane"],
    "L presencia: con cargas hoy si tuvo ayer (%)": ["todas"], "L presencia: con cargas hoy si no tuvo ayer (%)": ["todas"],
    "L presencia: % de lanes con cargas por día de la semana": ["lunes", "domingo"],
    "S1 mediana del cociente respecto a q2 (%)": None, "S3 correlación con el residuo de q2": ["mínimo", "máximo"],
}


def referencias():
    """{(métrica, grupo): {ventana: valor}} con las 9 ventanas de tablas/ventanas_01_valores.csv: «entrenamiento_1» … «entrenamiento_7», «validacion» (septiembre) y
    «prueba» (octubre), todas medidas con la misma función que las réplicas."""
    V = pd.read_csv(TABLAS / "ventanas_01_valores.csv")
    return {(met, grupo): dict(zip(d["ventana"], d["valor"])) for (met, grupo), d in V.groupby(["métrica", "grupo"], sort=False)}


def evaluar(rep, R, reglas=REGLAS):
    """rep: DataFrame largo (semilla, métrica, grupo, valor); R: salida de `referencias`. Solo evalúa las métricas del núcleo (NUCLEO). Aplica A y B contra las 7 ventanas de entrenamiento.
    Septiembre y octubre solo se informan (val_sep, val_oct, y si caen dentro del 5-95 % de las réplicas), junto con la dispersión entre ventanas y entre réplicas."""
    en_nucleo = [m_ in NUCLEO and (NUCLEO[m_] is None or g_ in NUCLEO[m_]) for m_, g_ in zip(rep["métrica"], rep["grupo"])]
    rep = rep[en_nucleo]
    filas = []
    for (met, grupo), d in rep.groupby(["métrica", "grupo"], sort=False):
        v = d["valor"].to_numpy()
        med, p5, p95 = np.median(v), *np.percentile(v, [5, 95])
        regla = reglas.get(met, "V")
        fila = {"métrica": met, "grupo": grupo, "regla": regla, "réplicas": len(v), "mediana": med, "p5": p5, "p95": p95}
        ref = R.get((met, grupo), {})
        for nom, per in (("sep", "validacion"), ("oct", "prueba")):
            if per in ref:
                fila[f"val_{nom}"] = ref[per]
                fila[f"val_{nom}_dentro"] = bool(p5 <= ref[per] <= p95)
        vent = np.array([x for k, x in ref.items() if k.startswith("entrenamiento_")])
        if len(vent) > 2:
            fila["sd_ventanas"], fila["sd_replicas"] = float(vent.std(ddof=1)), float(np.std(v, ddof=1))
            fila.update({"real_min": vent.min(), "real_max": vent.max(), "real_ent": vent.mean(), "real_sep": ref.get("validacion", np.nan), "real_oct": ref.get("prueba", np.nan)})
            if regla != "V":
                # Tolerancia: 1 % de la magnitud más 0,003. Sin ella, cuando el valor de las ventanas es casi un solo número (el generador se fija en su media) la regla A
                # se decide por una diferencia de 0,01.
                tol = 0.01 * np.abs(vent).max() + 0.003
                A = vent.min() - tol <= med <= vent.max() + tol
                B = not (p95 < vent.min() - tol or p5 > vent.max() + tol) if regla == "AB" else np.nan
                Be = bool(((vent >= p5) & (vent <= p95)).any()) if regla == "AB" else np.nan          # versión estricta: alguna ventana dentro del intervalo
                fila.update({"A": A, "B": B, "B_estricta": Be, "pasa": bool(A and (B if regla == "AB" else True)),
                             "pasa_estricta": bool((vent.min() <= med <= vent.max()) and (Be if regla == "AB" else True))})
        filas.append(fila)
    return pd.DataFrame(filas)
