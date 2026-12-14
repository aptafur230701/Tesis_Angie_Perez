"""Forma de la tarifa de la lane-día: estimación con entrenamiento, referencias reales por periodo y medición para una réplica.

La forma se resume con seis cocientes respecto a q2 en logaritmo, d_k = log(q_k / q2), k = mínimo, q1, q3, p90, máximo, media:
    d_k(lane, t) = m_k(lane) + b_k · r2(lane, t) + sd_k(tamaño) · e_k(lane, t)
  m_k(lane)  nivel de la lane (promedio en entrenamiento)
  r2         desviación del log de q2 respecto al nivel de la lane (lo que mueve a q2 ese día)
  e_k        AR(1) de varianza 1 con memoria phi_k y correlación C entre las seis formas del mismo día
Los b_k recogen que el mínimo y el máximo se mueven menos que q2 (van en sentido contrario a su residuo).

Uso:
  python forma.py estimar      # escribe insumos_generador/forma_*.csv (solo entrenamiento); `ajuste` queda en 0 hasta correr calibrar_forma.py
"""
import sys

import numpy as np
import pandas as pd

from comun import SALIDA, TABLAS, CARPETA_CSV, FIN_EXCLUIDO, FIN_ENTRENAMIENTO, FIN_VALIDACION

INS = SALIDA / "insumos_generador"
COLS = ["min", "q1", "q3", "p90", "max", "mean"]
ETQ = ["mínimo", "q1", "q3", "p90", "máximo", "media"]
TAM = ["pequeñas", "medianas", "grandes"]
P3 = ["entrenamiento", "validacion", "prueba"]


def cargar_real():
    """Lane-días reales con cargas, solo lanes del universo del generador, con las columnas de forma."""
    u = pd.read_csv(INS / "lane_universo.csv").set_index("lane")
    usar = ["origin", "destination", "load_availability", "q2"] + COLS
    partes = []
    for f in sorted(CARPETA_CSV.glob("*.csv")):
        fecha = pd.Timestamp(f.name.split("_")[3])
        if fecha <= FIN_EXCLUIDO:
            continue
        x = pd.read_csv(f, usecols=usar, dtype={c: "float32" for c in usar})
        x = x[(x["origin"] != x["destination"]) & (x["load_availability"] > 0)]
        x["fecha"] = fecha
        partes.append(x)
    D = pd.concat(partes, ignore_index=True)
    D["lane"] = D["origin"].astype("int32") * 256 + D["destination"].astype("int32")
    D = D[D["lane"].isin(u.index)].copy()
    for c in COLS + ["q2"]:
        D = D[D[c] > 0]
    D["periodo"] = np.where(D["fecha"] <= FIN_ENTRENAMIENTO, "entrenamiento", np.where(D["fecha"] <= FIN_VALIDACION, "validacion", "prueba"))
    D["g_tam"] = D["lane"].map(u["g_tam"])
    return D


def con_d(D):
    D = D.copy()
    D["y"] = np.log(D["q2"].astype("float64"))
    for c in COLS:
        D["d_" + c] = np.log(D[c].astype("float64")) - D["y"]
    return D


def _pares_consecutivos(D, cols):
    """Valores de hoy y de ayer (mismo lane, días seguidos) de las columnas `cols`."""
    D = D.sort_values(["lane", "fecha"])
    mis = (D["lane"].to_numpy()[1:] == D["lane"].to_numpy()[:-1]) & (np.diff(D["fecha"].to_numpy().astype("datetime64[D]").astype(int)) == 1)
    X = D[cols].to_numpy()
    return X[1:][mis], X[:-1][mis]


def _acf1(hoy, ayer):
    return float((hoy * ayer).sum() / np.sqrt((hoy ** 2).sum() * (ayer ** 2).sum()))


def medir_forma(D):
    """Métricas de forma de un conjunto de lane-días (una ventana) con columnas lane, fecha, q2, min..mean, g_tam.
    Los residuos se calculan respecto al promedio de cada lane en la misma ventana."""
    D = con_d(D)
    cols = ["y"] + ["d_" + c for c in COLS]
    X = D[cols] - D.groupby("lane")[cols].transform("mean")
    out = {}
    for c, e in zip(COLS, ETQ):
        out[("S1 mediana del cociente respecto a q2 (%)", e)] = float(100 * np.expm1(D["d_" + c].median()))
    for t in (TAM[0], TAM[2]):
        s = D["g_tam"] == t
        out[("S2 mínimo y máximo según el tamaño de la lane (%)", f"mínimo, {t}")] = float(100 * np.expm1(D.loc[s, "d_min"].median()))
        out[("S2 mínimo y máximo según el tamaño de la lane (%)", f"máximo, {t}")] = float(100 * np.expm1(D.loc[s, "d_max"].median()))
    for c, e in zip(COLS, ETQ):
        out[("S3 correlación con el residuo de q2", e)] = float(np.corrcoef(X["y"], X["d_" + c])[0, 1])
    X["disp"] = X["d_q3"] - X["d_q1"]
    out[("S5 desviación de la dispersión log(q3/q1)", "lane-días")] = float(X["disp"].std())
    for nom, c in [("log(q3/q1)", "disp"), ("mínimo", "d_min"), ("máximo", "d_max")]:
        hoy, ayer = _pares_consecutivos(pd.concat([D[["lane", "fecha"]], X[[c]]], axis=1), [c])
        out[("S4 memoria de un día de la forma", nom)] = _acf1(hoy, ayer)
    return out


def estimar():
    D = con_d(cargar_real())
    E = D[D["periodo"] == "entrenamiento"].copy()
    dc = ["d_" + c for c in COLS]
    m = E.groupby("lane")[["y"] + dc].median()           # nivel de la lane = mediana: las formas son asimétricas (cola larga hacia abajo) y con la media la mediana simulada queda corrida
    m["y"] = E.groupby("lane")["y"].mean()                # r2 se mide respecto al promedio de q2 (como en el generador)
    m[dc].rename(columns=dict(zip(dc, COLS))).to_csv(INS / "forma_lane.csv", float_format="%.5g")
    dev = E[dc].to_numpy() - m.loc[E["lane"], dc].to_numpy()
    r2 = E["y"].to_numpy() - m.loc[E["lane"], "y"].to_numpy()
    # coeficiente sobre el residuo de q2: se estima DENTRO de ventanas de 30 días (como se mide en las réplicas); con el residuo respecto al promedio
    # de 78 días el coeficiente sale más bajo porque el nivel lento de la lane pesa más en q2 que en la forma
    ini, bs = FIN_EXCLUIDO + pd.Timedelta(days=1), []
    for a0 in (0, 30):
        W = E[(E["fecha"] >= ini + pd.Timedelta(days=a0)) & (E["fecha"] <= ini + pd.Timedelta(days=a0 + 29))]
        X = W[["y"] + dc] - W.groupby("lane")[["y"] + dc].transform("mean")
        bs.append((X[dc].to_numpy() * X[["y"]].to_numpy()).sum(0) / (X["y"] ** 2).sum())
    b = np.mean(bs, axis=0)
    e = dev - b[None, :] * r2[:, None]
    tam = E["g_tam"].to_numpy()
    sd = pd.DataFrame({t: e[tam == t].std(0) for t in TAM}).T
    sd.columns = COLS
    sd.index.name = "tamano"
    u = e / sd.loc[tam].to_numpy()
    C = np.corrcoef(u, rowvar=False)
    Z = pd.DataFrame(u, columns=COLS)
    Z["lane"], Z["fecha"] = E["lane"].to_numpy(), E["fecha"].to_numpy()
    hoy, ayer = _pares_consecutivos(Z, COLS)
    phi = np.array([_acf1(hoy[:, i], ayer[:, i]) for i in range(len(COLS))])
    pd.DataFrame({"k": COLS, "b": b, "phi": phi, "ajuste": 0.0, "escala": 1.0}).to_csv(INS / "forma_param.csv", index=False, float_format="%.5g")
    sd.to_csv(INS / "forma_sd.csv", float_format="%.5g")
    pd.DataFrame(C, index=COLS, columns=COLS).to_csv(INS / "forma_corr.csv", float_format="%.5g")
    print("b:", dict(zip(COLS, b.round(3))))
    print("phi:", dict(zip(COLS, phi.round(3))))
    print("sd por tamaño:\n", sd.round(3).to_string())
    print("correlación entre formas (residuo):\n", pd.DataFrame(C, index=COLS, columns=COLS).round(2).to_string())
    print("lanes con nivel:", len(m), "| lane-días de entrenamiento:", len(E))


if __name__ == "__main__":
    {"estimar": estimar}[sys.argv[1]]()
