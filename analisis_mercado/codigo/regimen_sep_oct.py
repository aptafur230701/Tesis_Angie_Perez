"""Configuración alterna «tipo septiembre-octubre» del generador, para EVALUAR una política ya entrenada con el régimen de entrenamiento (no para entrenar).
Cambia solo lo que el generador permite mover con sus parámetros y que septiembre y octubre sacan del rango de entrenamiento:
  nivel de volumen y de tarifa     (log respecto al promedio del entrenamiento; promedio de las ventanas de septiembre y de octubre)
  memoria de un día del hub en la tarifa, por región, y memoria de la parte propia de la lane en la tarifa
  correlación latente entre hubs, por (misma región o no, banda de distancia), en cargas y en tarifa
El objetivo de cada una es el promedio de septiembre y octubre (tablas/ventanas_01_valores.csv). No cambia ningún archivo del generador ni sus insumos: guarda
sus valores en insumos_generador/regimen_sep_oct.csv y los aplica con `aplicar(g)`. Lo demás (forma de la tarifa, ida y vuelta, elasticidad, desbalance,
reparto de la varianza) queda como en el entrenamiento.
Uso:  python regimen_sep_oct.py ajustar [rondas]     ajusta en lazo cerrado (parte de lo ya escrito)
      python regimen_sep_oct.py replicas <a> <b>     simula las semillas a..b y mide el núcleo -> tablas/regimen_01_replicas.csv
      python regimen_sep_oct.py evaluar              compara con septiembre y octubre -> tablas/regimen_01_sep_oct.csv
En código:  from regimen_sep_oct import aplicar;  g = GeneradorMercado(); aplicar(g)"""
import sys
import time

import numpy as np
import pandas as pd

import fidelidad as f
import metricas as m
from comun import TABLAS
from generador_mercado import GeneradorMercado, INS, sigma_por_bandas

ARCH = INS / "regimen_sep_oct.csv"            # columnas: tipo, clave1, clave2, valor
A_REP, A_EVAL = TABLAS / "regimen_01_replicas.csv", TABLAS / "regimen_01_sep_oct.csv"
PHI_T_MAX, SEMILLAS = 0.90, list(range(3000, 3010))
ETQ = f.ETQ


def objetivos():
    """Promedio de septiembre y octubre de las métricas que se ajustan (tablas/ventanas_01_valores.csv)."""
    R = f.referencias()
    med = lambda met, grupo: float(np.mean([R[(met, grupo)]["validacion"], R[(met, grupo)]["prueba"]]))
    o = {"mem_hub_tarifa": {r: med("3 memoria de un día, tarifa (hub)", r) for r in ("NORTHEAST", "SOUTHEAST", "MIDWEST", "SOUTHWEST", "WEST")},
         "mem_propia_tarifa": med("L memoria de un día por lane, tarifa", "solo el componente propio"), "bandas": {}}
    for k in ("cargas", "tarifa"):
        for (met, grupo) in R:
            if met == f"7 correlación según distancia ({k})":
                misma = grupo.startswith("misma")
                etq = grupo[len("misma región "):] if misma else grupo[len("otra región "):]
                o["bandas"][(k, misma, ETQ.index(etq))] = med(met, grupo)
    return o


def niveles():
    """log(promedio de septiembre u octubre / promedio del entrenamiento) del volumen y de la tarifa, igual que calcular_nivel_episodio.py; se promedian los dos meses."""
    P = m.cargar_panel_hub()
    ini_e, fin_e = pd.Timestamp("2026-06-15"), pd.Timestamp("2026-08-31")
    out = {}
    for nombre, serie in (("cargas", P.groupby("fecha")["cargas_salientes"].sum()), ("tarifa", P.groupby("fecha")["q2_pond"].mean())):
        ent = serie[(serie.index >= ini_e) & (serie.index <= fin_e)].mean()
        v = [np.log(serie[(serie.index >= a) & (serie.index <= a + pd.Timedelta(days=29))].mean() / ent) for a in (pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01"))]
        out[nombre] = float(np.mean(v))
    return out


def leer():
    return pd.read_csv(ARCH) if ARCH.exists() else None


def aplicar(g, nombre_tabla=None):
    """Deja el generador `g` en la configuración tipo septiembre-octubre (lee insumos_generador/regimen_sep_oct.csv)."""
    T = leer() if nombre_tabla is None else nombre_tabla
    if T is None:
        raise FileNotFoundError("falta insumos_generador/regimen_sep_oct.csv: correr `python regimen_sep_oct.py ajustar`")
    n = T[T["tipo"] == "nivel"].set_index("clave1")["valor"]
    g.cambio_nivel = {k: (float(n[k]), float(n[k])) for k in ("cargas", "tarifa")}
    ph = T[T["tipo"] == "phi_hub_tarifa"].set_index("clave1")["valor"].to_dict()
    phi_c = {r: float(g.phi_c_hub[np.where(g.region_hub == r)[0][0]]) for r in ph}
    g.fijar_phi_hub(phi_c, {r: float(v) for r, v in ph.items()})
    p = float(T[T["tipo"] == "phi_propia_tarifa"]["valor"].iloc[0])
    g.phi_propia = {**g.phi_propia, "tarifa": (p, p)}
    base = pd.read_csv(INS / "dependencia_bandas.csv")
    for k in ("cargas", "tarifa"):
        cel = {(bool(r.misma), int(r.banda)): float(r.valor) for r in base[base["variable"] == k].itertuples()}
        for r in T[(T["tipo"] == "banda") & (T["clave1"] == k)].itertuples():
            misma, banda = r.clave2.split("|")
            cel[(misma == "True", int(banda))] = float(r.valor)
        g.fijar_sigma(k, sigma_por_bandas(g.DP_hub, g.misma_hub, cel, g.S_param[k]))
    return g


def ajustar(rondas):
    obj = objetivos()
    g = GeneradorMercado()
    panel = m.cargar_panel_hub()
    REFS = {k: m.referencia_hub(panel, v) for k, v in m.VARS_HUB.items()}
    DP = f._distancias()
    reg = pd.Series(g.region_hub, index=g.hubs)
    T = leer()
    if T is None:                                                  # primer ajuste: niveles, y valores de partida = los del entrenamiento
        niv = niveles()
        base = pd.read_csv(INS / "dependencia_bandas.csv")
        ph = pd.read_csv(INS / "phi_hub.csv").set_index("region")["phi_tarifa"]
        pp = pd.read_csv(INS / "phi_propia.csv").set_index("variable").loc["tarifa"]
        filas = [("nivel", k, "", v) for k, v in niv.items()] + [("phi_hub_tarifa", r, "", float(v)) for r, v in ph.items()] + [("phi_propia_tarifa", "tarifa", "", float((pp["bajo"] + pp["alto"]) / 2))]
        for (k, sm, b) in obj["bandas"]:
            v = base[(base["variable"] == k) & (base["misma"] == sm) & (base["banda"] == b)]["valor"].iloc[0]
            filas.append(("banda", k, f"{sm}|{b}", float(v)))
        T = pd.DataFrame(filas, columns=["tipo", "clave1", "clave2", "valor"])
    aplicar(g, T)
    g.fijar_episodio_tipico()
    phi_t = T[T["tipo"] == "phi_hub_tarifa"].set_index("clave1")["valor"].astype(float)
    cel = {(r.clave1, r.clave2.split("|")[0] == "True", int(r.clave2.split("|")[1])): float(r.valor) for r in T[T["tipo"] == "banda"].itertuples()}

    def guardar():
        U = [r for r in T.itertuples() if r.tipo in ("nivel", "phi_propia_tarifa")]
        out = [(r.tipo, r.clave1, r.clave2, r.valor) for r in U] + [("phi_hub_tarifa", r, "", float(v)) for r, v in phi_t.items()] + [("banda", k, f"{sm}|{b}", float(v)) for (k, sm, b), v in cel.items()]
        pd.DataFrame(out, columns=["tipo", "clave1", "clave2", "valor"]).to_csv(ARCH, index=False, float_format="%.5f")

    def medir(semillas):
        mem, acum = [], {c: [] for c in obj["bandas"]}
        for s in semillas:
            H = g.simular(s, con_lanes=False)["hubs"]
            q = m.memoria_hub(H, m.VARS_HUB["tarifa"], REFS["tarifa"], por_region=True, n_boot=0)
            mem.append(q[q["periodo"] == "replica"].set_index("grupo")["acf"])
            for k, var_ in (("cargas", "log_cargas"), ("tarifa", "log_q2")):
                M, pdia = m.matriz_hub(H, var_, REFS[k])
                Z = np.nan_to_num(M.loc[pdia.loc[M.index] == "replica"].values)
                cols = np.array(M.columns, dtype=int)
                C = np.corrcoef(Z, rowvar=False)
                iu = np.triu_indices(len(cols), 1)
                c, dd = C[iu], DP[cols[iu[0]] - 1, cols[iu[1]] - 1]
                rg = reg.reindex(cols).values
                same = rg[iu[0]] == rg[iu[1]]
                bb = np.digitize(dd, [250, 500, 1000, 1500, 2000])
                for (kk, sm, b) in obj["bandas"]:
                    if kk == k:
                        acum[(kk, sm, b)].append(np.nanmean(c[(same == sm) & (bb == b)]))
        return pd.concat(mem, axis=1).median(axis=1), {c: float(np.mean(v)) for c, v in acum.items()}

    for r in range(rondas):
        t0 = time.time()
        mem, band = medir(SEMILLAS)
        eo = pd.Series(obj["mem_hub_tarifa"]) - mem.reindex(list(obj["mem_hub_tarifa"]))
        eb = {c: band[c] - obj["bandas"][c] for c in band}
        print(f"ronda {r}: error memoria tarifa del hub (máx) {eo.abs().max():.3f} | error correlación entre hubs, máx {max(abs(x) for x in eb.values()):.3f}, medio {np.mean([abs(x) for x in eb.values()]):.3f} ({time.time() - t0:.0f} s)", flush=True)
        phi_t = (phi_t + eo.reindex(phi_t.index)).clip(0.05, PHI_T_MAX)
        g.fijar_phi_hub({r_: float(g.phi_c_hub[np.where(g.region_hub == r_)[0][0]]) for r_ in phi_t.index}, phi_t.to_dict())
        for c in cel:
            o_, md = obj["bandas"][c], band[c]
            cel[c] = float(np.clip(cel[c] * (o_ / md) ** 0.8, 0.0, 0.97)) if (o_ > 0.03 and md > 0.03) else float(np.clip(cel[c] + 0.8 * (o_ - md), 0.0, 0.97))
        for k in ("cargas", "tarifa"):
            g.fijar_sigma(k, sigma_por_bandas(g.DP_hub, g.misma_hub, {(sm, b): v for (kk, sm, b), v in cel.items() if kk == k}, g.S_param[k]))
        guardar()
    # memoria propia de la lane en la tarifa (extremos iguales: en la configuración alterna no se sortea)
    refT = {"mu": pd.Series(g.mu_t, index=g.lane), "s": pd.Series(g.s_t)}
    p = float(T[T["tipo"] == "phi_propia_tarifa"]["valor"].iloc[0])
    for ronda in range(4):
        g.phi_propia = {**g.phi_propia, "tarifa": (p, p)}
        med = []
        for s in SEMILLAS[:3]:
            L = g.simular(s)["lanes"]
            L["r_tar"] = m.lane_residuo(L, "y", refT)
            L["e_tar"] = m.componente_propio(L, "r_tar")
            med.append(m.lane_memoria(L[L["periodo"] == "replica"], "e_tar", n_boot=0)["replica"][0])
        err = obj["mem_propia_tarifa"] - float(np.median(med))
        print(f"memoria propia de la lane en tarifa, ronda {ronda}: phi {p:.3f}, error {err:+.3f}", flush=True)
        if abs(err) < 0.01:
            break
        p = float(np.clip(p + err, 0.05, 0.98))
    T = T[T["tipo"] != "phi_propia_tarifa"]
    T = pd.concat([T, pd.DataFrame([("phi_propia_tarifa", "tarifa", "", p)], columns=T.columns)])
    guardar()
    print(leer().to_string())


def replicas(a, b):
    g = aplicar(GeneradorMercado())
    ctx = f.contexto(GeneradorMercado(), m.cargar_panel_hub())
    filas = pd.read_csv(A_REP).to_dict("records") if A_REP.exists() else []
    hechas = {r["semilla"] for r in filas}
    t_ini = time.time()
    for s in range(a, b + 1):
        if s in hechas or time.time() - t_ini > 150:
            continue
        med = f.medir_replica(g.simular(s), ctx)
        filas += [{"semilla": s, "métrica": k[0], "grupo": k[1], "valor": v} for k, v in med.items()]
        pd.DataFrame(filas).to_csv(A_REP, index=False, float_format="%.6g")
    print(f"{len({r['semilla'] for r in filas})} semillas hechas")


def evaluar():
    """Regla: la mediana de las réplicas cae entre el menor y el mayor de los valores de septiembre y octubre, con la tolerancia de siempre (1 % de la magnitud + 0,003).
    Es un ajuste dentro de la muestra (la configuración se fijó con esos meses), así que mide si el ajuste cumplió, no si predice."""
    R = f.referencias()
    nuc = pd.read_csv(TABLAS / "fidelidad_01.csv")[["métrica", "grupo"]].values.tolist()
    alt, base = pd.read_csv(A_REP), pd.read_csv(TABLAS / "fidelidad_01_replicas.csv")
    filas = []
    for met, grupo in nuc:
        ref = R[(met, grupo)]
        s, o = ref["validacion"], ref["prueba"]
        ent = np.array([x for k, x in ref.items() if k.startswith("entrenamiento_")])
        tol = 0.01 * max(abs(s), abs(o)) + 0.003
        lo, hi = min(s, o) - tol, max(s, o) + tol
        fila = {"métrica": met, "grupo": grupo, "entrenamiento_min": ent.min(), "entrenamiento_max": ent.max(), "septiembre": s, "octubre": o}
        for nombre, D in (("base", base), ("alterna", alt)):
            v = D[(D["métrica"] == met) & (D["grupo"] == grupo)]["valor"]
            fila[f"{nombre}_mediana"] = float(v.median())
            fila[f"{nombre}_pasa"] = bool(lo <= v.median() <= hi)
        filas.append(fila)
    T = pd.DataFrame(filas)
    T.to_csv(A_EVAL, index=False, float_format="%.4g")
    print(f"réplicas: base {base['semilla'].nunique()}, alterna {alt['semilla'].nunique()}")
    print(f"coinciden con septiembre-octubre (regla de arriba): base {int(T['base_pasa'].sum())} de {len(T)}, alterna {int(T['alterna_pasa'].sum())} de {len(T)}")
    print(T[~T["alterna_pasa"]][["métrica", "grupo", "septiembre", "octubre", "base_mediana", "alterna_mediana"]].round(3).to_string())


if __name__ == "__main__":
    modo = sys.argv[1]
    if modo == "ajustar":
        ajustar(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif modo == "replicas":
        replicas(int(sys.argv[2]), int(sys.argv[3]))
    elif modo == "evaluar":
        evaluar()
