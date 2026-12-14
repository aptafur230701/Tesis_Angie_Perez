"""Fija el generador para que lo MEDIDO con metricas.py llegue al objetivo (en el informe se dice «fijar el valor»). Parte de lo ya escrito en insumos_generador/.
Usa semillas 1000 en adelante (la comprobación de fidelidad usa 1 a 20) y un episodio típico (memoria propia y nivel en el centro del sorteo; `lanes` usa los extremos de la memoria).
Modos (uso: python calibrar_generador.py <modo> [rondas]):
  sd      escala del componente de origen de cada hub: la desviación del residuo simulado de cada hub (cargas y tarifa) iguala la de las ventanas de
          entrenamiento (hub_sd_ventanas.csv). Escribe hub_escala.csv.
  hubs    una ronda de `sd` y luego la memoria `phi` por región: la memoria medida por región iguala la media de las ventanas (memoria_objetivo.csv). Escribe phi_hub.csv y hub_escala.csv.
  lanes   memoria de la parte propia de la lane en los dos extremos del sorteo (u = 0 y u = 1): iguala la media ± √3 desviaciones de las ventanas
          (memoria_lane_ventanas.csv). Escribe phi_propia.csv."""
import sys

import numpy as np
import pandas as pd

import metricas as m
from generador_mercado import GeneradorMercado, INS

modo = sys.argv[1]
rondas = int(sys.argv[2]) if len(sys.argv) > 2 else None
SEMILLAS = list(range(1000, 1016))
SD_PISO = 0.01          # piso de la desviación del componente de origen de un hub
PHI_T_MAX = 0.90        # con más memoria el hub de tarifa de Northeast deja de subir (su componente de origen es pequeño) y la medida baja
real = m.cargar_panel_hub()
REFS = {k: m.referencia_hub(real, v) for k, v in m.VARS_HUB.items()}
HUBW = pd.read_csv(INS / "hub_sd_ventanas.csv").set_index("origen")
g = GeneradorMercado()
g.fijar_episodio_tipico()
SD_REAL = {"cargas": HUBW["sd_res_log_cargas"].reindex(g.hubs).to_numpy(), "tarifa": HUBW["sd_res_log_q2"].reindex(g.hubs).to_numpy()}


def medir_hubs(semillas):
    """Simula y devuelve la desviación del residuo por hub y la memoria por región (medianas/promedios entre réplicas)."""
    var_h, mem = {"cargas": [], "tarifa": []}, {"cargas": [], "tarifa": []}
    for s in semillas:
        H = g.simular(s, con_lanes=False)["hubs"]
        for k in var_h:
            r = m.residuo_hub(H, m.VARS_HUB[k], REFS[k])
            rep = (H.loc[r.index, "periodo"] == "replica")
            var_h[k].append((r[rep] ** 2).groupby(H.loc[r.index, "origen"][rep]).mean().reindex(g.hubs))
            q = m.memoria_hub(H, m.VARS_HUB[k], REFS[k], por_region=True, n_boot=0)
            mem[k].append(q[q["periodo"] == "replica"].set_index("grupo")["acf"])
    return ({k: np.sqrt(pd.concat(v, axis=1).mean(axis=1).to_numpy()) for k, v in var_h.items()}, {k: pd.concat(v, axis=1).median(axis=1) for k, v in mem.items()})


def ajusta_sd(rondas):
    for r in range(rondas):
        sd_sim, _ = medir_hubs(SEMILLAS[:12])
        print(f"   escala por hub, ronda {r}: error relativo mediano {({k: round(float(np.nanmedian(np.abs(SD_REAL[k] - sd_sim[k]) / SD_REAL[k])), 4) for k in sd_sim})}", flush=True)
        for k in sd_sim:
            o = g.sd_origen_hub[k]
            nuevo = np.sqrt(np.maximum(o ** 2 + (SD_REAL[k] ** 2 - sd_sim[k] ** 2), SD_PISO ** 2))
            g.fijar_sd_origen(k, np.where(np.isfinite(nuevo), nuevo, o))     # los hubs sin lanes en el universo se dejan como están
    pd.DataFrame({"origen": g.hubs, "sd_origen_cargas": g.sd_origen_hub["cargas"], "sd_origen_tarifa": g.sd_origen_hub["tarifa"]}).to_csv(INS / "hub_escala.csv", index=False, float_format="%.5g")


def ajusta_phi(rondas):
    obj = pd.read_csv(INS / "memoria_objetivo.csv").assign(region=lambda d: d["region"].str.upper()).set_index("region")
    phi_c, phi_t = (pd.Series(a, index=g.region_hub).groupby(level=0).first() for a in (g.phi_c_hub, g.phi_t_hub))
    for r in range(rondas):
        _, med = medir_hubs(SEMILLAS)
        err_c, err_t = obj["memoria_cargas"] - med["cargas"], obj["memoria_tarifa"] - med["tarifa"]
        print(f"   memoria por región, ronda {r}: error máximo cargas {err_c.abs().max():.3f}, tarifa {err_t.abs().max():.3f}", flush=True)
        if max(err_c.abs().max(), err_t.abs().max()) < 0.01:
            break
        phi_c = (phi_c + err_c).clip(0.05, 0.98)
        phi_t = (phi_t + err_t).clip(0.05, PHI_T_MAX)
        g.fijar_phi_hub(phi_c.to_dict(), phi_t.to_dict())
    pd.DataFrame({"region": phi_c.index, "phi_cargas": phi_c.to_numpy(), "phi_tarifa": phi_t.to_numpy()}).to_csv(INS / "phi_hub.csv", index=False, float_format="%.4f")
    print(pd.DataFrame({"objetivo_cargas": obj["memoria_cargas"], "medida": med["cargas"], "phi_cargas": phi_c, "objetivo_tarifa": obj["memoria_tarifa"], "medida_t": med["tarifa"], "phi_tarifa": phi_t}).round(3).to_string(), flush=True)


def ajusta_propia(rondas=4):
    mw = pd.read_csv(INS / "memoria_lane_ventanas.csv").set_index("variable")
    ref = {"cargas": {"mu": pd.Series(g.mu_c, index=g.lane), "s": pd.Series(g.s_c)}, "tarifa": {"mu": pd.Series(g.mu_t, index=g.lane), "s": pd.Series(g.s_t)}}
    phi = {k: list(v) for k, v in g.phi_propia.items()}
    for j, (u, col) in enumerate([(0.0, "desde"), (1.0, "hasta")]):          # índice 0: extremo bajo; 1: extremo alto
        g.fijar_episodio_tipico(u)
        obj = {k: float(mw.loc[k, col]) for k in phi}
        for ronda in range(rondas):
            g.phi_propia = {k: tuple(v) for k, v in phi.items()}
            med = {"cargas": [], "tarifa": []}
            for s in SEMILLAS[:3]:
                L = g.simular(s)["lanes"]
                L["r_car"], L["r_tar"] = m.lane_residuo(L, "x_car", ref["cargas"]), m.lane_residuo(L, "y", ref["tarifa"])
                L["e_car"], L["e_tar"] = m.componente_propio(L, "r_car"), m.componente_propio(L, "r_tar")
                R = L[L["periodo"] == "replica"]
                med["cargas"].append(m.lane_memoria(R, "e_car", n_boot=0)["replica"][0])
                med["tarifa"].append(m.lane_memoria(R, "e_tar", n_boot=0)["replica"][0])
            err = {k: obj[k] - float(np.median(v)) for k, v in med.items()}
            print(f"extremo {'alto' if j else 'bajo'}, ronda {ronda}: phi propia {({k: round(v[j], 4) for k, v in phi.items()})}, error {({k: round(e, 4) for k, e in err.items()})}", flush=True)
            if max(abs(e) for e in err.values()) < 0.015:
                break
            for k in phi:
                phi[k][j] = float(np.clip(phi[k][j] + err[k], 0.05, 0.98))
    pd.DataFrame({"variable": list(phi), "bajo": [phi[k][0] for k in phi], "alto": [phi[k][1] for k in phi]}).to_csv(INS / "phi_propia.csv", index=False, float_format="%.4f")


if modo == "sd":
    ajusta_sd(rondas or 2)
elif modo == "hubs":
    ajusta_sd(1)
    ajusta_phi(rondas or 3)
elif modo == "lanes":
    ajusta_propia(rondas or 4)
