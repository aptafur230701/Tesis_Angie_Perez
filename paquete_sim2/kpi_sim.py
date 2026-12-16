"""[auditoria] Indicadores operativos del simulador (con las variables SIM_* del entorno) bajo la politica de la DP.
Uso: python kpi_sim.py REPO N S M [ETIQUETA]
Arma la tabla de la DP (S sorteos) y corre M escenarios de prueba (octubre). Un ciclo = una semana de trabajo.
"""
import json, os, sys, time
REPO, N, S, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
et = sys.argv[5] if len(sys.argv) > 5 else ""
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
import evaluation as ev
from config import (MARKET_SEED_EVAL, SIM_DEADHEAD_MI, SIM_HORAS_TRAMO, MAX_DURATION, HORAS_DIA_MERCADO, ACEPTACION_A0,
                    COTIZACIONES_MAX_POR_NODO, MARGINAL_COST_SIN_DIESEL)
from baselines import dp_relajada as dp
from mercado.market_process import MarketProcess, asegurar_parametros
from problem_data import load_matrices

asegurar_parametros()
tm, _, _, dist, diesel, _, avail, p95 = load_matrices(N)
market = MarketProcess(N)
t0 = time.time(); tabla = dp.calcular_tabla(market, tm, dist, diesel, S=S); tdp = time.time() - t0
dis = ev.disenar_escenarios(N, M, market, periodo="test", semilla=MARKET_SEED_EVAL)
esc = ev.escenarios_eval(market, dis["start_day"], dis["dia_max"], MARKET_SEED_EVAL)
casos = ev._Casos(dis["nodo"], dis["start_day"], dis["dow"], esc)
ctx = ev.ContextoEval(None, market, tabla, tm, dist, diesel, N, avail, p95)
res = ev.ejecutar_lote(ctx.politica("B3"), ctx.env, casos.escenarios, casos.nodos, ctx.dist)
g = lambda k: np.array([float(r[k]) for r in res])
nc, mt, mc, du, mg = g("n_cargas"), g("millas_totales"), g("millas_cargadas"), g("duracion"), g("margen")
dh = nc * SIM_DEADHEAD_MI
tot = mt + dh; vac = mt - mc + dh
sale = mt > 0
out = dict(et=et, N=N, S=S, M=M, horas_tramo=SIM_HORAS_TRAMO, deadhead=SIM_DEADHEAD_MI, max_h=MAX_DURATION,
           dia_h=HORAS_DIA_MERCADO, a0=ACEPTACION_A0, cot_max=COTIZACIONES_MAX_POR_NODO, costo=MARGINAL_COST_SIN_DIESEL,
           margen=round(mg.mean(), 0), cargas=round(nc.mean(), 2), cargas_q=[float(np.percentile(nc, q)) for q in (25, 50, 75)],
           millas=round(tot.mean(), 0), millas_cargadas=round(mc.mean(), 0), vacio_pct=round(100 * vac.sum() / tot.sum(), 1),
           vacio_reposicion_pct=round(100 * (mt - mc).sum() / tot.sum(), 1),
           tramo_cargado_mi=round(mc.sum() / max(nc.sum(), 1), 0), horas_ciclo=round(du[sale].mean(), 1),
           horas_manejo=round(tot.mean() / 55.0, 1), rechazo_h=round(g("horas_rechazo").mean(), 2),
           violacion=round(g("violacion").mean(), 3), no_sale=round(1 - sale.mean(), 3), seg_dp=round(tdp, 0))
print(json.dumps(out, ensure_ascii=False), flush=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kpi_sim.jsonl"), "a") as fh:
    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
