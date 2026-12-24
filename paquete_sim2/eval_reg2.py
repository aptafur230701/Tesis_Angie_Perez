"""Version del 19-dic: agrega B1 (mejor tramo inmediato) y B2 (plan con promedios). EVAL_BASES="" las quita.
DRL contra la DP de promedios, en los mismos escenarios de prueba (salida en octubre, semilla MARKET_SEED_EVAL).

La DP se arma con el mismo mercado (regimenes incluidos si REGIMEN_K > 0, S = 1000): conoce la distribucion completa,
pero no el regimen del dia. La tabla queda en cache (tabla_<TAG>_<N>_K<K>.npz junto a este archivo).
Uso:  SIM_REPO=<repo parchado> SIM_TAG=<etiqueta> [SIM_*...] [REGIMEN_P=0.8] python eval_reg2.py N K ETIQUETA=CKPT [...]
"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
REPO, TAG = os.environ["SIM_REPO"], os.environ.get("SIM_TAG", "sim")
sys.path.insert(0, REPO); os.chdir(REPO)
N, K = int(sys.argv[1]), sys.argv[2]
os.environ["REGIMEN_K"] = K
import numpy as np
import evaluation as ev
import validate_pricing as vp
from config import AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, MARKET_M_EVAL_WORLDS, MARKET_SEED_EVAL
from baselines import dp_relajada as dp
from baselines.dp_relajada import TablaDP
from mercado.market_process import MarketProcess, asegurar_parametros
from problem_data import load_matrices
from transfer_learning import load_checkpoint_compatible

asegurar_parametros()
tm, _, _, dist, diesel, _, avail, p95 = load_matrices(N)
market = MarketProcess(N)
cache = os.path.join(AQUI, f"tabla_{TAG}_{N}_K{K}.npz")
if os.path.exists(cache):
    z = np.load(cache); tabla_k = TablaDP(tm, z["V"], z["V0"], z["V0_se"])
else:
    t0 = time.time(); tabla_k = dp.calcular_tabla(market, tm, dist, diesel, S=1000)
    np.savez_compressed(cache, V=tabla_k.V, V0=tabla_k.V0, V0_se=tabla_k.V0_se)
    print(f"tabla DP K={K}: {time.time() - t0:.0f} s", flush=True)
M = int(os.environ.get("EVAL_M", MARKET_M_EVAL_WORLDS))
dis = ev.disenar_escenarios(N, M, market, periodo="test", semilla=MARKET_SEED_EVAL)
esc = ev.escenarios_eval(market, dis["start_day"], dis["dia_max"], MARKET_SEED_EVAL)
casos = ev._Casos(dis["nodo"], dis["start_day"], dis["dow"], esc)
res, kpi = {}, {}


def corre(nombre, agente, metodo):
    ctx = ev.ContextoEval(agente, market, tabla_k, tm, dist, diesel, N, avail, p95)
    if metodo == "B2":   # su tabla de promedios se arma antes de evaluar
        ctx.politicas["B2"].preparar(ctx.env.device)
    marg, _ = vp._correr(ctx, casos, (metodo,))
    marg = marg.set_index("escenario")
    res[nombre] = marg["margen"]
    kpi[nombre] = dict(cargas=round(float(marg["n_ganadas"].mean()), 2),
                       millas_cargadas_pct=round(100 * float(marg["frac_millas_cargadas"].mean()), 1),
                       violacion=round(float(marg["violacion"].mean()), 3))


corre("DP", None, "B3")
for b in [x for x in os.environ.get("EVAL_BASES", "B1,B2").split(",") if x]:   # B1 y B2 de la tesis
    corre(b, None, b)
for arg in sys.argv[3:]:
    et, ck = arg.split("=", 1)
    agent, _ = load_checkpoint_compatible(ck, N, AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, verbose=False)
    agent.eval()
    corre(et, agent, "DRL")
rng = np.random.default_rng(0)
idx = rng.integers(0, M, (5000, M))
sim = {k: v for k, v in os.environ.items() if k.startswith("SIM_") and k != "SIM_REPO"}
out = dict(tipo="promedios", N=N, K=float(K), P=float(os.environ.get("REGIMEN_P", "0.8")), M=M, sim=sim,
           DP=dict(margen=round(float(res["DP"].mean()), 1), **kpi["DP"]))
for et in res:
    if et == "DP":
        continue
    d = (res[et] - res["DP"]).to_numpy(); bs = d[idx].mean(1)
    out[et] = dict(margen=round(float(res[et].mean()), 1), vs_DP=round(float(d.mean()), 1),
                   ic95=[round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                   sd_dif=round(float(d.std(ddof=1)), 1), **kpi[et])
# margenes por escenario de cada metodo (mismos escenarios, mismo orden): sirven para rehacer cualquier comparacion
np.savez_compressed(os.path.join(AQUI, f"margenes_{TAG}_{N}_K{K}_M{M}.npz"), **{k: v.to_numpy() for k, v in res.items()})
print(json.dumps(out, ensure_ascii=False), flush=True)
with open(os.path.join(AQUI, "eval_reg2.jsonl"), "a") as fh:
    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
