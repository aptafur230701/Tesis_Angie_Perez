"""DRL contra la mejor DP practica en el mercado con regimenes (la "DP con estado ampliado" que pide Juan Carlos Velez):
al salir, la DP ESTIMA el regimen de cada hub con el tablero de ese dia y se recalcula suponiendo que se mantiene todo el
ciclo. Una tabla por escenario, solo para su hub base (DP_CASAS). DPREG_LAG = dias de atraso de esa tabla (0, 1, 2...).
Se compara, en los mismos escenarios, con la DP de promedios y con los DRL dados.
Uso:  SIM_REPO=<repo> SIM_TAG=<etiqueta> [SIM_*...] REGIMEN_P=0.8 DPREG_LAG=0 python eval_dpreg2.py N K M ETIQUETA=CKPT [...]
Requiere la tabla de promedios en cache (correr antes eval_reg2.py con el mismo TAG, N y K).
Los margenes por escenario de la DP con regimen quedan en dpreg_<TAG>_<N>_K<K>_lag<LAG>_M<M>.npy (no se recalculan).
"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
REPO, TAG = os.environ["SIM_REPO"], os.environ.get("SIM_TAG", "sim")
sys.path.insert(0, REPO); os.chdir(REPO)
N, K, M = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
os.environ["REGIMEN_K"] = K
import numpy as np
import evaluation as ev
import validate_pricing as vp
from config import AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, MARKET_M_EVAL_WORLDS, MARKET_SEED_EVAL
from baselines import dp_relajada as dp
from baselines.dp_relajada import TablaDP
from mercado.market_process import MarketProcess, Escenarios, asegurar_parametros
from problem_data import load_matrices
from transfer_learning import load_checkpoint_compatible

asegurar_parametros()
tm, _, _, dist, diesel, _, avail, p95 = load_matrices(N)
market = MarketProcess(N)
dis = ev.disenar_escenarios(N, MARKET_M_EVAL_WORLDS, market, periodo="test", semilla=MARKET_SEED_EVAL)
esc = ev.escenarios_eval(market, dis["start_day"], dis["dia_max"], MARKET_SEED_EVAL)
z_real = market._z0.cpu().numpy()
# regimen ESTIMADO con el tablero del dia de salida: el multiplicador de cargas mas cercano (en log) a cargas / media
_mc = np.exp(0.5 * float(K) * np.array([-1.0, 0.0, 1.0])); _mc = _mc / _mc.mean()
_L = esc.loads[:, 0].double().cpu().numpy().sum(-1)                       # (B, N) cargas que salen de cada hub
_m = market._m_stack[np.asarray(dis["start_day"])].sum(-1)                # (B, N) media del generador
_r = np.log(np.maximum(_L, 0.5) / np.maximum(_m, 1e-9))
z0 = np.abs(_r[..., None] - np.log(_mc)[None, None, :]).argmin(-1)
acierto = round(float((z0 == z_real).mean()), 3)
LAG = int(os.environ.get("DPREG_LAG", "0"))   # la DP usa el regimen de hace LAG dias (tabla desactualizada)
P = float(os.environ.get("REGIMEN_P", "0.8"))
if LAG > 0:
    _rg = np.random.default_rng(777)
    _cambia = _rg.random(z0.shape) >= P ** LAG                 # en la cadena simetrica, el regimen de hace LAG dias
    z0 = np.where(_cambia, _rg.integers(0, 3, z0.shape), z0)   # difiere del de hoy con prob. 1 - p^LAG (y se resortea)


def sub(ix):
    e = Escenarios(loads=esc.loads[ix], clave=esc.clave[ix], dia0=esc.dia0[ix], dia_max=esc.dia_max,
                   ltr=esc.ltr[ix], cuant=esc.cuant[ix])
    return ev._Casos(np.asarray(dis["nodo"])[ix], np.asarray(dis["start_day"])[ix], np.asarray(dis["dow"])[ix], e)


casosM = sub(np.arange(M))
res = {}
z = np.load(os.path.join(AQUI, f"tabla_{TAG}_{N}_K{K}.npz"))
tabla_k = TablaDP(tm, z["V"], z["V0"], z["V0_se"])
ctx = ev.ContextoEval(None, market, tabla_k, tm, dist, diesel, N, avail, p95)
res["DP_promedios"] = vp._correr(ctx, casosM, ("B3",))[0].set_index("escenario")["margen"].to_numpy()
for arg in sys.argv[4:]:
    et, ck = arg.split("=", 1)
    agent, _ = load_checkpoint_compatible(ck, N, AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, verbose=False)
    agent.eval()
    ctx = ev.ContextoEval(agent, market, tabla_k, tm, dist, diesel, N, avail, p95)
    res[et] = vp._correr(ctx, casosM, ("DRL",))[0].set_index("escenario")["margen"].to_numpy()

guardado = os.path.join(AQUI, f"dpreg_{TAG}_{N}_K{K}_p{P}_lag{LAG}_M{M}.npy")
t0 = time.time(); s_tabla = None
if os.path.exists(guardado):
    reg = np.load(guardado)
else:
    reg = np.empty(M)
    for b in range(M):
        h = int(np.asarray(dis["nodo"])[b])
        os.environ["DP_CASAS"] = f"{h}:{h + 1}"
        market._regimen_fijo = z0[b].astype(np.int64)
        tb = dp.calcular_tabla(market, tm, dist, diesel, S=1000)
        market._regimen_fijo = None
        ctx = ev.ContextoEval(None, market, tb, tm, dist, diesel, N, avail, p95)
        reg[b] = vp._correr(ctx, sub(np.array([b])), ("B3",))[0]["margen"].iloc[0]
        if b in (0, 4, 49) or (b + 1) % 50 == 0:
            print(f"  {b + 1}/{M} escenarios, {time.time() - t0:.0f} s", flush=True)
    os.environ.pop("DP_CASAS", None)
    np.save(guardado, reg); s_tabla = round((time.time() - t0) / M, 1)
res["DP_regimen"] = reg
rng = np.random.default_rng(0)
idx = rng.integers(0, M, (5000, M))
sim = {k: v for k, v in os.environ.items() if k.startswith("SIM_") and k != "SIM_REPO"}
out = dict(tipo="regimen_estimado", N=N, K=float(K), P=P, M=M, atraso_dias=LAG, acierto_regimen=acierto, s_por_tabla=s_tabla, sim=sim)
for et, v in res.items():
    d = v - res["DP_regimen"]; bs = d[idx].mean(1)
    out[et] = dict(margen=round(float(v.mean()), 1), vs_DP_regimen=round(float(d.mean()), 1),
                   ic95=[round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                   sd_dif=round(float(d.std(ddof=1)), 1))
print(json.dumps(out, ensure_ascii=False), flush=True)
with open(os.path.join(AQUI, "eval_dpreg2.jsonl"), "a") as fh:
    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
