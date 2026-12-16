"""Red de 200 hubs: los 194 de los datos mas 6 hubs gemelos (copias de los 6 hubs con mas cargas salientes en los dias de
entrenamiento). Se corre sobre una COPIA del repo ya parchado: reescribe sus datos/ y deja la red de 200 al final del
orden de hubs, asi que los primeros 194 quedan en las mismas posiciones.

Uso: python hacer_200.py RUTA_DE_LA_COPIA

Reglas del gemelo t de un hub o:
  - distancia y tiempo a cualquier otro hub x: los de o. Entre o y t: los de la diagonal (50 millas, 4 h + 50 / 27.9 mph).
  - mercado diario: t publica las mismas filas que o (cargas, cuantiles de precio, LTR) y recibe las mismas que o;
    las lanes o->t, t->o y t->t copian la lane o->o. El generador sortea cada lane por separado, asi que los tableros
    simulados de o y de t no son iguales.
  - diesel: el de o.
Despues borra datos/market_params.npz (el ajuste se rehace solo con los 200 hubs) y agrega 200 a la cadena de transfer.
"""
import glob, os, sys
import numpy as np
import pandas as pd

R = sys.argv[1]
D = os.path.join(R, "datos")
N_GEMELOS = 6
dist = pd.read_csv(os.path.join(D, "distance.csv"), index_col=0)
if dist.shape[0] != 194:
    raise SystemExit(f"distance.csv tiene {dist.shape[0]} hubs: esta copia ya fue ampliada o no es la original")
dur = pd.read_csv(os.path.join(D, "duration.csv"), index_col=0)
hubs = dist.columns.astype(int).to_numpy()
archivos = sorted(glob.glob(os.path.join(D, "datos_finales_jun_oct_2026", "*.csv")))

# los 6 hubs con mas cargas salientes en los dias de entrenamiento (dias 14 a 91 desde el 1 de junio)
tot = pd.Series(0.0, index=hubs)
for f in archivos[14:92]:
    df = pd.read_csv(f, usecols=["origin", "destination", "load_availability"])
    df = df[df["origin"] != df["destination"]]
    tot = tot.add(df.groupby("origin")["load_availability"].sum(), fill_value=0.0)
origen = tot.sort_values(ascending=False).index[:N_GEMELOS].astype(int).tolist()
gemelo = {o: int(hubs.max()) + 1 + k for k, o in enumerate(origen)}
print("gemelos (hub original -> nuevo):", gemelo)


def ampliar_matriz(m):
    m = m.copy(); m.index = m.index.astype(int); m.columns = m.columns.astype(int)
    diag = float(m.iloc[0, 0])
    for o, t in gemelo.items():
        m.loc[t] = m.loc[o]
        m[t] = m[o]
        m.loc[o, t] = m.loc[t, o] = m.loc[t, t] = diag
    return m


ampliar_matriz(dist).to_csv(os.path.join(D, "distance.csv"))
ampliar_matriz(dur).to_csv(os.path.join(D, "duration.csv"))

for f in archivos:
    df = pd.read_csv(f)
    a = df[df["origin"].isin(gemelo)].copy(); a["origin"] = a["origin"].map(gemelo)
    df = pd.concat([df, a], ignore_index=True)
    b = df[df["destination"].isin(gemelo)].copy(); b["destination"] = b["destination"].map(gemelo)
    df = pd.concat([df, b], ignore_index=True)
    assert len(df) == 200 * 200, (f, len(df))
    df.to_csv(f, index=False)

p = os.path.join(D, "fuel_cost_hub_jun_oct_2026.csv")
fu = pd.read_csv(p)
a = fu[(fu["origin"] == fu["destination"]) & fu["origin"].isin(gemelo)].copy()
a["origin"] = a["origin"].map(gemelo); a["destination"] = a["origin"]
pd.concat([fu, a], ignore_index=True).to_csv(p, index=False)

mp = os.path.join(D, "market_params.npz")
if os.path.exists(mp):
    os.remove(mp)

p = os.path.join(R, "transfer_learning.py"); s = open(p, encoding="utf-8").read()
assert "NODE_SEQUENCE = [20, 50, 100, 150, 194]" in s
open(p, "w", encoding="utf-8").write(s.replace("NODE_SEQUENCE = [20, 50, 100, 150, 194]", "NODE_SEQUENCE = [20, 50, 100, 150, 200]"))
p = os.path.join(R, "config.py"); s = open(p, encoding="utf-8").read()
assert '    194: {"LR_FINAL_FRAC": 0.30},' in s
open(p, "w", encoding="utf-8").write(s.replace('    194: {"LR_FINAL_FRAC": 0.30},', '    194: {"LR_FINAL_FRAC": 0.30},\n    200: {"LR_FINAL_FRAC": 0.30},'))
pd.Series(gemelo, name="gemelo").rename_axis("hub_original").to_csv(os.path.join(D, "gemelos_200.csv"))
print("listo: red de 200 hubs en", D)
