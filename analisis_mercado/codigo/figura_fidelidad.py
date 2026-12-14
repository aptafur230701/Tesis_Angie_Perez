"""Figura de fidelidad: por métrica, el rango de las 7 ventanas de entrenamiento (barra gris), la mediana de las réplicas con su intervalo 5-95 %
y, solo como información, septiembre y octubre (tablas/fidelidad_01.csv). Escribe figuras/fidelidad_01_resumen.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from comun import TABLAS, FIGURAS

t = pd.read_csv(TABLAS / "fidelidad_01.csv").dropna(subset=["pasa"]).reset_index(drop=True)
fam = {"Hubs: memoria y calendario": lambda s: s[:1] in "1234" or s.startswith("5"),
       "Hubs: dependencia, tendencia": lambda s: s[:1] in "6789" or s.startswith("10") or s.startswith("11"),
       "Lanes: memoria, varianza, escala": lambda s: s.startswith("L memoria") or s.startswith("L reparto") or s.startswith("L desviación"),
       "Lanes: presencia y forma": lambda s: s.startswith("L presencia") or s[:1] == "S"}
fig, axs = plt.subplots(2, 2, figsize=(17, 13))
for ax, (nom, fn) in zip(axs.ravel(), fam.items()):
    a = t[t["métrica"].map(fn)].reset_index(drop=True)
    for i, r in a.iterrows():
        sc = max(r["real_max"] - r["real_min"], 0.05 * max(abs(r["real_max"]), 1e-9), 1e-6)
        f = lambda x: (x - r["real_min"]) / sc          # ventanas: 0 a 1
        ax.plot([0, 1], [i, i], color="0.75", lw=7, solid_capstyle="butt", zorder=1)
        ax.plot([f(r["p5"]), f(r["p95"])], [i, i], color="tab:orange", lw=2, zorder=2)
        x = f(r["mediana"])
        ax.plot(min(max(x, -1.5), 2.5), i, "o" if -1.5 <= x <= 2.5 else ("<" if x < -1.5 else ">"), color="tab:orange", ms=5, mfc="white" if not r["pasa"] else "tab:orange", zorder=3,
                label="réplicas (mediana y 5-95 %)" if i == 0 else None)
        for col, mk, c, et in (("real_sep", "s", "tab:blue", "septiembre"), ("real_oct", "D", "tab:green", "octubre")):
            if pd.notna(r[col]):
                ax.plot(min(max(f(r[col]), -1.5), 2.5), i, mk, color=c, ms=3.5, zorder=3, label=et if i == 0 else None)
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels([f"{m.split(' ', 1)[1][:60]} · {g[:22]}" for m, g in zip(a["métrica"], a["grupo"])], fontsize=6.5)
    ax.set_ylim(len(a) - 0.5, -0.5)
    ax.set_xlim(-1.5, 2.5)
    ax.axvline(0, color="0.5", lw=.5)
    ax.axvline(1, color="0.5", lw=.5)
    ax.set_title(nom, fontsize=10)
    ax.set_xlabel("0 = mínimo de las ventanas de entrenamiento, 1 = máximo", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
axs[0, 0].legend(fontsize=7, title="círculo vacío = no pasa", title_fontsize=7)
fig.suptitle("Fidelidad del generador: réplicas de 30 días frente a las 7 ventanas de entrenamiento (septiembre y octubre solo informan)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGURAS / "fidelidad_01_resumen.png", dpi=130)
print(FIGURAS / "fidelidad_01_resumen.png")
