"""
figuras_exploracion.py
======================
Figuras y tabla del estudio de exploración, a partir de results/<N>nodes/<brazo>/ (registro_exploracion.csv y
escenarios_AM.csv). correr_exploracion.py lo llama al terminar; para rehacerlas:

    python figuras_exploracion.py results/20nodes expl_actual expl_annealing_fuerte expl_sin_entropia

Deja en <carpeta>/exploracion/:
  fig_exploracion.png       las medidas a lo largo del entrenamiento, una línea por corrida
  fig_margen_validacion.png margen greedy en validación (septiembre)
  tabla_margen.csv          margen en validación (mejor chequeo y media de los 3 últimos) y en prueba (octubre)
"""

import os
import sys

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUAVIZADO = 25          # updates de la media móvil de las curvas
PANELES = (
    ("entropy", "Entropía del destino"),
    ("entropy_precio", "Entropía del precio"),
    ("destinos_validos", "Destinos válidos por decisión"),
    ("pct_distinto_destino", "% destinos distintos del más probable"),
    ("pct_distinto_precio", "% precios distintos del más probable"),
)


def _leer(carpeta: str) -> tuple:
    """(registro por update, margen medio del DRL en prueba) de una corrida."""
    registro = os.path.join(carpeta, "registro_exploracion.csv")
    escenarios = os.path.join(carpeta, "escenarios_AM.csv")
    for ruta in (registro, escenarios):
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"Falta {ruta}: la corrida no terminó")
    esc = pd.read_csv(escenarios, usecols=["modo", "metodo", "margen"])
    drl = esc[(esc["modo"] == "simulado") & (esc["metodo"] == "DRL")]
    return pd.read_csv(registro), float(drl["margen"].mean())


def generar(carpeta: str, corridas: list) -> pd.DataFrame:
    """Escribe las figuras y la tabla de `corridas` (subcarpetas de `carpeta`) y devuelve la tabla."""
    datos = {c: _leer(os.path.join(carpeta, c)) for c in corridas}     # todas antes de escribir nada
    salida = os.path.join(carpeta, "exploracion")
    os.makedirs(salida, exist_ok=True)
    colores = dict(zip(corridas, plt.rcParams["axes.prop_cycle"].by_key()["color"]))

    fig, ejes = plt.subplots(2, 3, figsize=(18, 9))
    for eje, (clave, titulo) in zip(ejes.flat, PANELES):
        for c, (df, _) in datos.items():
            eje.plot(df["update"], df[clave].rolling(SUAVIZADO, min_periods=1).mean(), label=c, color=colores[c])
        eje.set_title(titulo)
        eje.set_xlabel("Update")
        eje.grid(True, alpha=0.3)
    ejes.flat[0].legend(fontsize=8)
    # Último panel: en qué niveles cotiza cada corrida al final del entrenamiento (último 10 % de los updates).
    eje, ancho = ejes.flat[5], 0.8 / len(datos)
    for i, (c, (df, _)) in enumerate(datos.items()):
        final = df.tail(max(1, len(df) // 10))
        frac = [final[f"frac_nivel_{k}"].mean() for k in range(9)]
        eje.bar(np.arange(9) + i * ancho, frac, ancho, label=c, color=colores[c])
    eje.set_title("Niveles cotizados (último 10 % de updates)")
    eje.set_xticks(np.arange(9) + 0.4 - ancho / 2, [f"p{10 * (k + 1)}" for k in range(9)])
    eje.set_ylabel("Fracción de cotizaciones")
    fig.suptitle("Exploración durante el entrenamiento")
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "fig_exploracion.png"), dpi=150)
    plt.close(fig)

    fig, eje = plt.subplots(figsize=(9, 5))
    filas = []
    for c, (df, prueba) in datos.items():
        val = df.dropna(subset=["greedy_reward"])
        eje.plot(val["update"], val["greedy_reward"], marker="o", markersize=3, label=c, color=colores[c])
        filas.append({"corrida": c,
                      "margen_validacion_mejor_usd": round(float(val["greedy_reward"].max())),
                      "margen_validacion_final_usd": round(float(val["greedy_reward"].tail(3).mean())),
                      "margen_prueba_usd": round(prueba)})
    eje.set_title("Margen greedy en validación (septiembre)")
    eje.set_xlabel("Update")
    eje.set_ylabel("USD por ciclo")
    eje.grid(True, alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "fig_margen_validacion.png"), dpi=150)
    plt.close(fig)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(salida, "tabla_margen.csv"), index=False)
    return tabla


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("uso: python figuras_exploracion.py results/<N>nodes <brazo> [<brazo> ...]")
    print(generar(sys.argv[1], sys.argv[2:]).to_string(index=False))
