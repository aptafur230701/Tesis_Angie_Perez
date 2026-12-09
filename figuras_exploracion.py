"""
figuras_exploracion.py
======================
Figuras y tabla del estudio, a partir de results/<N>nodes/<config>_s<semilla>/ (registro_exploracion.csv y
escenarios_AM.csv). correr_exploracion.py lo llama al terminar; para rehacerlas con las corridas completas que haya:

    python figuras_exploracion.py results/20nodes

Deja en <carpeta>/exploracion/, para cada comparación (entropia y tasa_aprendizaje):
  fig_exploracion_<comparación>.png  cómo explora: entropía, destinos válidos, acciones distintas de la más probable y
                                     niveles cotizados
  fig_aprendizaje_<comparación>.png  cómo aprende: margen en validación, aceptación, rechazos, tramos por ciclo,
                                     varianza explicada del crítico y KL
  tabla_margen.csv                   margen en validación (mejor chequeo y media de los 3 últimos) y en prueba
                                     (octubre), media de las semillas y el de prueba de cada una
Cada línea es la media de las semillas de una configuración; la franja va de la menor a la mayor.
"""

import glob
import os
import re
import sys

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUAVIZADO = 25          # updates de la media móvil de las curvas
ARCHIVOS = ("registro_exploracion.csv", "escenarios_AM.csv")
GRUPOS = {              # cada comparación cambia una sola cosa respecto de expl_actual
    "entropia":         ("expl_sin_entropia", "expl_actual", "expl_annealing_fuerte"),
    "tasa_aprendizaje": ("expl_lr_bajo", "expl_actual", "expl_lr_alto"),
}
COLORES = {"expl_actual": "C0", "expl_sin_entropia": "C3", "expl_annealing_fuerte": "C2",
           "expl_lr_bajo": "C1", "expl_lr_alto": "C4"}
EXPLORACION = (
    ("entropy", "Entropía del destino"),
    ("entropy_precio", "Entropía del precio"),
    ("destinos_validos", "Destinos válidos por decisión"),
    ("pct_distinto_destino", "% destinos distintos del más probable"),
    ("pct_distinto_precio", "% precios distintos del más probable"),
)                       # el sexto panel son los niveles cotizados
APRENDIZAJE = (
    ("greedy_reward", "Margen greedy en validación (USD)"),
    ("tasa_aceptacion", "Cotizaciones aceptadas (fracción, muestreo)"),
    ("rechazos_por_ep", "Rechazos por ciclo (muestreo)"),
    ("ruta_largo_medio", "Tramos por ciclo (muestreo)"),
    ("explained_var", "Varianza explicada del crítico"),
    ("kl_divergence", "KL aproximada"),
)


def corridas_completas(carpeta: str) -> list:
    """Las subcarpetas <config>_s<semilla> de `carpeta` que tienen los archivos de una corrida terminada."""
    candidatas = (os.path.basename(r) for r in glob.glob(os.path.join(carpeta, "expl_*_s*")))
    return sorted(c for c in candidatas
                  if all(os.path.exists(os.path.join(carpeta, c, a)) for a in ARCHIVOS))


def _leer(carpeta: str) -> tuple:
    """(registro por update, margen medio del DRL en prueba) de una corrida."""
    registro, escenarios = (os.path.join(carpeta, a) for a in ARCHIVOS)
    for ruta in (registro, escenarios):
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"Falta {ruta}: la corrida no terminó")
    esc = pd.read_csv(escenarios, usecols=["modo", "metodo", "margen"])
    drl = esc[(esc["modo"] == "simulado") & (esc["metodo"] == "DRL")]
    return pd.read_csv(registro), float(drl["margen"].mean())


def _curva(runs: dict, clave: str) -> pd.DataFrame:
    """Una columna por semilla, indexada por update. El margen de validación solo existe en algunos updates; el resto
    de las medidas se suaviza."""
    columnas = {}
    for semilla, (df, _) in runs.items():
        serie = df.set_index("update")[clave]
        columnas[semilla] = (serie.dropna() if clave == "greedy_reward"
                             else serie.rolling(SUAVIZADO, min_periods=1).mean())
    return pd.DataFrame(columnas)


def _dibujar_curvas(eje, datos: dict, clave: str, titulo: str) -> None:
    for config, runs in datos.items():
        curva = _curva(runs, clave)
        eje.plot(curva.index, curva.mean(axis=1), label=config, color=COLORES.get(config))
        if curva.shape[1] > 1:
            eje.fill_between(curva.index, curva.min(axis=1), curva.max(axis=1), color=COLORES.get(config), alpha=0.2,
                             linewidth=0)
    eje.set_title(titulo)
    eje.set_xlabel("Update")
    eje.grid(True, alpha=0.3)


def _dibujar_niveles(eje, datos: dict) -> None:
    """En qué niveles cotiza cada configuración al final del entrenamiento (último 10 % de los updates)."""
    ancho = 0.8 / len(datos)
    for i, (config, runs) in enumerate(datos.items()):
        frac = np.mean([[df.tail(max(1, len(df) // 10))[f"frac_nivel_{k}"].mean() for k in range(9)]
                        for df, _ in runs.values()], axis=0)
        eje.bar(np.arange(9) + i * ancho, frac, ancho, label=config, color=COLORES.get(config))
    eje.set_title("Niveles cotizados (último 10 % de updates)")
    eje.set_xticks(np.arange(9) + 0.4 - ancho / 2, [f"p{10 * (k + 1)}" for k in range(9)])
    eje.set_ylabel("Fracción de cotizaciones")


def _figura(datos: dict, paneles: tuple, titulo: str, ruta: str, con_niveles: bool) -> None:
    fig, ejes = plt.subplots(2, 3, figsize=(18, 9))
    for eje, (clave, nombre) in zip(ejes.flat, paneles):
        _dibujar_curvas(eje, datos, clave, nombre)
    if con_niveles:
        _dibujar_niveles(ejes.flat[len(paneles)], datos)
    ejes.flat[0].legend(fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def _fila(config: str, runs: dict) -> dict:
    vals = [df["greedy_reward"].dropna() for df, _ in runs.values()]
    fila = {"config": config, "semillas": len(runs),
            "margen_validacion_mejor_usd": round(float(np.mean([v.max() for v in vals]))),
            "margen_validacion_final_usd": round(float(np.mean([v.tail(3).mean() for v in vals]))),
            "margen_prueba_usd": round(float(np.mean([p for _, p in runs.values()])))}
    fila.update({f"margen_prueba_s{s}": round(p) for s, (_, p) in sorted(runs.items())})
    return fila


def generar(carpeta: str, corridas: list) -> pd.DataFrame:
    """Escribe las figuras y la tabla de `corridas` (subcarpetas <config>_s<semilla> de `carpeta`) y devuelve la tabla."""
    datos = {}                                       # config → {semilla: (registro, margen de prueba)}
    for c in corridas:                               # todas antes de escribir nada
        m = re.fullmatch(r"(.+)_s(\d+)", c)
        if m is None:
            raise ValueError(f"{c}: se esperaba <config>_s<semilla>")
        datos.setdefault(m.group(1), {})[int(m.group(2))] = _leer(os.path.join(carpeta, c))
    salida = os.path.join(carpeta, "exploracion")
    os.makedirs(salida, exist_ok=True)

    for grupo, configs in GRUPOS.items():
        del_grupo = {c: datos[c] for c in configs if c in datos}
        if not del_grupo:
            continue
        titulo = grupo.replace("_", " ")
        _figura(del_grupo, EXPLORACION, f"Cómo explora ({titulo})",
                os.path.join(salida, f"fig_exploracion_{grupo}.png"), con_niveles=True)
        _figura(del_grupo, APRENDIZAJE, f"Cómo aprende ({titulo})",
                os.path.join(salida, f"fig_aprendizaje_{grupo}.png"), con_niveles=False)

    tabla = pd.DataFrame([_fila(c, runs) for c, runs in datos.items()])
    tabla.to_csv(os.path.join(salida, "tabla_margen.csv"), index=False)
    return tabla


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("uso: python figuras_exploracion.py results/<N>nodes")
    completas = corridas_completas(sys.argv[1])
    if not completas:
        sys.exit(f"No hay corridas completas en {sys.argv[1]}")
    print(generar(sys.argv[1], completas).to_string(index=False))
