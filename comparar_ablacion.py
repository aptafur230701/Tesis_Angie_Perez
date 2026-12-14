"""
comparar_ablacion.py
====================
Comparación pareada de los tres brazos de la ablación del precio (main.py --precio), aunque se hayan corrido en cuentas
distintas. Recibe la carpeta de resultados de cada uno (la que tiene escenarios_AM.csv):

    python comparar_ablacion.py --mediana results/20nodes/precio_mediana --miope results/20nodes/precio_miope \
        --aprendido results/20nodes/precio_aprendido [--salida ablacion_20nodos.xlsx]

Compara el método DRL de cada brazo en los mismos escenarios de prueba: aprendido − mediana, aprendido − miope y
miope − mediana (USD por ciclo): diferencia media con IC 95 % bootstrap y Wilcoxon pareado de una cola (H1: el primero
es mayor) con Holm sobre las tres. Antes comprueba que los tres corrieron exactamente los mismos escenarios (mismo
conjunto, nodo de inicio y día de salida); si no, se detiene. Con una sola semilla por brazo, el intervalo
mide la variación entre escenarios, no entre entrenamientos.
"""

import argparse
import os
import re
import sys

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np
import pandas as pd

from config import BOOTSTRAP_B, BOOTSTRAP_SEED
from stats_analysis import _bloque_pareado, holm

BRAZOS = ("mediana", "miope", "aprendido")
PARES = (("aprendido", "mediana"), ("aprendido", "miope"), ("miope", "mediana"))
_ALPHA = 0.05


def _margen(carpeta: str, metodo: str) -> pd.DataFrame:
    """Las filas de `metodo` en escenarios_AM.csv de un brazo, indexadas y ordenadas por escenario."""
    df = pd.read_csv(os.path.join(carpeta, "escenarios_AM.csv"),
                     usecols=["modo", "escenario", "nodo_inicio", "dia_abs", "metodo", "margen"])
    df = df[(df["metodo"] == metodo) & (df["modo"] == "simulado")]
    return df.set_index("escenario").sort_index()


def comparar(rutas: dict) -> pd.DataFrame:
    """rutas: {"mediana": carpeta, "miope": carpeta, "aprendido": carpeta}. Una fila por par de PARES."""
    datos = {b: _margen(rutas[b], "DRL") for b in BRAZOS}
    ref = datos[BRAZOS[0]]
    for b, d in datos.items():
        iguales = (d.index.is_unique and d.index.equals(ref.index)
                   and (d[["nodo_inicio", "dia_abs"]].values == ref[["nodo_inicio", "dia_abs"]].values).all())
        if not iguales:
            raise ValueError(f"los escenarios de '{b}' ({rutas[b]}) no son los de '{BRAZOS[0]}' ({rutas[BRAZOS[0]]}): "
                             f"no se pueden comparar de a pares (¿otro tamaño, semilla de evaluación o versión?)")
    ancho = pd.DataFrame({b: d["margen"] for b, d in datos.items()})
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    filas = []
    for a, b in PARES:
        fila = _bloque_pareado(ancho, "simulado", "ablacion", (b,), a, BOOTSTRAP_B, rng, _ALPHA)[0]
        fila.update(margen_a=float(ancho[a].mean()), margen_b=float(ancho[b].mean()))
        fila["dif_pct"] = fila["dif_media_usd"] / abs(fila["margen_b"]) * 100
        filas.append(fila)
    _con_holm(filas)
    return pd.DataFrame(filas)


def _con_holm(filas: list) -> None:
    for fila, p in zip(filas, holm(np.array([f["p_una_cola"] for f in filas]))):
        fila["p_holm"] = float(p)
        fila[f"significativo (Holm, α={_ALPHA})"] = bool(p < _ALPHA)


def tabla(rutas: dict) -> pd.DataFrame:
    """La tabla de la ablación de un tamaño: `comparar` con la columna `conclusion`, que se refiere a A."""
    res = comparar(rutas)
    sig = res[f"significativo (Holm, α={_ALPHA})"].astype(bool)
    res["conclusion"] = np.where(sig & (res["dif_media_usd"] > 0), "A gana más",
                                 np.where(res["ic95_sup"] < 0, "A gana menos", "sin diferencia significativa"))
    primeras = ["comparacion", "margen_a", "margen_b", "dif_media_usd", "dif_pct", "ic95_inf", "ic95_sup",
                "p_holm", "conclusion"]
    return res[primeras + [c for c in res.columns if c not in primeras]]


_COMO_LEER = (
    "CÓMO LEER ESTA HOJA. Cada fila compara el margen medio por ciclo de A y de B en los escenarios de prueba (los "
    "mismos para los tres brazos); Diferencia = A − B en USD. Los brazos son el mismo DRL entrenado con distinta decisión de precio: "
    "mediana (siempre la tarifa mediana publicada), miope (el precio que maximiza la ganancia esperada del tramo) y "
    "aprendido (el modelo propuesto, que elige el precio). IC 95%: intervalo bootstrap de la diferencia. p-valor: "
    "Wilcoxon de una cola (¿A gana más que B?) con corrección de Holm en cada tabla; cuando A pierde queda cerca de 1, "
    "guíese por la conclusión y el intervalo. Una sola semilla de entrenamiento por brazo: el intervalo mide la "
    "variación entre escenarios, no entre entrenamientos.")

_NOMBRE_LADO = {"mediana": "Precio mediana", "miope": "Precio miope", "aprendido": "Precio aprendido"}
def escribir_excel(res: pd.DataFrame, path: str) -> None:
    """La tabla de `tabla` como libro de Excel con el formato de los demás reportes: una hoja."""
    from openpyxl import Workbook
    from excel_report import _BLUE_DARK, _GREEN_DARK, _data_cell, _header_cell, _tabla

    dif = '+#,##0;-#,##0;0'
    columnas = [("Comparación (A − B)", 38, None), ("Margen A (USD)", 13, "#,##0"), ("Margen B (USD)", 13, "#,##0"),
                ("Diferencia A − B (USD)", 14, dif), ("Diferencia (%)", 12, '+0.0"%";-0.0"%";0.0"%"'),
                ("IC 95% inferior", 12, dif), ("IC 95% superior", 12, dif), ("Escenarios", 11, "#,##0"),
                ("p-valor (Holm)", 12, '[<0.0001]"< 0.0001";0.0000'), ("Conclusión", 30, None)]
    wb = Workbook()
    ws = wb.active
    ws.title = "Ablación"
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(columnas))
    _data_cell(ws.cell(1, 1), _COMO_LEER)
    ws.row_dimensions[1].height = 105
    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=len(columnas))
    _header_cell(ws.cell(3, 1), "Brazos de precio entre sí", _BLUE_DARK)
    datos = []
    for _, r in res.iterrows():
        lados = str(r["comparacion"]).split(" − ")
        datos.append((" − ".join(_NOMBRE_LADO.get(x, x) for x in lados), r["margen_a"], r["margen_b"],
                      r["dif_media_usd"], r["dif_pct"], r["ic95_inf"], r["ic95_sup"], r["n_escenarios"],
                      r["p_holm"], r["conclusion"]))
    _tabla(ws, 4, columnas, datos, _GREEN_DARK)
    wb.save(path)


def consolidar(raiz: str) -> pd.DataFrame:
    """Escribe results/<N>nodes/ablacion_<N>nodos.xlsx (`tabla`) en cada tamaño que tenga los tres brazos completos en
    results/<N>nodes/precio_<regla>/. Un tamaño con brazos incompletos, con escenarios distintos entre brazos o con el
    Excel abierto se avisa y queda fuera. Devuelve las tablas juntas, con la columna `tamano`, para imprimirlas (vacío
    si ninguno está completo)."""
    resultados = os.path.join(raiz, "results")
    nombres = os.listdir(resultados) if os.path.isdir(resultados) else []
    tamanos = sorted(int(m[1]) for m in (re.fullmatch(r"(\d+)nodes", n) for n in nombres) if m)
    tablas = []
    for N in tamanos:
        carpeta = os.path.join(resultados, f"{N}nodes")
        rutas = {b: os.path.join(carpeta, f"precio_{b}") for b in BRAZOS}
        faltan = [b for b, r in rutas.items() if not os.path.exists(os.path.join(r, "escenarios_AM.csv"))]
        if faltan:
            if len(faltan) < len(BRAZOS):
                print(f"Ablación {N} nodos: faltan los brazos {', '.join(faltan)}; no se compara.")
            continue
        try:
            res = tabla(rutas)
            escribir_excel(res, os.path.join(carpeta, f"ablacion_{N}nodos.xlsx"))
        except PermissionError:
            print(f"Ablación {N} nodos: ablacion_{N}nodos.xlsx está abierto (¿Excel?); ciérralo y repite.")
            continue
        except ValueError as e:
            print(f"Ablación {N} nodos: {e}")
            continue
        res.insert(0, "tamano", N)
        tablas.append(res)
    return pd.concat(tablas, ignore_index=True) if tablas else pd.DataFrame()


def imprimir(res: pd.DataFrame) -> None:
    for _, r in res.iterrows():
        tam = f"{r['tamano']:>3}n  " if "tamano" in res.columns else ""
        print(f"  {tam}{r['comparacion']:<22} A={r['margen_a']:8.1f}  B={r['margen_b']:8.1f}  "
              f"Δ {r['dif_media_usd']:+8.1f} ({r['dif_pct']:+.1f} %)  IC95 [{r['ic95_inf']:+.1f}, {r['ic95_sup']:+.1f}]  "
              f"p_Holm={r['p_holm']:.3g}")


def main():
    ap = argparse.ArgumentParser(description="Comparación pareada de los brazos de la ablación del precio. Sin "
                                             "argumentos, escribe la tabla de cada tamaño completo en results/<N>nodes/.")
    for b in BRAZOS:
        ap.add_argument(f"--{b}", help=f"carpeta de resultados del brazo {b} (para comparar carpetas sueltas)")
    ap.add_argument("--salida", default="ablacion.xlsx", help="Excel de salida al comparar carpetas sueltas")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):       # consola de Windows sin UTF-8: los nombres llevan "−"
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    dadas = [b for b in BRAZOS if getattr(args, b)]
    if not dadas:
        res = consolidar(os.path.dirname(os.path.abspath(__file__)))
        if res.empty:
            print("Ningún tamaño tiene los tres brazos en results/<N>nodes/precio_<regla>/.")
            return
        print("Ablación del precio (escenarios de prueba; USD por ciclo; A − B; Holm por tamaño)")
        imprimir(res)
        print("→ results/<N>nodes/ablacion_<N>nodos.xlsx")
        return
    if len(dadas) != len(BRAZOS):
        ap.error("para comparar carpetas sueltas hacen falta --mediana, --miope y --aprendido")
    res = tabla({b: getattr(args, b) for b in BRAZOS})
    escribir_excel(res, args.salida)
    print(f"Ablación del precio — {res['n_escenarios'].iloc[0]} escenarios de prueba (USD por ciclo; A − B)")
    imprimir(res)
    print(f"→ {args.salida}")


if __name__ == "__main__":
    main()
