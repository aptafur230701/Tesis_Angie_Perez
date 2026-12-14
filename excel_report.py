"""
excel_report.py
===============
Libro de Excel con los resultados de la evaluación. Tres hojas:
  · Resumen     — por método, en tres grupos (DRL y sus rutas con precio fijo, baselines, cota UB-IM): margen
                  medio con IC95, diferencia pareada contra el DRL, gap contra UB-IM, millas cargadas y aceptación, en
                  los escenarios simulados del período de prueba (octubre con los días reales; el banco de prueba con el generador); tiempos fuera de línea.
  · Comparación — la agrega stats_analysis.append_comparacion_to_excel (DRL − cada método, Wilcoxon + Holm).
  · Rutas y precios — agregar_rutas_y_precios: una fila por tramo de cada ciclo del DRL con sus millas y su precio
                  cotizado, más una fila de total por ciclo.
Los datos por escenario van aparte en un CSV (guardar_escenarios), no en el Excel.
"""

import numpy as np
import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

import config
from evaluation import resumen_metodos

# ── Palette ───────────────────────────────────────────────────
_BLUE_DARK    = "2E5395"
_BLUE_LIGHT   = "DCE6F1"
_GREEN_DARK   = "548235"
_YELLOW       = "FFF2CC"


# ── Style helpers ─────────────────────────────────────────────

def _fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def _font(bold=False, color="000000", size=11):
    return Font(bold=bold, color=color, size=size)

def _center():
    return Alignment(horizontal="center", vertical="center", wrap_text=True)

def _left():
    return Alignment(horizontal="left", vertical="center", wrap_text=True)

def _border():
    s = Side(style="thin")
    return Border(left=s, right=s, top=s, bottom=s)

def _clean(v):
    """Convert nan/inf to None for Excel cells."""
    if v is None:
        return None
    try:
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return v

def _header_cell(cell, text, fill_hex, font_color="FFFFFF", bold=True):
    cell.value = text
    cell.fill = _fill(fill_hex)
    cell.font = _font(bold=bold, color=font_color)
    cell.alignment = _center()
    cell.border = _border()

def _data_cell(cell, value, num_format=None, fill_hex=None):
    cell.value = value
    cell.alignment = _left()
    cell.border = _border()
    if fill_hex:
        cell.fill = _fill(fill_hex)
    if value is not None and num_format:
        cell.number_format = num_format


# ── Public entry point ────────────────────────────────────────

def build_formatted_excel(
    sim_df: pd.DataFrame,
    summary_rows: list,
    output_path: str,
) -> None:
    wb = Workbook()
    _build_summary(wb, sim_df, summary_rows)
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]
    wb.save(output_path)


# ═════════════════════════════════════════════════════════════
#  SUMMARY SHEET
# ═════════════════════════════════════════════════════════════

_COLS_RESUMEN = [
    ("Método",                              "nombre",              None),
    ("Cómo elige el destino",               "destino",             None),
    ("Cómo elige el precio",                "precio",              None),
    ("Escenarios",                          "n_escenarios",            "#,##0"),
    ("Margen medio por ciclo (USD)",        "margen_medio",        "#,##0"),
    ("IC 95% inferior (USD)",               "margen_ic95_low",     "#,##0"),
    ("IC 95% superior (USD)",               "margen_ic95_high",    "#,##0"),
    ("Diferencia vs DRL (USD por ciclo)",   "dif_vs_drl_usd",      '+#,##0;-#,##0;"—"'),
    ("Distancia al máximo teórico (%)",     "gap_ub_im_pct",       '0.0"%"'),
    ("Millas totales por ciclo",            "millas_totales_medias", "#,##0"),
    ("Cargas por debajo del costo (%)",     "cargas_bajo_be_pct",  '0.0"%"'),
    ("Percentil de precio medio (u)",       "u_medio",             "0.00"),
    ("Nota",                                "nota",                None),
]


_COMO_LEER = (
    "CÓMO LEER ESTA HOJA. Cada fila es un método evaluado en los mismos escenarios. En cada ciclo un camión sale de"
    " su ciudad base y debe volver en 77 horas; en cada ciudad el método decide a dónde ir y qué precio ofrecer por"
    " la carga. La carga se gana si el precio ofrecido es menor que el del mejor competidor: un precio más alto "
    "deja más margen, pero se gana menos veces. Margen por ciclo = ingresos de las cargas ganadas − costo de todos "
    "los viajes (con y sin carga); si el camión no vuelve a tiempo se descuentan 3,000 USD. Diferencia vs DRL = "
    "margen del método − margen del DRL en los mismos escenarios (negativa: el DRL gana más). IC 95%: intervalo de "
    "confianza del margen medio. Distancia al máximo teórico: cuánto margen le falta al método para llegar al "
    "máximo esperado de quien conociera de antemano el mercado de todo el ciclo (cargas, tarifas y aceptación de "
    "cada día), pero no la oferta del competidor en cada carga. Percentil de precio medio: promedio del nivel (0.1 "
    "… 0.9) con que el método cotizó; más alto = más caro. Cargas por debajo del costo: ganadas a un precio menor "
    "que el costo por milla. La hoja Comparación indica qué diferencias son estadísticamente significativas.")

_GENERADOR = config.FUENTE_MERCADO != "datos"        # la fuente de los episodios de esta corrida (config.FUENTE_MERCADO)

_TITULO_SIM = (
    "ESCENARIOS DE PRUEBA: un escenario de 30 días por caso, del banco de prueba del generador de mercado (semillas distintas "
    "de las del entrenamiento y la validación). El banco de prueba no se usó para entrenar ni para elegir el modelo."
    if _GENERADOR else
    "ESCENARIOS DE PRUEBA: salidas del 1 al 26 de octubre de 2026, mercados generados con el modelo de "
    "mercado (ajustado solo con junio–agosto). Octubre no se usó para entrenar ni para elegir el modelo.")


def _bloque_resumen(ws, row, titulo, color_oscuro, color_claro, resumen):
    """Escribe la tabla del resumen (con subtítulos por grupo); devuelve la siguiente fila libre."""
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(_COLS_RESUMEN))
    _header_cell(ws.cell(row, 1), titulo, color_oscuro)
    row += 1
    for c, (etiqueta, _, _) in enumerate(_COLS_RESUMEN, 1):
        _header_cell(ws.cell(row, c), etiqueta, color_claro, font_color="000000")
    row += 1
    grupo_actual = None
    for _, r in resumen.iterrows():
        if r.get("grupo") != grupo_actual:
            grupo_actual = r.get("grupo")
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(_COLS_RESUMEN))
            c = ws.cell(row, 1)
            _data_cell(c, grupo_actual)
            c.font = _font(bold=True)
            row += 1
        es_cota = r["metodo"].startswith("UB-")
        for c, (_, col, fmt) in enumerate(_COLS_RESUMEN, 1):
            _data_cell(ws.cell(row, c), _clean(r.get(col)), fmt,
                       fill_hex=_YELLOW if es_cota else None)
        row += 1
    return row + 1


def _bloque_tiempos(ws, row, entrenamiento_s, tabla_b3_s) -> None:
    """Tiempos de cómputo en segundos y en horas, desde la fila `row`. tabla_b3_s None/NaN: la tabla no se calcula."""
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=3)
    _header_cell(ws.cell(row, 1), "TIEMPO DE CÓMPUTO (una sola vez, antes de usar el modelo)", _GREEN_DARK)
    row += 1
    for c, titulo in enumerate(("Proceso", "Segundos", "Horas"), 1):
        _header_cell(ws.cell(row, c), titulo, _BLUE_LIGHT, font_color="000000")
    for metrica, valor, sin_valor in (("Entrenamiento del DRL", entrenamiento_s, None),
                                      ("Cálculo de la tabla de B3", tabla_b3_s, "no se calcula a este tamaño")):
        row += 1
        valor = _clean(valor)
        _data_cell(ws.cell(row, 1), metrica)
        _data_cell(ws.cell(row, 2), sin_valor if valor is None else valor, "#,##0")
        _data_cell(ws.cell(row, 3), None if valor is None else valor / 3600.0, "0.00")


# (método, qué se prepara antes de poder decidir)
_METODOS_TIEMPO = (("DRL", "Entrenamiento de este tamaño"),
                   ("B1", "No necesita preparación"),
                   ("B2", "Su tabla con los valores esperados"),
                   ("B3", "Tabla V de la programación dinámica"))


def agregar_hoja_tiempos(excel_path: str, sim_df: pd.DataFrame, entrenamiento_s: float, equipo: str = "") -> None:
    """Agrega al Excel la hoja 'Tiempos': por método, preparación, evaluación de todos los escenarios y milisegundos
    por decisión, y el cálculo de la cota UB-IM. `entrenamiento_s` es el del DRL a ESTE tamaño (0 = desconocido)."""
    from openpyxl import load_workbook
    wb = load_workbook(excel_path)
    if "Tiempos" in wb.sheetnames:
        del wb["Tiempos"]
    ws = wb.create_sheet("Tiempos")
    cols = (("Método", 12), ("Preparación", 44), ("Preparación (s)", 16), ("Preparación (h)", 16),
            ("Evaluación total (s)", 18), ("Escenarios", 12), ("ms por decisión", 16))
    for c, (titulo, ancho) in enumerate(cols, 1):
        _header_cell(ws.cell(1, c), titulo, _BLUE_DARK)
        ws.column_dimensions[get_column_letter(c)].width = ancho

    def primero(d, col):
        v = d[col].dropna() if col in d else pd.Series(dtype=float)
        return float(v.iloc[0]) if len(v) else None

    row = 2
    for metodo, que in _METODOS_TIEMPO:
        d = sim_df[sim_df["metodo"] == metodo]
        if d.empty:
            prep, evaluacion, n, ms, que = None, None, None, None, "No se calculó a este tamaño"
        else:
            prep = (entrenamiento_s or None) if metodo == "DRL" else primero(d, "t_prep_s")
            evaluacion, n, ms = primero(d, "t_eval_s"), len(d), _clean(d["ms_decision"].mean())
        horas = None if prep is None else prep / 3600.0
        for c, (valor, fmt) in enumerate(((metodo, None), (que, None), (prep, "#,##0.0"), (horas, "0.000"),
                                          (evaluacion, "#,##0.0"), (n, "0"), (ms, "0.000")), 1):
            _data_cell(ws.cell(row, c), valor, fmt)
        row += 1
    ub = primero(sim_df, "t_ub_im_s")
    n_ub = int(sim_df["escenario"].nunique())
    for c, (valor, fmt) in enumerate((("UB-IM", None), ("Cota (no es un método aplicable)", None), (None, None),
                                      (None, None), (ub, "#,##0.0"), (n_ub, "0"), (None, None)), 1):
        _data_cell(ws.cell(row, c), valor, fmt, fill_hex=_YELLOW)

    notas = [f"Equipo de esta evaluación: {equipo}"] if equipo else []
    for nota in notas:
        row += 1
        ws.merge_cells(start_row=row + 1, start_column=1, end_row=row + 1, end_column=len(cols))
        _data_cell(ws.cell(row + 1, 1), nota)
        ws.cell(row + 1, 1).alignment = _left()
        ws.row_dimensions[row + 1].height = 30
    wb.save(excel_path)


def _build_summary(wb, sim_df, summary_rows):
    ws = wb.create_sheet("Resumen")
    sr = summary_rows[0] if summary_rows else {}
    row = 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(_COLS_RESUMEN))
    _data_cell(ws.cell(row, 1), _COMO_LEER)
    ws.row_dimensions[row].height = 110
    row += 2

    row = _bloque_resumen(ws, row, _TITULO_SIM, _BLUE_DARK, _BLUE_LIGHT, resumen_metodos(sim_df))

    _bloque_tiempos(ws, row, sr.get("DRL Training Time (s)"), sr.get("DP Table Time (s)"))

    ws.column_dimensions["A"].width = 34
    for c in range(2, len(_COLS_RESUMEN) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 15
    for c in (2, 3):                                                   # destino y precio
        ws.column_dimensions[get_column_letter(c)].width = 40
    ws.column_dimensions[get_column_letter(len(_COLS_RESUMEN))].width = 26


# Columnas de la evaluación que no van al CSV (las usan el resumen, la hoja de tiempos y la validación del precio).
_FUERA_DEL_CSV = ("pasos", "violacion", "frac_millas_cargadas", "n_cotizaciones", "n_ganadas", "horas_rechazo", "niveles",
                  "n_bajo_be", "ub_im", "t_prep_s", "t_eval_s",
                  "t_ub_im_s")


def guardar_escenarios(sim_df: pd.DataFrame, path: str) -> None:
    """Una fila por (modo, escenario, método) en CSV: ruta, precios y margen de cada episodio."""
    sim_df.drop(columns=[c for c in _FUERA_DEL_CSV if c in sim_df.columns]).to_csv(path, index=False)


# ═════════════════════════════════════════════════════════════
#  RUTAS Y PRECIOS POR ARCO (DRL)
# ═════════════════════════════════════════════════════════════

_DIAS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")

_ETIQUETA_SIM = "Prueba" if _GENERADOR else "Prueba (oct)"

_COMO_LEER_RUTAS = (
    "CÓMO LEER ESTA HOJA. Una fila por tramo de cada ciclo del DRL, en el orden en que se recorre, con una fila de "
    "total al cierre de cada ciclo. Escenario: el caso de prueba, el mismo para todos los métodos: un camión con base "
    + ("en una ciudad que sale un día de un escenario del banco de prueba del generador de mercado. "
       if _GENERADOR else
       "en una ciudad que sale un día de octubre de 2026, en un mercado generado por el modelo de mercado a partir de "
       "ese día. ")
    + "Precios (USD por milla): el precio cotizado es el "
    "precio al que el DRL ganó la carga, el mismo con que se calcula el margen del ciclo. Todos "
    "los precios son percentiles (p10 … p90) de las tarifas publicadas ese día en esa ruta. Costo por milla: diésel "
    "+ costo operativo (el precio mínimo para no perder dinero). Margen del tramo = ingreso − costo (con carga) o "
    "− costo (vacío); el total del ciclo incluye, si no vuelve a tiempo, la penalización de 3,000 USD. "
    "Ofertas perdidas: cotizaciones rechazadas en ese tramo antes de ganar la carga.")


def _hubs(num_nodes: int) -> list:
    """Identificador de hub de cada nodo (columnas de datos/distance.csv, en el orden del modelo)."""
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "distance.csv")
    try:
        return list(pd.read_csv(path, index_col=0, nrows=0).columns[:num_nodes])
    except OSError:
        return [str(n) for n in range(num_nodes)]


def _tabla(ws, row, columnas, filas, color):
    """Encabezado + filas; columnas = [(título, ancho, formato)]; devuelve la siguiente fila libre."""
    for c, (titulo, ancho, _) in enumerate(columnas, 1):
        _header_cell(ws.cell(row, c), titulo, color)
        ws.column_dimensions[get_column_letter(c)].width = ancho
    row += 1
    for valores in filas:
        lineas = 1
        for c, ((_, _, fmt), v) in enumerate(zip(columnas, valores), 1):
            _data_cell(ws.cell(row, c), _clean(v) if not isinstance(v, str) else v, fmt)
            if isinstance(v, str):
                lineas = max(lineas, v.count("\n") + 1)
        ws.row_dimensions[row].height = 15 * lineas + 2
        row += 1
    return row


def agregar_rutas_y_precios(excel_path: str, sim_df: pd.DataFrame) -> None:
    """Agrega al Excel la hoja 'Rutas y precios': una fila por tramo recorrido de cada ciclo del DRL (con su precio
    cotizado, mediana, costo y millas) y una fila de total por ciclo. Requiere la columna `pasos`."""
    from openpyxl import load_workbook
    from config import FECHA_INICIO
    partes = [(_ETIQUETA_SIM, sim_df)]
    partes = [(n, d[d["metodo"] == "DRL"]) for n, d in partes if d is not None and not d.empty and "pasos" in d]
    if not partes:
        return
    N = int(max(max(r) for _, d in partes for r in d["ruta"] if len(r)) + 1)
    hubs = _hubs(N)
    wb = load_workbook(excel_path)
    for nombre in ("Rutas", "Precios por arco", "Rutas y precios"):
        if nombre in wb.sheetnames:
            del wb[nombre]
    ws = wb.create_sheet("Rutas y precios")
    cols = [("Datos", 13, None), ("Escenario", 10, "0"), ("Ciudad base", 9, "0"), ("Salida", 22, None),
            ("Tramo", 9, None), ("Tipo", 11, None), ("Millas", 9, "#,##0"), ("Ofertas perdidas", 9, "0"),
            ("Precio cotizado (USD/mi)", 10, "0.00"), ("Tarifa mediana publicada (USD/mi)", 12, "0.00"),
            ("Costo por milla (USD/mi)", 10, "0.00"), ("Margen del tramo (USD)", 12, "#,##0;-#,##0;0"),
            ("¿Volvió a tiempo?", 10, None)]
    ncol = len(cols)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    _data_cell(ws.cell(1, 1), _COMO_LEER_RUTAS)
    ws.row_dimensions[1].height = 120
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncol)
    _data_cell(ws.cell(2, 1), "Ciudades (nodos): " + " · ".join(f"{n} = hub {h}" for n, h in enumerate(hubs)))
    row = 4
    for c, (titulo, ancho, _) in enumerate(cols, 1):
        _header_cell(ws.cell(row, c), titulo, _BLUE_DARK)
        ws.column_dimensions[get_column_letter(c)].width = ancho
    ws.freeze_panes = ws.cell(row + 1, 1)
    row += 1
    for nombre, d in partes:
        for _, r in d.sort_values("escenario").iterrows():
            dia = _DIAS[int(r["dia_semana"])]
            salida = f"{dia} {(np.datetime64(FECHA_INICIO) + int(r['dia_abs'])).astype(str)}"
            perdidas = {}
            for p in r["pasos"]:
                tramo = (p["desde"], p["hacia"])
                if p["accion"] == "cotiza y pierde":
                    perdidas[tramo] = perdidas.get(tramo, 0) + 1
                    continue
                gana = p["accion"] == "cotiza y gana"
                valores = (nombre, r["escenario"], r["nodo_inicio"], salida, f"{p['desde']}-{p['hacia']}",
                           "Con carga" if gana else "Vacío", p["millas"], perdidas.pop(tramo, 0) if gana else None,
                           p["precio_cotizado_usd_mi"] if gana else None,
                           p["mediana_usd_mi"] if gana else None, p["break_even_usd_mi"] if gana else None,
                           p["reward_usd"], None)
                for c, ((_, _, fmt), v) in enumerate(zip(cols, valores), 1):
                    _data_cell(ws.cell(row, c), _clean(v) if not isinstance(v, str) else v, fmt)
                row += 1
            ruta = "-".join(str(n) for n in r["ruta"]) if len(r["ruta"]) > 1 else "no sale"
            total = (nombre, r["escenario"], r["nodo_inicio"], salida, f"Ciclo {ruta}", f"{r['n_cargas']} cargas",
                     r["millas_totales"], None, None, None, None, r["margen"],
                     "no" if r["violacion"] else "sí")
            for c, ((_, _, fmt), v) in enumerate(zip(cols, total), 1):
                cel = ws.cell(row, c)
                _data_cell(cel, _clean(v) if not isinstance(v, str) else v, fmt, fill_hex=_BLUE_LIGHT)
                cel.font = _font(bold=True)
            row += 1
    wb.save(excel_path)


# ═════════════════════════════════════════════════════════════
#  COMPARACIÓN (significancia de las diferencias)
# ═════════════════════════════════════════════════════════════

_COMO_LEER_COMPARACION = (
    "CÓMO LEER ESTA HOJA. Cada fila compara el margen por ciclo del DRL con el de otro método en los mismos "
    "escenarios (diferencia = DRL − método; positiva: el DRL gana más). IC 95%: intervalo de confianza de la "
    "diferencia media. p-valor: probabilidad de ver una diferencia así si en realidad no hubiera ninguna (prueba de "
    "Wilcoxon, ajustada por comparaciones múltiples con Holm); por debajo de 0.05 la diferencia es significativa.")

_PREGUNTA = {"ruteo": "DRL frente a los métodos de comparación"}


def escribir_comparacion(excel_path: str, pareada: pd.DataFrame) -> None:
    """Hoja 'Comparación' con nombres legibles: una fila por comparación."""
    from openpyxl import load_workbook
    from evaluation import NOMBRE
    sig = [c for c in pareada.columns if c.startswith("significativo")]
    d = pareada.copy()
    wb = load_workbook(excel_path)
    if "Comparación" in wb.sheetnames:
        del wb["Comparación"]
    ws = wb.create_sheet("Comparación", index=1)
    ncol = 9
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    _data_cell(ws.cell(1, 1), _COMO_LEER_COMPARACION)
    ws.row_dimensions[1].height = 62
    cols = [("Datos", 13, None), ("Pregunta", 34, None), ("DRL comparado con", 34, None), ("Escenarios", 10, "#,##0"),
            ("Diferencia media (USD por ciclo)", 13, '+#,##0;-#,##0;0'), ("IC 95% inferior", 11, '+#,##0;-#,##0;0'),
            ("IC 95% superior", 11, '+#,##0;-#,##0;0'), ("p-valor (Holm)", 11, '[<0.0001]"< 0.0001";0.0000'), ("Conclusión", 34, None)]
    filas = []
    for _, r in d.iterrows():
        otro = str(r["comparacion"]).split(" − ", 1)[-1]
        nombre = NOMBRE.get(otro, otro)
        signif = bool(r[sig[0]]) if sig else False
        # La prueba (Wilcoxon, una cola) solo detecta que el DRL gana; si el IC bootstrap queda
        # entero por debajo de 0, el método de comparación es mejor aunque p ≈ 1.
        if signif:
            conclusion = "El DRL gana más" if r["dif_media_usd"] > 0 else "El DRL gana menos"
        elif r["ic95_sup"] < 0:
            conclusion = "El DRL gana menos (el IC 95% queda por debajo de 0)"
        else:
            conclusion = "Sin diferencia significativa"
        filas.append((_ETIQUETA_SIM, _PREGUNTA.get(r["familia"], r["familia"]),
                      nombre, r["n_escenarios"], r["dif_media_usd"], r["ic95_inf"], r["ic95_sup"], r["p_holm"],
                      conclusion))
    _tabla(ws, 3, cols, filas, _GREEN_DARK)
    wb.save(excel_path)
