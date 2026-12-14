"""Utilidades comunes del análisis exploratorio del mercado spot TL.

Solo lee los datos reales de mercado (CSV diarios y hubs_id.xlsx) y escribe
dentro de la carpeta analisis_mercado/. No modifica ningún archivo del proyecto.

Rutas (se pueden cambiar con variables de entorno):
  TESIS_DIR     raíz del proyecto (por defecto: dos niveles arriba de este archivo)
  ANALISIS_DIR  carpeta de salida (por defecto: analisis_mercado/ dentro del proyecto)
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(os.environ.get("TESIS_DIR", Path(__file__).resolve().parents[2]))
SALIDA = Path(os.environ.get("ANALISIS_DIR", Path(__file__).resolve().parents[1]))
CARPETA_CSV = RAIZ / "datos" / "datos_finales_jun_oct_2026"
HUBS_XLSX = RAIZ / "hubs_id.xlsx"
DISTANCIAS_CSV = RAIZ / "datos" / "distance.csv"

TABLAS = SALIDA / "tablas"
FIGURAS = SALIDA / "figuras"
PROCESADOS = SALIDA / "datos_procesados"
INFORME = SALIDA / "informe"
for _c in (TABLAS, FIGURAS, PROCESADOS, INFORME):
    _c.mkdir(parents=True, exist_ok=True)

# Separación temporal de la tesis.
FIN_EXCLUIDO = pd.Timestamp("2026-06-14")
FIN_ENTRENAMIENTO = pd.Timestamp("2026-08-31")
FIN_VALIDACION = pd.Timestamp("2026-09-30")

# Feriados de EE. UU. dentro de la ventana (4 de julio cae sábado: se observa el viernes 3).
FERIADOS = {
    pd.Timestamp("2026-06-19"): "Juneteenth",
    pd.Timestamp("2026-07-03"): "Independence Day (observado)",
    pd.Timestamp("2026-07-04"): "Independence Day",
    pd.Timestamp("2026-09-07"): "Labor Day",
    pd.Timestamp("2026-10-12"): "Columbus Day",
}

COLUMNAS_NUM = ["load_availability", "distance", "max", "mean", "min", "p90",
                "q1", "q2", "q3", "load_to_truck_ratio", "trucks"]


def periodo(fecha: pd.Series) -> pd.Series:
    """excluido / entrenamiento / validacion / prueba según la fecha."""
    p = np.where(fecha <= FIN_EXCLUIDO, "excluido",
         np.where(fecha <= FIN_ENTRENAMIENTO, "entrenamiento",
         np.where(fecha <= FIN_VALIDACION, "validacion", "prueba")))
    return pd.Series(p, index=fecha.index)


def cargar_distancias() -> pd.DataFrame:
    """Matriz de distancias en millas de `datos/distance.csv`: filas = origen, columnas = destino
    (ids de hub, enteros). No es simétrica; la diagonal (50) no se usa."""
    D = pd.read_csv(DISTANCIAS_CSV, index_col=0)
    D.index, D.columns = D.index.astype(int), D.columns.astype(int)
    return D


def cargar_hubs() -> pd.DataFrame:
    return pd.read_excel(HUBS_XLSX)


def cargar_lane_dia() -> pd.DataFrame:
    """Concatena los CSV diarios. Una fila = una lane (origen→destino) en un día.

    'region' en los CSV es la región del DESTINO. Se agrega 'fecha' (del nombre del
    archivo) y se conserva 'start_date' para verificar que coinciden.
    """
    archivos = sorted(glob.glob(str(CARPETA_CSV / "*.csv")))
    if not archivos:
        raise FileNotFoundError(f"No hay CSV en {CARPETA_CSV}")
    partes = []
    for f in archivos:
        x = pd.read_csv(f)
        x["archivo"] = os.path.basename(f)
        x["fecha"] = pd.Timestamp(os.path.basename(f).split("_")[3])
        partes.append(x)
    df = pd.concat(partes, ignore_index=True)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df = df.rename(columns={"origin": "origen", "destination": "destino",
                            "region": "region_destino"})
    return df
