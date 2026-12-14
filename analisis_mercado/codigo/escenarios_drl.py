"""Escenarios del generador de mercado en el formato que lee el DRL (una red de N nodos), con la configuración base o la alterna.
Un escenario es un bloque de 30 días simulado; el DRL usa uno por episodio y arranca en un día sorteado dentro de él.
Por escenario se sortea todo con la semilla: `u_tarifa`, `u_cargas`, `u_nivel`, el día de la semana en que empieza el bloque (uniforme en los 7)
y el día de salida del episodio dentro del bloque (uniforme); como el bloque empieza en un día de la semana sorteado, el día de la semana de la salida
también es uniforme. La misma semilla da los mismos sorteos en las dos configuraciones (números aleatorios comunes), de modo que se pueden comparar por pares.

  from escenarios_drl import FuenteEscenarios
  fuente = FuenteEscenarios(nodos=hub_ids_en_el_orden_del_DRL, regimen="entrenamiento")   # o "alterna"
  e = fuente.escenario(semilla)

`e` es un diccionario de arreglos de numpy (D = 30 días, N nodos, i = origen, j = destino):
  loads   (D, N, N) int32    cargas publicadas de la lane i→j
  cuant   (D, N, N, 6) f32   cuantiles de precio [min, q1, q2, q3, p90, max], ordenados; en una lane-día sin cargas, el de su día más cercano con cargas
                             del bloque (0 si no tuvo cargas en todo el bloque)
  ltr     (D, N) f64         LTR del hub i (nivel del hub más ruido; no depende de las cargas de la red)
  indice  (D, N) f64         índice de mercado del hub i: promedio sobre sus lanes salientes de (tarifa media − media de la lane), menos el promedio de los nodos
  dow     (D,) int64         día de la semana de cada día del bloque (lunes = 0)
  dia0    int                día de salida del episodio dentro del bloque
  y los parámetros sorteados: semilla, regimen, u_tarifa, u_cargas, u_nivel_volumen, u_nivel_tarifa
Un escenario cuesta cerca de 1 s (se simulan los 194 hubs y se recortan los N nodos). Para entrenar conviene un banco generado de antemano: `python escenarios_drl.py banco ...`.
Solo lee `insumos_generador/`; no toca nada del simulador del DRL."""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from comun import SALIDA
from generador_mercado import GeneradorMercado

COLS_Q = ["min", "q1", "q2", "q3", "p90", "max"]
LUNES_BASE = pd.Timestamp("2026-08-03")          # un lunes; el bloque empieza `dow0` días después
DIAS_EPISODIO = 6                                 # días de mercado que puede tocar un episodio de 77 h (el de salida y 5 más)
REFERENCIA = 90_001                               # semilla de la simulación de referencia del índice


class FuenteEscenarios:
    def __init__(self, nodos, regimen="entrenamiento", dias=30, calentamiento=20, dias_episodio=DIAS_EPISODIO):
        if regimen not in ("entrenamiento", "alterna"):
            raise ValueError("regimen debe ser 'entrenamiento' o 'alterna'")
        self.nodos = np.asarray(nodos, dtype=np.int64)
        self.regimen, self.dias, self.calentamiento, self.dias_episodio = regimen, dias, calentamiento, dias_episodio
        self.g = GeneradorMercado()
        if regimen == "alterna":
            from regimen_sep_oct import aplicar
            aplicar(self.g)
        hubs = list(self.g.hubs)
        faltan = [h for h in self.nodos if h not in hubs]
        if faltan:
            raise ValueError(f"hubs que no están en el generador: {faltan}")
        self.pos = np.full(int(max(hubs)) + 1, -1, dtype=np.int64)
        self.pos[self.nodos] = np.arange(len(self.nodos))
        self._referencia()

    def _referencia(self):
        """Media de la tarifa media de cada lane y universo de lanes, de una simulación de 78 días del régimen de entrenamiento en el escenario típico."""
        g0 = GeneradorMercado()
        g0.fijar_episodio_tipico()
        L = g0.simular(REFERENCIA, dias=78)["lanes"]
        L = L[L["periodo"] == "replica"]
        N = len(self.nodos)
        i, j = self.pos[L["origin"].to_numpy()], self.pos[L["destination"].to_numpy()]
        ok = (i >= 0) & (j >= 0) & (i != j)
        suma, cuenta = np.zeros((N, N)), np.zeros((N, N))
        np.add.at(suma, (i[ok], j[ok]), L["mean"].to_numpy()[ok])
        np.add.at(cuenta, (i[ok], j[ok]), 1.0)
        self.media_lane = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), 0.0)
        self.universo = cuenta > 0
        sin = np.flatnonzero(self.universo.sum(axis=1) == 0)
        if len(sin):
            raise ValueError(f"nodos sin lanes salientes en el universo: {self.nodos[sin].tolist()}")

    def escenario(self, semilla):
        N, D = len(self.nodos), self.dias
        rng = np.random.default_rng([int(semilla), 20261210])        # sorteos propios de la fuente, aparte de los del generador
        dow0 = int(rng.integers(7))
        dia0 = int(rng.integers(0, D - self.dias_episodio + 1))
        ut, uc, un_v, un_t = rng.random(), rng.random(), rng.random(), rng.random()
        inicio = LUNES_BASE + pd.Timedelta(days=dow0)
        o = self.g.simular(int(semilla), dias=D, calentamiento=self.calentamiento, fecha_inicio=str(inicio.date()),
                           u_tarifa=ut, u_cargas=uc, u_nivel=(un_v, un_t))
        L, H = o["lanes"], o["hubs"]
        L = L[L["periodo"] == "replica"]
        i, j = self.pos[L["origin"].to_numpy()], self.pos[L["destination"].to_numpy()]
        ok = (i >= 0) & (j >= 0) & (i != j)
        d = (L["fecha"] - inicio).dt.days.to_numpy()
        loads = np.zeros((D, N, N), dtype=np.int32)
        cuant = np.full((D, N, N, 6), np.nan, dtype=np.float32)
        rate = np.full((D, N, N), np.nan)
        dd, ii, jj = d[ok], i[ok], j[ok]
        loads[dd, ii, jj] = np.rint(L["load_availability"].to_numpy()[ok]).astype(np.int32)
        cuant[dd, ii, jj] = L[COLS_Q].to_numpy(dtype=np.float32)[ok]
        rate[dd, ii, jj] = L["mean"].to_numpy()[ok]
        cuant = np.sort(cuant, axis=-1)
        cuant = self._rellenar(cuant, loads)
        Hh = H[(H["periodo"] == "replica") & (self.pos[H["origen"].to_numpy()] >= 0)]
        ltr = np.zeros((D, N))
        ltr[(Hh["fecha"] - inicio).dt.days.to_numpy(), self.pos[Hh["origen"].to_numpy()]] = Hh["ltr"].to_numpy()
        desvio = np.nan_to_num(rate - self.media_lane[None]) * self.universo[None]
        bruto = desvio.sum(axis=2) / self.universo.sum(axis=1)[None]
        indice = bruto - bruto.mean(axis=1, keepdims=True)
        dow = (dow0 + np.arange(D)) % 7
        return dict(loads=loads, cuant=cuant, ltr=ltr, indice=indice, dow=dow.astype(np.int64), dia0=dia0, semilla=int(semilla),
                    regimen=self.regimen, u_tarifa=ut, u_cargas=uc, u_nivel_volumen=un_v, u_nivel_tarifa=un_t)

    @staticmethod
    def _rellenar(cuant, loads):
        """Donde no hay cargas, el cuantil del día más cercano con cargas de la misma lane (0 si no hubo en todo el bloque)."""
        D = cuant.shape[0]
        con = loads > 0
        dias = np.arange(D)[:, None, None]
        ant = np.maximum.accumulate(np.where(con, dias, -1), axis=0)
        sig = np.minimum.accumulate(np.where(con, dias, 10 ** 6)[::-1], axis=0)[::-1]
        dist_a, dist_s = np.where(ant >= 0, dias - ant, 10 ** 6), np.where(sig < 10 ** 6, sig - dias, 10 ** 6)
        cerca = np.where(dist_a <= dist_s, ant, sig)
        hay = (ant >= 0) | (sig < 10 ** 6)
        cerca = np.where(hay, cerca, 0)
        N = cuant.shape[1]
        res = cuant[cerca, np.arange(N)[None, :, None], np.arange(N)[None, None, :]]
        return np.where(hay[..., None], res, 0.0).astype(np.float32)


def banco(n, semilla0, nodos, regimen, salida, limite_s=150):
    """Genera `n` escenarios (semillas semilla0 … semilla0+n−1) y los guarda juntos en un .npz comprimido, apilados en la primera dimensión. Es reanudable:
    si el archivo existe, sigue desde la primera semilla que falta. Se detiene a los `limite_s` segundos y se vuelve a llamar."""
    fuente = FuenteEscenarios(nodos, regimen)
    claves = ["loads", "cuant", "ltr", "indice", "dow", "dia0", "semilla", "u_tarifa", "u_cargas", "u_nivel_volumen", "u_nivel_tarifa"]
    previo = {}
    if salida.exists():
        z = np.load(salida)
        if str(z["regimen"]) != regimen or not np.array_equal(z["nodos"], fuente.nodos):
            raise ValueError(f"{salida} es de otro régimen u otros nodos: use otro archivo")
        previo = {k: list(z[k]) for k in claves}
    hechas = len(previo.get("semilla", []))
    acum = {k: previo.get(k, []) for k in claves}
    t0 = time.time()
    for s in range(semilla0 + hechas, semilla0 + n):
        if time.time() - t0 > limite_s:
            break
        e = fuente.escenario(s)
        for k in claves:
            acum[k].append(e[k])
    np.savez_compressed(salida, nodos=fuente.nodos, regimen=np.array(regimen), **{k: np.asarray(v) for k, v in acum.items()})
    print(f"{len(acum['semilla'])} de {n} escenarios en {salida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["banco"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--semilla0", type=int, default=1)
    ap.add_argument("--regimen", default="entrenamiento", choices=["entrenamiento", "alterna"])
    ap.add_argument("--nodos", required=True, help="hub_id separados por coma, en el orden de nodos del DRL; o la ruta de un archivo con uno por línea")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    if "," in a.nodos or a.nodos.isdigit():
        nodos = [int(x) for x in a.nodos.split(",")]
    else:
        nodos = [int(x) for x in open(a.nodos).read().split()]
    from pathlib import Path
    banco(a.n, a.semilla0, nodos, a.regimen, Path(a.salida))
