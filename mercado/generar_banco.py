"""
generar_banco.py
================
Genera los bancos de escenarios de la fuente "generador" (mercado/fuente_generador.py). Hay UN banco por régimen y período, siempre con
los 194 hubs: cada tamaño de red lee de él sus primeros N nodos (`BancoEscenarios`), así que se genera una sola vez.

  python -m mercado.generar_banco                      # régimen entrenamiento: train, val y test (config.BANCO_ESCENARIOS)
  python -m mercado.generar_banco --regimen alterna    # solo val y test (la configuración alterna no se entrena)
  python -m mercado.generar_banco --plan               # cuántos escenarios y GB ocupa cada banco, sin generar nada

Un escenario es un bloque de 30 días de mercado simulado con los 194 hubs: cargas, cuantiles de precio, LTR, índice de mercado y día de la
semana, más el día de salida del episodio. Se simula en la GPU (mercado/generador_gpu.py, el generador de analisis_mercado/ en torch):
varios escenarios a la vez, tantos como quepan en la memoria libre del dispositivo. Lo único que se recorta al leer es el número de nodos;
el índice se calcula entre los 194 y se recorta, como el del DRL con los datos reales.

Días guardados: el banco de entrenamiento guarda los 30 días (cada episodio arranca en un día al azar). Los de validación y prueba
guardan SOLO la ventana de config.MARKET_DIAS_EPISODIO días que lee cada episodio (los días dia0 … dia0 + D − 1 del escenario; en el
banco queda dia0 = 0): son los datos que se leerían del banco de 30 días y ocupan D/30 del espacio. La desviación del índice de la red
(`indice_std_194` en meta.json) sale siempre de los 30 días de cada escenario.

Formato: una carpeta `banco_<régimen>_<período>_194nodos/` dentro de config.BANCOS_DIR con un .npy sin comprimir por arreglo (loads,
cuant, ltr, indice, dow, dia0, semilla; sin comprimir para leer con memmap solo la ventana que pide cada episodio) y `meta.json`.

Cómo se escribe: en la carpeta `<banco>.tmp`; cuando están los n escenarios escribe meta.json y renombra la carpeta: un banco existe completo
o no existe. Si la generación se interrumpe se vuelve a lanzar: los bancos ya terminados no se tocan y el que quedó a medias se rehace.

Semillas: entrenamiento 1…K; validación desde 100001; prueba desde 200001 (las mismas en los dos regímenes: se comparan por pares).
"""
import argparse
import json
import math
import os
import shutil
import time

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np

import config
from mercado.fuente_generador import PERIODOS, RED_COMPLETA, REGIMENES, VERSION_BANCO, ruta_banco_unico
from mercado.generador_gpu import DIAS, GeneradorGPU
from problem_data import orden_hubs

SEMILLA0 = {"train": 1, "val": 100001, "test": 200001}
MARGEN_DISCO = 1.02                      # se exige 2 % más de lo que ocupa el banco


# ── Tamaños ──────────────────────────────────────────────────────────────────────────────────────────────

def dias_guardados(periodo: str) -> int:
    """Días de cada escenario que guarda el banco del período: todos en entrenamiento; solo la ventana de un episodio en val y test."""
    return DIAS if periodo == "train" else config.MARKET_DIAS_EPISODIO


def escenarios_banco(periodo: str) -> int:
    """Escenarios del banco de `periodo` (config.BANCO_ESCENARIOS)."""
    return config.BANCO_ESCENARIOS[periodo]


def _formas(n: int, dias: int) -> dict:
    """{arreglo: (forma, dtype)} del banco de n escenarios con `dias` días guardados."""
    N = RED_COMPLETA
    return {"loads": ((n, dias, N, N), np.int32), "cuant": ((n, dias, N, N, 6), np.float32), "ltr": ((n, dias, N), np.float64),
            "indice": ((n, dias, N), np.float64), "dow": ((n, dias), np.int64), "dia0": ((n,), np.int32),
            "semilla": ((n,), np.int32)}


def bytes_banco(n: int, dias: int) -> int:
    """Bytes que ocupa en disco un banco de n escenarios con `dias` días guardados (los arreglos más ~128 bytes de cabecera cada uno)."""
    return sum(math.prod(forma) * np.dtype(dt).itemsize + 128 for forma, dt in _formas(n, dias).values())


def plan(regimenes=REGIMENES, periodos=PERIODOS) -> list:
    """[(régimen, período, n escenarios, bytes)] de los bancos pedidos (la configuración alterna no tiene banco de entrenamiento)."""
    return [(r, p, escenarios_banco(p), bytes_banco(escenarios_banco(p), dias_guardados(p)))
            for r in regimenes for p in periodos if not (r == "alterna" and p == "train")]


def ruta_directorio(regimen: str, periodo: str, carpeta=None) -> str:
    """Carpeta del banco: la ruta .npz de `ruta_banco_unico` sin la extensión."""
    return ruta_banco_unico(regimen, periodo, carpeta)[:-len(".npz")]


def _meta(regimen: str, periodo: str, n: int, semilla0: int) -> dict:
    return dict(version=VERSION_BANCO, nodos=[int(x) for x in orden_hubs()], regimen=regimen, periodo=periodo, n=int(n),
                dias=dias_guardados(periodo), dias_simulados=DIAS, semilla0=int(semilla0), red_completa=RED_COMPLETA)


# ── Simulación (en el dispositivo) ───────────────────────────────────────────────────────────────────────

_GENERADORES = {}


def _generador(regimen: str) -> GeneradorGPU:
    """El generador de escenarios (194 hubs) del régimen en el dispositivo, creado la primera vez (lee los parámetros y simula la referencia
    del índice)."""
    if regimen not in _GENERADORES:
        _GENERADORES[regimen] = GeneradorGPU(regimen, config.DEVICE, orden_hubs())
    return _GENERADORES[regimen]


def _validar(e: dict, semillas) -> None:
    """Cargas no negativas y cuantiles ordenados en todo el bloque (una sola sincronización)."""
    if bool((e["loads"] < 0).any() | (e["cuant"].diff(dim=-1) < 0).any()):
        raise ValueError(f"escenarios {semillas[0]}…{semillas[-1]}: cargas negativas o cuantiles desordenados")


# ── Escritura ────────────────────────────────────────────────────────────────────────────────────────────

def _libre(carpeta: str) -> int:
    ruta = os.path.abspath(carpeta)
    while not os.path.exists(ruta):
        ruta = os.path.dirname(ruta)
    return shutil.disk_usage(ruta).free


def _sin_std(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if k != "indice_std_194"}


def _escribir_bloque(B: dict, ini: int, e: dict) -> None:
    """Escribe en el banco `B` los escenarios `ini …` del bloque `e` (tensores del dispositivo): solo los días que guarda el banco."""
    dias = B["meta"]["dias"]
    ind = e["indice"].double()
    B["s1"] += float(ind.sum())
    B["s2"] += float((ind ** 2).sum())
    for r in range(len(e["semilla"])):
        if dias == DIAS:
            d0, dia0 = 0, int(e["dia0"][r])
        else:                                          # solo la ventana que lee el episodio: los mismos días que daría el banco de 30
            d0, dia0 = min(int(e["dia0"][r]), DIAS - dias), 0
        v = slice(d0, d0 + dias)
        for c in ("loads", "cuant", "ltr", "indice", "dow"):
            B["mm"][c][ini + r] = e[c][r, v].cpu().numpy()
        B["mm"]["dia0"][ini + r], B["mm"]["semilla"][ini + r] = dia0, int(e["semilla"][r])


def generar_bancos(pedidos, carpeta=None, verbose: bool = True) -> list:
    """Genera los bancos de `pedidos` = [(régimen, período, n escenarios)] (n = None: los de config.BANCO_ESCENARIOS). Un banco que ya
    existe (completo: la carpeta sin `.tmp`) no se toca; si es de otro régimen, período, n o semillas, o de un generador anterior, es un
    error. Devuelve las rutas de los bancos generados en esta llamada ([] si estaban todos)."""
    pendientes = []
    for regimen, periodo, n in pedidos:
        if periodo not in PERIODOS or regimen not in REGIMENES:
            raise ValueError(f"período {periodo!r} o régimen {regimen!r} desconocido")
        if regimen == "alterna" and periodo == "train":
            raise ValueError("la configuración alterna es solo para evaluar (val, test): no tiene banco de entrenamiento")
        n = escenarios_banco(periodo) if n is None else int(n)
        ruta, meta = ruta_directorio(regimen, periodo, carpeta), _meta(regimen, periodo, n, SEMILLA0[periodo])
        if os.path.isdir(ruta):
            previa = json.load(open(os.path.join(ruta, "meta.json")))
            if _sin_std(previa) != meta:
                raise ValueError(f"{ruta} es de otro banco (régimen, período, n, semillas o versión del generador distintos): "
                                 f"{_sin_std(previa)} contra {meta}. Bórralo para generarlo de nuevo")
            continue
        pendientes.append((regimen, periodo, n, ruta, meta))
    if not pendientes:
        return []

    necesario = sum(bytes_banco(n, meta["dias"]) for _, _, n, _, meta in pendientes)
    libre = _libre(carpeta if carpeta is not None else config.BANCOS_DIR)
    if libre < MARGEN_DISCO * necesario:
        raise ValueError(f"no hay disco: los bancos necesitan {necesario / 1e9:.2f} GB y quedan {libre / 1e9:.2f} GB")

    terminados, t0 = [], time.time()
    for regimen, periodo, n, ruta, meta in pendientes:
        tmp = ruta + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)                    # lo que dejó una generación interrumpida
        os.makedirs(tmp)
        mm = {c: np.lib.format.open_memmap(os.path.join(tmp, f"{c}.npy"), mode="w+", dtype=dt, shape=forma)
              for c, (forma, dt) in _formas(n, meta["dias"]).items()}
        B = dict(tmp=tmp, ruta=ruta, meta=meta, mm=mm, n=n, s1=0.0, s2=0.0)
        gen = _generador(regimen)
        bloque = gen.escenarios_por_bloque()
        if verbose:
            print(f"  {os.path.basename(ruta)}: {n} escenarios, de {bloque} en {bloque} en {gen.device}", flush=True)
        for ini in range(0, n, bloque):
            semillas = [meta["semilla0"] + i for i in range(ini, min(ini + bloque, n))]
            e = gen.escenarios(semillas)
            _validar(e, semillas)
            _escribir_bloque(B, ini, e)
            del e
            if verbose:
                print(f"    {min(ini + bloque, n)}/{n} escenarios en {time.time() - t0:.0f} s", flush=True)
        terminados.append(_cerrar(B))
        if verbose:
            print(f"  banco listo: {os.path.basename(ruta)}", flush=True)
    return terminados


def _cerrar(B: dict) -> str:
    """Un banco con todos sus escenarios: se vuelca a disco, se escribe meta.json (con la desviación del índice de la red completa) y
    la carpeta pasa de `.tmp` a su nombre definitivo."""
    while B["mm"]:                                     # vuelca cada memmap y lo suelta antes de renombrar la carpeta (Windows)
        B["mm"].popitem()[1].flush()
    cuenta = B["n"] * DIAS * RED_COMPLETA
    media = B["s1"] / cuenta
    meta = dict(B["meta"], indice_std_194=float(math.sqrt(max(B["s2"] / cuenta - media ** 2, 0.0))))
    with open(os.path.join(B["tmp"], "meta.json"), "w") as f:
        json.dump(meta, f)
    os.replace(B["tmp"], B["ruta"])
    return B["ruta"]


def generar(regimen: str, periodo: str, n: int = None, carpeta=None, verbose: bool = True) -> list:
    """Genera un banco: `generar_bancos` con uno solo."""
    return generar_bancos([(regimen, periodo, n)], carpeta, verbose)


def _lista(valor: str, todos: tuple, nombre: str) -> tuple:
    out = todos if valor in ("todos", "ambos") else tuple(x.strip() for x in valor.split(","))
    malos = [x for x in out if x not in todos]
    if malos:
        raise SystemExit(f"{nombre}: {malos} no es válido (usa {', '.join(todos)} o 'todos')")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regimen", default="entrenamiento", help="entrenamiento, alterna o ambos (alterna no tiene train)")
    ap.add_argument("--periodo", default="todos", help="train, val, test (separados por coma) o todos")
    ap.add_argument("--n", type=int, default=None, help="escenarios por banco (por defecto, los de config.BANCO_ESCENARIOS)")
    ap.add_argument("--carpeta", default=None, help="por defecto, config.BANCOS_DIR")
    ap.add_argument("--plan", action="store_true", help="solo muestra los tamaños en disco")
    a = ap.parse_args(argv)
    regimenes, periodos = _lista(a.regimen, REGIMENES, "--regimen"), _lista(a.periodo, PERIODOS, "--periodo")
    pedidos, total = [], 0
    for r, p, n, b in plan(regimenes, periodos):
        n = a.n or n
        b = bytes_banco(n, dias_guardados(p))
        print(f"  {r:13s} {p:5s} {n:5d} escenarios  {b / 1e9:7.2f} GB")
        pedidos.append((r, p, n))
        total += b
    print(f"  total {total / 1e9:.2f} GB")
    if a.plan:
        return
    print(f"{len(generar_bancos(pedidos, carpeta=a.carpeta))} banco(s) generados")


if __name__ == "__main__":
    main()
