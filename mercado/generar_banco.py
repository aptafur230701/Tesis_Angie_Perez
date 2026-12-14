"""
generar_banco.py
================
Genera los bancos de escenarios de la fuente "generador" (mercado/fuente_generador.py). Hay UN banco por régimen y período, siempre con
los 194 hubs: cada tamaño de red lee de él sus primeros N nodos (`BancoEscenarios`), así que se genera una sola vez.

  python -m mercado.generar_banco                      # régimen entrenamiento: train, val y test (config.BANCO_ESCENARIOS)
  python -m mercado.generar_banco --regimen alterna    # solo val y test (la configuración alterna no se entrena)
  python -m mercado.generar_banco --plan               # cuántos escenarios y GB ocupa cada banco, sin generar nada
  python -m mercado.generar_banco --procesos 4         # por defecto, los núcleos que la máquina asignó (ver `nucleos_asignados`)

Un escenario es un bloque de 30 días de mercado simulado con los 194 hubs (analisis_mercado/codigo/escenarios_drl.py, ~2 s): cargas,
cuantiles de precio, LTR, índice de mercado y día de la semana, más el día de salida del episodio. Lo único que se recorta al leer es
el número de nodos; el índice se calcula entre los 194 y se recorta, como el del DRL con los datos reales.

Días guardados: el banco de entrenamiento guarda los 30 días (cada episodio arranca en un día al azar). Los de validación y prueba
guardan SOLO la ventana de config.MARKET_DIAS_EPISODIO días que lee cada episodio (los días dia0 … dia0 + D − 1 del escenario; en el
banco queda dia0 = 0): son los datos que se leerían del banco de 30 días y ocupan D/30 del espacio. La desviación del índice de la red
(`indice_std_194` en meta.json) sale siempre de los 30 días de cada escenario.

Formato: una carpeta `banco_<régimen>_<período>_194nodos/` dentro de config.BANCOS_DIR con un .npy sin comprimir por arreglo (loads,
cuant, ltr, indice, dow, dia0, semilla; sin comprimir para leer con memmap solo la ventana que pide cada episodio) y `meta.json`.

Cómo se escribe: los workers solo simulan y devuelven el escenario; el proceso principal es el ÚNICO que escribe, en la carpeta
`<banco>.tmp`. Cuando están los n escenarios escribe meta.json y renombra la carpeta: un banco existe completo o no existe. Si la
generación se interrumpe se vuelve a lanzar: los bancos ya terminados no se tocan y el que quedó a medias se rehace (son minutos).

Semillas: entrenamiento 1…K; validación desde 100001; prueba desde 200001 (las mismas en los dos regímenes: se comparan por pares).

Solo lee analisis_mercado/ (no lo modifica). Va aparte de `banco()` de escenarios_drl.py porque este acumula todo en la RAM y guarda
un .npz comprimido: con los 194 hubs serían decenas de GB.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from contextlib import contextmanager

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np

import config
from mercado.fuente_generador import PERIODOS, RAIZ, RED_COMPLETA, REGIMENES, ruta_banco_unico
from problem_data import orden_hubs

SEMILLA0 = {"train": 1, "val": 100001, "test": 200001}
DIAS = 30                                # días que simula cada escenario
GB_POR_PROCESO = 1.5                     # pico de memoria de un proceso al simular un escenario de 194 hubs (medido: 1,3 GB)
MARGEN_DISCO = 1.02                      # se exige 2 % más de lo que ocupa el banco
_BLAS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS")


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
    return dict(version=3, nodos=[int(x) for x in orden_hubs()], regimen=regimen, periodo=periodo, n=int(n),
                dias=dias_guardados(periodo), dias_simulados=DIAS, semilla0=int(semilla0), red_completa=RED_COMPLETA)


# ── Cuántos procesos ─────────────────────────────────────────────────────────────────────────────────────

def _leer(ruta: str):
    try:
        with open(ruta) as f:
            return f.read().strip()
    except OSError:
        return None


def nucleos_asignados() -> int:
    """Núcleos de CPU que la máquina ASIGNÓ a este proceso, no los que se ven: en un contenedor `os.cpu_count()` da los del servidor
    entero aunque la cuota (cgroup) sea mucho menor, y lanzar un proceso por núcleo visible los ahoga. Orden: SLURM, cuota del cgroup
    (v2: cpu.max; v1: cfs_quota/cfs_period; redondeada hacia abajo), afinidad, `os.cpu_count()`. Es la misma regla de correr_gpu.sh."""
    try:
        return max(1, int(os.environ["SLURM_CPUS_PER_TASK"]))
    except (KeyError, ValueError):
        pass
    v2 = (_leer("/sys/fs/cgroup/cpu.max") or "").split()
    if len(v2) == 2 and v2[0] != "max" and v2[1].isdigit() and int(v2[1]) > 0:
        return max(1, int(v2[0]) // int(v2[1]))
    q, p = _leer("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _leer("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q and p and int(q) > 0 and int(p) > 0:
        return max(1, int(q) // int(p))
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def ram_disponible():
    """Bytes de RAM que se pueden usar: la libre de la máquina, limitada por el límite del cgroup si lo hay. None si no se sabe."""
    try:
        import psutil
        libre = psutil.virtual_memory().available
    except ImportError:
        try:
            libre = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            libre = None
    for limite, uso in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        lim, usado = _leer(limite), _leer(uso)
        if lim and usado and lim.isdigit() and usado.isdigit():
            resto = int(lim) - int(usado)
            libre = resto if libre is None else min(libre, resto)
    return libre


def procesos_por_defecto(trabajos: int) -> int:
    """Núcleos asignados, limitados por la RAM libre (GB_POR_PROCESO cada proceso) y por el número de trabajos; al menos 1."""
    n = nucleos_asignados()
    libre = ram_disponible()
    if libre is not None:
        n = min(n, int(libre // (GB_POR_PROCESO * 1e9)))
    return max(1, min(n, trabajos))


@contextmanager
def _un_hilo_por_proceso():
    """Los workers (spawn) heredan el entorno al arrancar: con un hilo de BLAS por proceso, P procesos no abren P × hilos (el error
    `pthread_create failed` de OpenBLAS). El entorno de este proceso vuelve a ser el de antes al salir."""
    previo = {v: os.environ.get(v) for v in _BLAS}
    os.environ.update({v: "1" for v in _BLAS})
    try:
        yield
    finally:
        for v, x in previo.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


# ── Simulación (en los workers) ──────────────────────────────────────────────────────────────────────────

_G = {"fuentes": {}}


def _fuente(regimen: str):
    """El generador de escenarios (194 hubs) del régimen, creado la primera vez que este proceso lo necesita."""
    if regimen not in _G["fuentes"]:
        sys.path.insert(0, os.path.join(RAIZ, "analisis_mercado", "codigo"))
        from escenarios_drl import FuenteEscenarios
        _G["fuentes"][regimen] = FuenteEscenarios(orden_hubs(), regimen)
    return _G["fuentes"][regimen]


def _simular(tarea) -> tuple:
    """tarea = (banco, régimen, fila, semilla, días guardados). Simula el escenario con los 194 hubs y devuelve
    (banco, fila, arreglos de los días guardados, suma y suma de cuadrados del índice de los 30 días)."""
    k, regimen, i, s, dias = tarea
    e = _fuente(regimen).escenario(int(s))
    if (e["loads"] < 0).any() or (np.diff(e["cuant"], axis=-1) < 0).any():
        raise ValueError(f"escenario {s}: cargas negativas o cuantiles desordenados")
    if dias == DIAS:
        d0, dia0 = 0, int(e["dia0"])
    else:                                              # solo la ventana que lee el episodio: los mismos días que daría el banco de 30
        d0, dia0 = min(int(e["dia0"]), DIAS - dias), 0
    v = slice(d0, d0 + dias)
    fila = dict(loads=e["loads"][v], cuant=e["cuant"][v], ltr=e["ltr"][v], indice=e["indice"][v], dow=e["dow"][v],
                dia0=dia0, semilla=int(s))
    return k, i, fila, float(e["indice"].sum()), float((e["indice"] ** 2).sum())


# ── Escritura (solo el proceso principal) ────────────────────────────────────────────────────────────────

def _libre(carpeta: str) -> int:
    ruta = os.path.abspath(carpeta)
    while not os.path.exists(ruta):
        ruta = os.path.dirname(ruta)
    return shutil.disk_usage(ruta).free


def _sin_std(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if k != "indice_std_194"}


def generar_bancos(pedidos, carpeta=None, procesos: int = None, verbose: bool = True) -> list:
    """Genera los bancos de `pedidos` = [(régimen, período, n escenarios)] (n = None: los de config.BANCO_ESCENARIOS) con un solo grupo
    de procesos. Un banco que ya existe (completo: la carpeta sin `.tmp`) no se toca; si es de otro régimen, período, n o semillas
    es un error. Devuelve las rutas de los bancos generados en esta llamada ([] si estaban todos).
    procesos: por defecto `procesos_por_defecto` (núcleos asignados, limitados por la RAM libre)."""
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
                raise ValueError(f"{ruta} es de otro banco (régimen, período, n o semillas distintos): {_sin_std(previa)} contra {meta}. "
                                 f"Bórralo para generarlo de nuevo")
            continue
        pendientes.append((regimen, periodo, n, ruta, meta))
    if not pendientes:
        return []

    necesario = sum(bytes_banco(n, meta["dias"]) for _, _, n, _, meta in pendientes)
    libre = _libre(carpeta if carpeta is not None else config.BANCOS_DIR)
    if libre < MARGEN_DISCO * necesario:
        raise ValueError(f"no hay disco: los bancos necesitan {necesario / 1e9:.2f} GB y quedan {libre / 1e9:.2f} GB")

    bancos, tareas = [], []
    for k, (regimen, periodo, n, ruta, meta) in enumerate(pendientes):
        tmp = ruta + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)                    # lo que dejó una generación interrumpida
        os.makedirs(tmp)
        mm = {c: np.lib.format.open_memmap(os.path.join(tmp, f"{c}.npy"), mode="w+", dtype=dt, shape=forma)
              for c, (forma, dt) in _formas(n, meta["dias"]).items()}
        bancos.append(dict(tmp=tmp, ruta=ruta, meta=meta, mm=mm, n=n, hechos=0, s1=0.0, s2=0.0))
        tareas += [(k, regimen, i, meta["semilla0"] + i, meta["dias"]) for i in range(n)]
    procesos = procesos_por_defecto(len(tareas)) if procesos is None else max(1, min(int(procesos), len(tareas)))
    if verbose:
        print(f"  {len(bancos)} banco(s), {len(tareas)} escenarios por simular (~2 s cada uno), {procesos} proceso(s)", flush=True)

    t0, hechos = time.time(), 0
    terminados = []

    def terminado(r):
        nonlocal hechos
        k, i, fila, a, b = r
        B = bancos[k]
        for c, v in fila.items():
            B["mm"][c][i] = v
        B["s1"], B["s2"], B["hechos"] = B["s1"] + a, B["s2"] + b, B["hechos"] + 1
        if B["hechos"] == B["n"]:
            terminados.append(_cerrar(B))
            if verbose:
                print(f"  banco listo: {os.path.basename(B['ruta'])}", flush=True)
        hechos += 1
        if verbose and (hechos % 25 == 0 or hechos == len(tareas)):
            print(f"  {hechos}/{len(tareas)} escenarios en {time.time() - t0:.0f} s", flush=True)

    if procesos <= 1:
        for t in tareas:
            terminado(_simular(t))
    else:
        with _un_hilo_por_proceso(), mp.get_context("spawn").Pool(procesos) as pool:
            for r in pool.imap_unordered(_simular, tareas):
                terminado(r)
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


def generar(regimen: str, periodo: str, n: int = None, carpeta=None, procesos: int = 1, verbose: bool = True) -> list:
    """Genera un banco: `generar_bancos` con uno solo."""
    return generar_bancos([(regimen, periodo, n)], carpeta, procesos, verbose)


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
    ap.add_argument("--procesos", type=int, default=None, help="por defecto los núcleos asignados, limitados por la RAM libre (~1,5 GB cada uno)")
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
    print(f"{len(generar_bancos(pedidos, carpeta=a.carpeta, procesos=a.procesos))} banco(s) generados")


if __name__ == "__main__":
    main()
