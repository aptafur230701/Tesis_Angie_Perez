"""
generar_banco.py
================
Genera los bancos de escenarios de la fuente "generador" (mercado/fuente_generador.py) ya recortados a los N nodos del DRL.

  python -m mercado.generar_banco --nodos 194 --periodo train,val --regimen entrenamiento [--procesos 8] [--n K]
  python -m mercado.generar_banco --nodos 194 --plan          # tamaños en disco de cada banco, sin generar nada
  python -m mercado.generar_banco --nodos 20,50,100           # varios tamaños: cada escenario se simula una sola vez

Cada escenario se simula con los 194 hubs (analisis_mercado/codigo/escenarios_drl.py, 1,2 s) y se recorta a los primeros N
nodos del orden del DRL (`problem_data.orden_hubs()[:N]`): las cargas, los cuantiles, el LTR, el día de la semana y el día de salida
son los de la red completa; el índice de mercado se calcula entre los 194 y se recorta (como el del DRL con los datos reales),
así que un banco de N nodos es exactamente el recorte del de 194 con las mismas semillas. De cada escenario se guarda además la
suma y la suma de cuadrados del índice de los 194 hubs: con ellas el banco da la desviación del índice de la red completa
(`BancoEscenarios.indice_std_194`), la que normaliza la feature de índice del agente.

Días guardados: el banco de entrenamiento guarda los 30 días (cada episodio arranca en un día al azar). Los de validación y
prueba guardan SOLO la ventana de config.MARKET_DIAS_EPISODIO días que lee cada episodio (los días dia0 … dia0 + D − 1 del
escenario, con el dia0 recortado para que quepan; en el banco queda dia0 = 0): son exactamente los datos que se leerían del banco de
30 días y ocupan D/30 del espacio. La desviación del índice de la red (`ind194_suma`, `ind194_suma2`) sale siempre de los 30 días.

Formato (una carpeta por banco, `banco_<régimen>_<período>_<N>nodos/` dentro de config.BANCOS_DIR): un .npy sin comprimir por arreglo
(loads, cuant, ltr, indice, dow, dia0, semilla, ind194_suma, ind194_suma2), `hechos.npy` (1 = escenario terminado) y `meta.json`.
Sin comprimir para leer con memmap solo la ventana de días que pide cada episodio. Es REANUDABLE (vuelve a llamar y sigue desde los
escenarios sin terminar) y se puede repartir en varios procesos: cada uno escribe filas distintas.

Semillas: entrenamiento 1…K; validación desde 100001; prueba desde 200001 (los mismos en los dos regímenes: se comparan por pares).
La configuración "alterna" no tiene banco de entrenamiento: solo se evalúa con ella.

Solo lee analisis_mercado/ (no lo modifica). Va aparte de `banco()` de escenarios_drl.py porque este acumula todo en la RAM y guarda
un .npz comprimido: a 194 nodos serían decenas de GB.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time

import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)
import numpy as np

import config
from mercado.fuente_generador import PERIODOS, REGIMENES, RAIZ, ruta_banco
from problem_data import orden_hubs

SEMILLA0 = {"train": 1, "val": 100001, "test": 200001}
DIAS = 30
NODOS_RED = 194
_CAMPOS = ("loads", "cuant", "ltr", "indice", "dow", "dia0", "semilla", "ind194_suma", "ind194_suma2")
MARGEN_DISCO = 1.02                      # se exige 2 % más de lo que ocupa el banco


def ruta_directorio(regimen: str, periodo: str, num_nodos: int, carpeta=None) -> str:
    """Carpeta del banco: la ruta .npz de `ruta_banco` sin la extensión."""
    return ruta_banco(regimen, periodo, num_nodos, carpeta)[:-len(".npz")]


def dias_guardados(periodo: str) -> int:
    """Días de cada escenario que guarda el banco del período: todos en entrenamiento; solo la ventana de un episodio en val y test."""
    return DIAS if periodo == "train" else config.MARKET_DIAS_EPISODIO


def _formas(N: int, n: int, dias: int = DIAS) -> dict:
    """{arreglo: (forma, dtype)} del banco de n escenarios de N nodos y `dias` días guardados."""
    return {"loads": ((n, dias, N, N), np.int32), "cuant": ((n, dias, N, N, 6), np.float32), "ltr": ((n, dias, N), np.float64),
            "indice": ((n, dias, N), np.float64), "dow": ((n, dias), np.int64), "dia0": ((n,), np.int32),
            "semilla": ((n,), np.int32), "ind194_suma": ((n,), np.float64), "ind194_suma2": ((n,), np.float64),
            "hechos": ((n,), np.uint8)}


def bytes_banco(num_nodos: int, n: int, dias: int = DIAS) -> int:
    """Bytes que ocupa en disco un banco de n escenarios, num_nodos nodos y `dias` días guardados (los arreglos más ~128 bytes de
    cabecera cada uno)."""
    return sum(math.prod(forma) * np.dtype(dt).itemsize + 128 for forma, dt in _formas(num_nodos, n, dias).values())


def _meta(num_nodos, regimen, periodo, n, semilla0) -> dict:
    return dict(version=2, nodos=[int(x) for x in orden_hubs()[:num_nodos]], regimen=regimen, periodo=periodo, n=int(n),
                dias=dias_guardados(periodo), dias_simulados=DIAS, semilla0=int(semilla0), red_completa=NODOS_RED)


def _libre(carpeta: str) -> int:
    ruta = os.path.abspath(carpeta)
    while not os.path.exists(ruta):
        ruta = os.path.dirname(ruta)
    return shutil.disk_usage(ruta).free


# ── Escritura: cada proceso simula con los 194 hubs y escribe las filas de todos los bancos que comparten ese escenario ──

GB_POR_PROCESO = 1.5        # pico de memoria de un proceso al simular un escenario de 194 hubs (medido: 1,3 GB)
_G = {"fuentes": {}, "mm": {}}


def _ram_libre():
    """Bytes de RAM disponibles, o None si no se pueden saber."""
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def procesos_por_defecto(trabajos: int) -> int:
    """Núcleos de la máquina, limitados por la RAM libre (GB_POR_PROCESO cada proceso) y por el número de trabajos; al menos 1."""
    n = os.cpu_count() or 1
    libre = _ram_libre()
    if libre is not None:
        n = min(n, int(libre // (GB_POR_PROCESO * 1e9)))
    return max(1, min(n, trabajos))


def _fuente(regimen: str):
    """El generador de escenarios (194 hubs) del régimen, creado la primera vez que este proceso lo necesita."""
    if regimen not in _G["fuentes"]:
        sys.path.insert(0, os.path.join(RAIZ, "analisis_mercado", "codigo"))
        from escenarios_drl import FuenteEscenarios
        _G["fuentes"][regimen] = FuenteEscenarios(orden_hubs(), regimen)
    return _G["fuentes"][regimen]


def _memmaps(ruta: str) -> dict:
    """Los arreglos por escenario del banco, abiertos para escribir (una vez por proceso)."""
    if ruta not in _G["mm"]:
        _G["mm"][ruta] = {k: np.load(os.path.join(ruta, f"{k}.npy"), mmap_mode="r+")
                          for k in _CAMPOS if k not in ("ind194_suma", "ind194_suma2")}
    return _G["mm"][ruta]


def _escribir(tarea) -> tuple:
    """tarea = (régimen, i, semilla, días guardados, ((N, ruta), ...)): simula el escenario UNA vez y escribe su fila `i` recortada
    a los N nodos de cada banco. Devuelve (tarea, suma, suma de cuadrados del índice de los 194 hubs)."""
    regimen, i, s, dias, destinos = tarea
    e = _fuente(regimen).escenario(int(s))
    if (e["loads"] < 0).any() or (np.diff(e["cuant"], axis=-1) < 0).any():
        raise ValueError(f"escenario {s}: cargas negativas o cuantiles desordenados")
    if dias == DIAS:
        d0, dia0 = 0, int(e["dia0"])
    else:                                              # solo la ventana que lee el episodio: los mismos días que daría el banco de 30
        d0, dia0 = min(int(e["dia0"]), DIAS - dias), 0
    v = slice(d0, d0 + dias)
    for N, ruta in destinos:
        mm = _memmaps(ruta)
        mm["loads"][i], mm["cuant"][i] = e["loads"][v, :N, :N], e["cuant"][v, :N, :N]
        mm["ltr"][i], mm["indice"][i] = e["ltr"][v, :N], e["indice"][v, :N]
        mm["dow"][i], mm["dia0"][i], mm["semilla"][i] = e["dow"][v], dia0, int(s)
        for a in mm.values():
            a.flush()
    return tarea, float(e["indice"].sum()), float((e["indice"] ** 2).sum())


def generar_lote(bancos, carpeta=None, procesos: int = None, limite_s: float = None, verbose: bool = True) -> int:
    """Genera (o sigue generando) varios bancos de una vez. `bancos`: lista de (num_nodos, periodo, régimen, n[, semilla0]).

    Cada escenario se simula UNA vez (cuesta unos 2 s con los 194 hubs, pese a que luego se recorte) y se escribe en todos los bancos
    del mismo régimen y período que lo piden, sean de 20 o de 194 nodos: pedir varios tamaños cuesta lo de uno. Un solo grupo de
    procesos atiende todos los bancos. Devuelve cuántos escenarios simuló en esta llamada (0 si todo estaba completo).
    procesos: por defecto los núcleos, limitados por la RAM libre (`procesos_por_defecto`). `limite_s`: se detiene tras ese tiempo
    (se vuelve a llamar). Un banco incompleto con otro número de escenarios que el pedido se rehace; completo no se toca."""
    descr = {}
    for b in bancos:
        N, periodo, regimen, n = int(b[0]), b[1], b[2], int(b[3])
        semilla0 = SEMILLA0[periodo] if len(b) < 5 or b[4] is None else int(b[4])
        if periodo not in PERIODOS or regimen not in REGIMENES:
            raise ValueError(f"período {periodo!r} o régimen {regimen!r} desconocido")
        if regimen == "alterna" and periodo == "train":
            raise ValueError("la configuración alterna es solo para evaluar (val, test): no tiene banco de entrenamiento")
        ruta = ruta_directorio(regimen, periodo, N, carpeta)
        meta = _meta(N, regimen, periodo, n, semilla0)
        ya = os.path.exists(os.path.join(ruta, "meta.json"))
        if ya:
            previa = json.load(open(os.path.join(ruta, "meta.json")))
            if previa != meta:
                sin_n = lambda m: {k: v for k, v in m.items() if k != "n"}
                if sin_n(previa) == sin_n(meta) and not np.load(os.path.join(ruta, "hechos.npy")).all():
                    if verbose:
                        print(f"  {os.path.basename(ruta)}: incompleto y de {previa['n']} escenarios (se piden {n}): se rehace", flush=True)
                    shutil.rmtree(ruta)
                    ya = False
                else:
                    raise ValueError(f"{ruta} es de otro banco (nodos, régimen, período, n o semillas distintos): {previa} contra {meta}")
        hechos = np.load(os.path.join(ruta, "hechos.npy")) if ya else np.zeros(n, dtype=np.uint8)
        descr[ruta] = dict(N=N, periodo=periodo, regimen=regimen, n=n, semilla0=semilla0, meta=meta, ya=ya,
                           pendientes=[i for i in range(n) if not hechos[i]])
    descr = {r: d for r, d in descr.items() if d["pendientes"]}
    if not descr:
        return 0

    necesario = sum(bytes_banco(d["N"], d["n"], d["meta"]["dias"]) for d in descr.values() if not d["ya"])
    libre = _libre(carpeta if carpeta is not None else config.BANCOS_DIR)
    if libre < MARGEN_DISCO * necesario:
        raise ValueError(f"no hay disco: los bancos necesitan {necesario / 1e9:.2f} GB y quedan {libre / 1e9:.2f} GB")
    for ruta, d in descr.items():
        if not d["ya"]:
            os.makedirs(ruta, exist_ok=True)
            for k, (forma, dt) in _formas(d["N"], d["n"], d["meta"]["dias"]).items():
                np.lib.format.open_memmap(os.path.join(ruta, f"{k}.npy"), mode="w+", dtype=dt, shape=forma).flush()
            json.dump(d["meta"], open(os.path.join(ruta, "meta.json"), "w"))

    # Un trabajo por (régimen, período, escenario): lo escriben todos los tamaños que lo piden.
    grupos = {}
    for ruta, d in descr.items():
        for i in d["pendientes"]:
            grupos.setdefault((d["regimen"], d["periodo"], i, d["semilla0"] + i), []).append((d["N"], ruta))
    tareas = [(reg, i, s, dias_guardados(per), tuple(dest)) for (reg, per, i, s), dest in sorted(grupos.items())]
    procesos = procesos_por_defecto(len(tareas)) if procesos is None else max(1, min(int(procesos), len(tareas)))
    if verbose:
        print(f"  {len(descr)} banco(s), {len(tareas)} escenarios por simular (~2 s cada uno), {procesos} proceso(s)", flush=True)

    abiertos = {}                                      # ruta → (suma, suma de cuadrados, hechos), en el proceso principal
    t0, hechos_ahora = time.time(), 0

    def terminado(resultado):
        nonlocal hechos_ahora
        (_, i, _, _, destinos), a, b = resultado
        for _, ruta in destinos:
            if ruta not in abiertos:
                abiertos[ruta] = tuple(np.load(os.path.join(ruta, f"{k}.npy"), mmap_mode="r+") for k in ("ind194_suma", "ind194_suma2", "hechos"))
            s1, s2, estado = abiertos[ruta]
            s1[i], s2[i] = a, b
            s1.flush(), s2.flush()
            estado[i] = 1                              # se marca DESPUÉS de escribir la fila: una caída no deja filas a medias
            estado.flush()
        hechos_ahora += 1
        if verbose and (hechos_ahora % 25 == 0 or hechos_ahora == len(tareas)):
            print(f"  {hechos_ahora}/{len(tareas)} escenarios en {time.time() - t0:.0f} s", flush=True)

    if procesos <= 1:
        for t in tareas:
            if limite_s is not None and time.time() - t0 > limite_s:
                break
            terminado(_escribir(t))
    else:
        with mp.get_context("spawn").Pool(procesos) as pool:
            for r in pool.imap_unordered(_escribir, tareas):
                terminado(r)
                if limite_s is not None and time.time() - t0 > limite_s:
                    pool.terminate()
                    break
    return hechos_ahora


def generar(num_nodos: int, periodo: str, regimen: str, n: int, carpeta=None, procesos: int = 1, semilla0: int = None,
            limite_s: float = None, verbose: bool = True) -> int:
    """Genera (o sigue generando) un banco: `generar_lote` con uno solo."""
    return generar_lote([(num_nodos, periodo, regimen, n, semilla0)], carpeta, procesos, limite_s, verbose)


def escenarios_banco(num_nodos: int, periodo: str) -> int:
    """Escenarios por defecto del banco de `periodo` para num_nodos nodos (los de config)."""
    return {"train": config.get_train_scenarios, "val": config.get_val_worlds, "test": config.get_test_worlds}[periodo](num_nodos)


def plan(num_nodos: int, regimenes=REGIMENES, periodos=PERIODOS) -> list:
    """[(régimen, período, n escenarios, bytes)] de los bancos de este tamaño de red."""
    n = {p: escenarios_banco(num_nodos, p) for p in PERIODOS}
    return [(r, p, n[p], bytes_banco(num_nodos, n[p], dias_guardados(p))) for r in regimenes for p in periodos
            if not (r == "alterna" and p == "train")]


def _lista(valor: str, todos: tuple, nombre: str) -> tuple:
    out = todos if valor in ("todos", "ambos") else tuple(x.strip() for x in valor.split(","))
    malos = [x for x in out if x not in todos]
    if malos:
        raise SystemExit(f"{nombre}: {malos} no es válido (usa {', '.join(todos)} o 'todos')")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodos", required=True, help="número de nodos del DRL (los primeros de problem_data.orden_hubs()); varios "
                    "separados por coma (20,50,100): cada escenario se simula una vez para todos los tamaños")
    ap.add_argument("--periodo", default="todos", help="train, val, test (separados por coma) o todos")
    ap.add_argument("--regimen", default="ambos", help="entrenamiento, alterna o ambos (alterna no tiene train)")
    ap.add_argument("--n", type=int, default=None, help="escenarios (por defecto, los de config.get_*_worlds / get_train_scenarios)")
    ap.add_argument("--procesos", type=int, default=None, help="por defecto los núcleos, limitados por la RAM libre (~1,5 GB cada uno)")
    ap.add_argument("--carpeta", default=None, help="por defecto, config.BANCOS_DIR")
    ap.add_argument("--plan", action="store_true", help="solo muestra los tamaños en disco")
    a = ap.parse_args(argv)
    regimenes, periodos = _lista(a.regimen, REGIMENES, "--regimen"), _lista(a.periodo, PERIODOS, "--periodo")
    tamanos = [int(x) for x in a.nodos.split(",")]
    lote, total = [], 0
    for N in tamanos:
        for r, p, n, b in plan(N, regimenes, periodos):
            print(f"  {N:4d} nodos  {r:13s} {p:5s} {a.n or n:5d} escenarios  {b / 1e9:7.2f} GB")
            lote.append((N, p, r, a.n or n))
            total += b
    print(f"  total {total / 1e9:.2f} GB")
    if a.plan:
        return
    print(f"{generar_lote(lote, carpeta=a.carpeta, procesos=a.procesos)} escenarios simulados")


if __name__ == "__main__":
    main()
