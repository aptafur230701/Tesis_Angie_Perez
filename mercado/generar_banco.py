"""
generar_banco.py
================
Genera los bancos de escenarios de la fuente "generador" (mercado/fuente_generador.py) ya recortados a los N nodos del DRL.

  python -m mercado.generar_banco --nodos 194 --periodo train,val --regimen entrenamiento [--procesos 8] [--n K]
  python -m mercado.generar_banco --nodos 194 --plan          # tamaños en disco de cada banco, sin generar nada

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


# ── Escritura: cada proceso simula con los 194 hubs y escribe sus filas ──────────────────────────────────────

_G = {}


def _iniciar(regimen: str, ruta: str, N: int, dias: int = DIAS):
    """Inicializa el proceso: el generador con los 194 hubs y el banco abierto para escribir."""
    sys.path.insert(0, os.path.join(RAIZ, "analisis_mercado", "codigo"))
    from escenarios_drl import FuenteEscenarios
    _G["fuente"] = FuenteEscenarios(orden_hubs(), regimen)
    _G["N"], _G["dias"] = N, dias
    _G["mm"] = {k: np.load(os.path.join(ruta, f"{k}.npy"), mmap_mode="r+") for k in _CAMPOS if k not in ("ind194_suma", "ind194_suma2")}


def _escribir(args) -> tuple:
    """Escenario `i` con la semilla `s`: lo simula, lo recorta a N nodos y escribe su fila. Devuelve (i, suma, suma de cuadrados)."""
    i, s = args
    N, dias, mm = _G["N"], _G["dias"], _G["mm"]
    e = _G["fuente"].escenario(int(s))
    if (e["loads"] < 0).any() or (np.diff(e["cuant"], axis=-1) < 0).any():
        raise ValueError(f"escenario {s}: cargas negativas o cuantiles desordenados")
    if dias == DIAS:
        d0, dia0 = 0, int(e["dia0"])
    else:                                              # solo la ventana que lee el episodio: los mismos días que daría el banco de 30
        d0, dia0 = min(int(e["dia0"]), DIAS - dias), 0
    v = slice(d0, d0 + dias)
    mm["loads"][i], mm["cuant"][i] = e["loads"][v, :N, :N], e["cuant"][v, :N, :N]
    mm["ltr"][i], mm["indice"][i] = e["ltr"][v, :N], e["indice"][v, :N]
    mm["dow"][i], mm["dia0"][i], mm["semilla"][i] = e["dow"][v], dia0, int(s)
    for a in mm.values():
        a.flush()
    return i, float(e["indice"].sum()), float((e["indice"] ** 2).sum())


def generar(num_nodos: int, periodo: str, regimen: str, n: int, carpeta=None, procesos: int = 1, semilla0: int = None,
            limite_s: float = None, verbose: bool = True) -> int:
    """Genera (o sigue generando) el banco de n escenarios de `periodo` y `regimen` para num_nodos nodos. Devuelve cuántos
    escenarios generó en esta llamada (0 si ya estaba completo). `limite_s`: se detiene tras ese tiempo (se vuelve a llamar)."""
    if periodo not in PERIODOS or regimen not in REGIMENES:
        raise ValueError(f"período {periodo!r} o régimen {regimen!r} desconocido")
    if regimen == "alterna" and periodo == "train":
        raise ValueError("la configuración alterna es solo para evaluar (val, test): no tiene banco de entrenamiento")
    semilla0 = SEMILLA0[periodo] if semilla0 is None else int(semilla0)
    ruta = ruta_directorio(regimen, periodo, num_nodos, carpeta)
    meta = _meta(num_nodos, regimen, periodo, n, semilla0)
    ya = os.path.exists(os.path.join(ruta, "meta.json"))
    if ya:
        previa = json.load(open(os.path.join(ruta, "meta.json")))
        if previa != meta:
            raise ValueError(f"{ruta} es de otro banco (nodos, régimen, período, n o semillas distintos): {previa} contra {meta}")
        hechos = np.load(os.path.join(ruta, "hechos.npy"))
    else:
        hechos = np.zeros(n, dtype=np.uint8)
    pendientes = [i for i in range(n) if not hechos[i]]
    if not pendientes:
        return 0
    necesario = bytes_banco(num_nodos, n, meta["dias"]) if not ya else 0
    libre = _libre(carpeta if carpeta is not None else config.BANCOS_DIR)
    if libre < MARGEN_DISCO * necesario:
        raise ValueError(f"no hay disco: el banco necesita {necesario / 1e9:.2f} GB y quedan {libre / 1e9:.2f} GB en {carpeta}")
    if not ya:
        os.makedirs(ruta, exist_ok=True)
        for k, (forma, dt) in _formas(num_nodos, n, meta["dias"]).items():
            np.lib.format.open_memmap(os.path.join(ruta, f"{k}.npy"), mode="w+", dtype=dt, shape=forma).flush()
        json.dump(meta, open(os.path.join(ruta, "meta.json"), "w"))
    s1, s2 = (np.load(os.path.join(ruta, f"{k}.npy"), mmap_mode="r+") for k in ("ind194_suma", "ind194_suma2"))
    estado = np.load(os.path.join(ruta, "hechos.npy"), mmap_mode="r+")
    trabajos = [(i, semilla0 + i) for i in pendientes]
    t0, hechos_ahora = time.time(), 0

    def terminado(resultado):
        nonlocal hechos_ahora
        i, a, b = resultado
        s1[i], s2[i] = a, b
        s1.flush(), s2.flush()
        estado[i] = 1                                  # se marca DESPUÉS de escribir la fila: una caída no deja filas a medias
        estado.flush()
        hechos_ahora += 1
        if verbose and (hechos_ahora % 25 == 0 or hechos_ahora == len(trabajos)):
            print(f"  {os.path.basename(ruta)}: {hechos_ahora}/{len(trabajos)} escenarios en {time.time() - t0:.0f} s", flush=True)

    if procesos <= 1:
        _iniciar(regimen, ruta, num_nodos, meta["dias"])
        for t in trabajos:
            if limite_s is not None and time.time() - t0 > limite_s:
                break
            terminado(_escribir(t))
    else:
        with mp.get_context("spawn").Pool(procesos, initializer=_iniciar, initargs=(regimen, ruta, num_nodos, meta["dias"])) as pool:
            for r in pool.imap_unordered(_escribir, trabajos):
                terminado(r)
                if limite_s is not None and time.time() - t0 > limite_s:
                    pool.terminate()
                    break
    return hechos_ahora


def plan(num_nodos: int, regimenes=REGIMENES, periodos=PERIODOS) -> list:
    """[(régimen, período, n escenarios, bytes)] de los bancos de este tamaño de red."""
    n = {"train": config.get_train_scenarios(num_nodos), "val": config.get_val_worlds(num_nodos),
         "test": config.get_test_worlds(num_nodos)}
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
    ap.add_argument("--nodos", type=int, required=True, help="número de nodos del DRL (los primeros de problem_data.orden_hubs())")
    ap.add_argument("--periodo", default="todos", help="train, val, test (separados por coma) o todos")
    ap.add_argument("--regimen", default="ambos", help="entrenamiento, alterna o ambos (alterna no tiene train)")
    ap.add_argument("--n", type=int, default=None, help="escenarios (por defecto, los de config.get_*_worlds / get_train_scenarios)")
    ap.add_argument("--procesos", type=int, default=1)
    ap.add_argument("--carpeta", default=None, help="por defecto, config.BANCOS_DIR")
    ap.add_argument("--plan", action="store_true", help="solo muestra los tamaños en disco")
    a = ap.parse_args(argv)
    regimenes, periodos = _lista(a.regimen, REGIMENES, "--regimen"), _lista(a.periodo, PERIODOS, "--periodo")
    filas = plan(a.nodos, regimenes, periodos)
    total = sum(b for *_, b in filas)
    for r, p, n, b in filas:
        print(f"  {r:13s} {p:5s} {a.n or n:5d} escenarios  {b / 1e9:7.2f} GB")
    print(f"  total {total / 1e9:.2f} GB")
    if a.plan:
        return
    for r, p, n, _ in filas:
        hechos = generar(a.nodos, p, r, a.n or n, carpeta=a.carpeta, procesos=a.procesos)
        print(f"{r} {p}: {hechos} escenarios generados")


if __name__ == "__main__":
    main()
