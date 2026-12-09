"""
correr_exploracion.py
=====================
Estudio de exploración y tasa de aprendizaje a 20 nodos con precio aprendido: cinco configuraciones, cada una con dos
semillas (10 entrenamientos).

    python correr_exploracion.py

Cada GPU entrena todas las configuraciones con una semilla: con dos GPUs, la 0 corre las cinco con la 42 y la 1 las
cinco con la 43, a la vez. Con una sola GPU corren las diez, una tras otra. El orden es el mismo en las dos, así que
si la sesión se corta, las semillas llevan avanzadas las mismas configuraciones.

Primero calcula una sola vez la tabla de B3 y los baselines (las corridas en paralelo solo los leen). Cada corrida es
un `python main.py` con su BRAZO: resultados en results/20nodes/<config>_s<semilla>/ y checkpoints en
checkpoints/<config>_s<semilla>/, sin tocar los del modelo principal ni los de la ablación del precio. Su salida queda
en salida.log, en la misma carpeta. Al terminar, las figuras y la tabla quedan en results/20nodes/exploracion/
(figuras_exploracion.py), con las corridas que hayan terminado bien.
Volver a correrlo reentrena todo y reemplaza sus resultados.
"""

import os
import subprocess
import sys
import threading

NODOS = 20
SEMILLAS = (42, 43)            # SEED del entrenamiento (las mismas que usa hpo_optuna para sus semillas)
RAIZ = os.path.dirname(os.path.abspath(__file__))
_ENTROPIA = ("PPO_ENTROPY_COEF_START", "PPO_ENTROPY_COEF_END",
             "PPO_ENTROPY_COEF_PRECIO_START", "PPO_ENTROPY_COEF_PRECIO_END")
# Lo que cada configuración cambia respecto de config.py. Entropía: (destino inicio → fin, precio inicio → fin).
# Tasa de aprendizaje: un tercio y el triple de PPO_LR (0.000279015); el LR del crítico escala con ella.
CONFIGS = {
    "expl_actual":           {},
    "expl_annealing_fuerte": dict(zip(_ENTROPIA, ("0.05", "0.001", "0.15", "0.005"))),
    "expl_sin_entropia":     dict(zip(_ENTROPIA, ("0", "0", "0", "0"))),
    "expl_lr_bajo":          {"PPO_LR": "0.000093005"},
    "expl_lr_alto":          {"PPO_LR": "0.000837045"},
}
# Variables heredadas que cambiarían qué hace main.py o con qué hiperparámetros entrena.
_NO_HEREDAR = _ENTROPIA + ("PPO_LR", "SOLO_ENTRENAR", "SOLO_BASELINES", "EVAL_ONLY", "BRAZO", "PRECIO", "SEED")


def nombre_corrida(config: str, semilla: int) -> str:
    return f"{config}_s{semilla}"


def entorno_corrida(config: str, semilla: int, gpu, base: dict) -> dict:
    """Variables de entorno del `python main.py` de una corrida. gpu: índice físico, o None sin GPU."""
    entorno = {k: v for k, v in base.items() if k not in _NO_HEREDAR}
    entorno.update(NODOS=str(NODOS), BRAZO=nombre_corrida(config, semilla), SEED=str(semilla), PRECIO="aprendido",
                   REGISTRO_EXPLORACION="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    entorno.update(CONFIGS[config])
    if gpu is not None:
        entorno["CUDA_VISIBLE_DEVICES"] = gpu
    return entorno


def colas_por_gpu(gpus: list) -> dict:
    """{gpu: [(config, semilla), ...]}: las semillas se reparten entre las GPUs y cada una lleva todas las
    configuraciones."""
    colas = {g: [] for g in gpus}
    for i, semilla in enumerate(SEMILLAS):
        colas[gpus[i % len(gpus)]] += [(c, semilla) for c in CONFIGS]
    return {g: cola for g, cola in colas.items() if cola}


def correr_en_gpus(colas: dict, ejecutar) -> dict:
    """ejecutar(corrida, gpu) -> código de salida: las colas corren a la vez y cada una en orden. Un fallo no frena a
    las demás. Devuelve {corrida: código}."""
    codigos = {}

    def trabajar(gpu, cola):
        for corrida in cola:
            try:
                codigos[corrida] = ejecutar(corrida, gpu)
            except Exception as e:                       # noqa: BLE001 — una corrida que no arranca no frena el resto
                codigos[corrida] = f"no arrancó ({type(e).__name__}: {e})"

    hilos = [threading.Thread(target=trabajar, args=par, daemon=True) for par in colas.items()]
    for h in hilos:
        h.start()
    for h in hilos:
        while h.is_alive():                              # join con timeout: Ctrl+C sigue funcionando
            h.join(timeout=1.0)
    return codigos


def main() -> None:
    import torch  # noqa: F401  (antes que pandas: en Windows, pandas primero rompe la carga de las DLL de torch)

    from config import gpus_fisicas
    from main import _PROCESOS, _correr_con_prefijo

    gpus = gpus_fisicas()
    if gpus == [None]:
        print("AVISO: no hay GPU. En CPU las corridas tardan demasiado y no sirven como resultado.")
    main_py = os.path.join(RAIZ, "main.py")
    colas = colas_por_gpu(gpus)
    for g, cola in colas.items():
        print(f"GPU {g}: {', '.join(nombre_corrida(*c) for c in cola)}")

    print(f"Baselines de {NODOS} nodos (una sola vez, antes de las corridas en paralelo)...", flush=True)
    previo = {k: v for k, v in os.environ.items() if k not in _NO_HEREDAR}
    previo.update(NODOS=str(NODOS), SOLO_BASELINES="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if _correr_con_prefijo([sys.executable, main_py], previo, "baselines", []) != 0:
        sys.exit("Los baselines fallaron: no se lanza ninguna corrida.")

    def ejecutar(corrida, gpu):
        config, semilla = corrida
        nombre, salida = nombre_corrida(config, semilla), []
        entorno = entorno_corrida(config, semilla, gpu, dict(os.environ))
        entorno.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // len(colas))))
        print(f">>> {nombre} en la GPU {gpu}", flush=True)
        codigo = _correr_con_prefijo([sys.executable, main_py], entorno, nombre, salida)
        carpeta = os.path.join(RAIZ, "results", f"{NODOS}nodes", nombre)
        os.makedirs(carpeta, exist_ok=True)
        with open(os.path.join(carpeta, "salida.log"), "w", encoding="utf-8") as f:
            f.writelines(salida)
        return codigo

    try:
        codigos = correr_en_gpus(colas, ejecutar)
    except BaseException:
        for p in _PROCESOS:                              # no dejar corridas huérfanas en las GPUs
            if p.poll() is None:
                p.terminate()
        raise

    todas = [c for cola in colas.values() for c in cola]
    print()
    for c in todas:
        estado = "OK" if codigos.get(c) == 0 else f"ERROR ({codigos.get(c)}); ver salida.log"
        print(f"  {nombre_corrida(*c)}: {estado}")
    bien = [nombre_corrida(*c) for c in todas if codigos.get(c) == 0]
    if bien:
        from figuras_exploracion import generar
        carpeta = os.path.join(RAIZ, "results", f"{NODOS}nodes")
        print(generar(carpeta, bien).to_string(index=False))
        print(f"Figuras y tabla en {os.path.join(carpeta, 'exploracion')}")
    if len(bien) < len(todas):
        sys.exit(f"{len(todas) - len(bien)} corridas con error: las figuras NO las incluyen.")


if __name__ == "__main__":
    main()
