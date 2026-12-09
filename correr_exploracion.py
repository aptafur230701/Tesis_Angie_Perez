"""
correr_exploracion.py
=====================
Estudio de exploración a 20 nodos con precio aprendido: tres entrenamientos que solo difieren en el coeficiente de
entropía, repartidos entre las GPUs visibles (una corrida por GPU; con dos GPUs, dos a la vez y después la tercera).

    python correr_exploracion.py

Primero calcula una sola vez la tabla de B3 y los baselines (así las corridas en paralelo solo los leen). Cada corrida
es un `python main.py` con su BRAZO: resultados en results/20nodes/<brazo>/ y checkpoints en checkpoints/<brazo>/, sin
tocar los del modelo principal ni los de la ablación del precio. Su salida queda en results/20nodes/<brazo>/salida.log.
Al terminar las tres, las figuras y la tabla quedan en results/20nodes/exploracion/ (figuras_exploracion.py).
Volver a correrlo reentrena las tres y reemplaza sus resultados.
"""

import os
import queue
import subprocess
import sys
import threading

NODOS = 20
RAIZ = os.path.dirname(os.path.abspath(__file__))
_ENTROPIA = ("PPO_ENTROPY_COEF_START", "PPO_ENTROPY_COEF_END",
             "PPO_ENTROPY_COEF_PRECIO_START", "PPO_ENTROPY_COEF_PRECIO_END")
# Coeficientes (destino inicio → fin, precio inicio → fin). None: los de config.py.
CORRIDAS = {
    "expl_actual":           None,
    "expl_annealing_fuerte": ("0.05", "0.001", "0.15", "0.005"),
    "expl_sin_entropia":     ("0", "0", "0", "0"),
}
# Variables heredadas que cambiarían qué hace main.py o con qué coeficientes entrena.
_NO_HEREDAR = _ENTROPIA + ("SOLO_ENTRENAR", "SOLO_BASELINES", "EVAL_ONLY", "BRAZO", "PRECIO", "SEED")


def entorno_corrida(brazo: str, gpu, base: dict) -> dict:
    """Variables de entorno del `python main.py` de una corrida. gpu: índice físico, o None sin GPU."""
    entorno = {k: v for k, v in base.items() if k not in _NO_HEREDAR}
    entorno.update(NODOS=str(NODOS), BRAZO=brazo, PRECIO="aprendido", REGISTRO_EXPLORACION="1",
                   PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if CORRIDAS[brazo] is not None:
        entorno.update(zip(_ENTROPIA, CORRIDAS[brazo]))
    if gpu is not None:
        entorno["CUDA_VISIBLE_DEVICES"] = gpu
    return entorno


def correr_en_gpus(nombres: list, gpus: list, ejecutar) -> dict:
    """ejecutar(nombre, gpu) -> código de salida, para todos los nombres: uno a la vez en cada GPU, y la que se libera
    toma el siguiente. Un fallo no frena a los demás. Devuelve {nombre: código}."""
    cola, codigos = queue.Queue(), {}
    for n in nombres:
        cola.put(n)

    def trabajar(gpu):
        while True:
            try:
                nombre = cola.get_nowait()
            except queue.Empty:
                return
            try:
                codigos[nombre] = ejecutar(nombre, gpu)
            except Exception as e:                       # noqa: BLE001 — una corrida que no arranca no frena el resto
                codigos[nombre] = f"no arrancó ({type(e).__name__}: {e})"

    hilos = [threading.Thread(target=trabajar, args=(g,), daemon=True) for g in gpus]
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

    print(f"Baselines de {NODOS} nodos (una sola vez, antes de las corridas en paralelo)...", flush=True)
    previo = {k: v for k, v in os.environ.items() if k not in _NO_HEREDAR}
    previo.update(NODOS=str(NODOS), SOLO_BASELINES="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if _correr_con_prefijo([sys.executable, main_py], previo, "baselines", []) != 0:
        sys.exit("Los baselines fallaron: no se lanza ninguna corrida.")

    def ejecutar(brazo, gpu):
        salida = []
        entorno = entorno_corrida(brazo, gpu, dict(os.environ))
        entorno.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // len(gpus))))
        print(f">>> {brazo} en la GPU {gpu}", flush=True)
        codigo = _correr_con_prefijo([sys.executable, main_py], entorno, brazo, salida)
        carpeta = os.path.join(RAIZ, "results", f"{NODOS}nodes", brazo)
        os.makedirs(carpeta, exist_ok=True)
        with open(os.path.join(carpeta, "salida.log"), "w", encoding="utf-8") as f:
            f.writelines(salida)
        return codigo

    try:
        codigos = correr_en_gpus(list(CORRIDAS), gpus, ejecutar)
    except BaseException:
        for p in _PROCESOS:                              # no dejar corridas huérfanas en las GPUs
            if p.poll() is None:
                p.terminate()
        raise

    print()
    for nombre in CORRIDAS:
        print(f"  {nombre}: {'OK' if codigos.get(nombre) == 0 else f'ERROR ({codigos.get(nombre)}); ver salida.log'}")
    if any(codigos.get(n) != 0 for n in CORRIDAS):
        sys.exit("Hubo corridas con error: no se hacen las figuras.")

    from figuras_exploracion import generar
    carpeta = os.path.join(RAIZ, "results", f"{NODOS}nodes")
    print(generar(carpeta, list(CORRIDAS)).to_string(index=False))
    print(f"Figuras y tabla en {os.path.join(carpeta, 'exploracion')}")


if __name__ == "__main__":
    main()
