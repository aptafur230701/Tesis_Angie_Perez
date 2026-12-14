"""
hpo_optuna.py
=============
Búsqueda de hiperparámetros de PPO con Optuna (TPE multivariado + MedianPruner) en 20 nodos, usando todas las GPUs
visibles. El ganador queda en results/<N>nodes/best_ppo_hyperparams.json. main.py no lo lee: para entrenar con él se
copian sus valores a config.py.

Qué se ajusta
-------------
Lo que gobierna cómo aprende la política:

    PPO_LR, PPO_LR_CRITICO_MULT, PPO_CLIP_EPS, PPO_GAE_LAMBDA,
    PPO_ENTROPY_COEF_START, PPO_ENTROPY_COEF_END,
    PPO_ENTROPY_COEF_PRECIO_START, PPO_ENTROPY_COEF_PRECIO_END,
    SELF_CRITICAL_COEF

Qué queda fijo (deliberado)
---------------------------
· Episodios por update (700) y minibatch (512): fijan la forma del update compilado y la memoria de la GPU; el LR y
  las entropías se ajustan para ellos.
· PPO_GRAD_CLIP, PPO_WEIGHT_DECAY, PPO_N_EPOCHS = 4, PPO_GAMMA = 1 (horizonte finito), arquitectura y n_updates.
  Con menos dimensiones, TPE aprende más con los trials que caben en una sesión de 12 h.

Cómo usa las GPUs
-----------------
Trabajadores PERSISTENTES: al arrancar se lanza un subproceso por GPU (`python hpo_optuna.py --worker`, con
CUDA_VISIBLE_DEVICES propio) que vive todo el estudio. Carga los datos, arma el entorno y la validación y compila
(torch.compile + CUDA graphs) UNA sola vez; después recibe trial tras trial por su entrada estándar y entrena cada uno
reusando todo eso (am_training.RecursosEntrenamiento). Los hiperparámetros del HPO entran a lo compilado como tensores
(am_training.coeficientes_ppo): cambiar de trial no recompila. Cada entrenamiento crea su red con la semilla del trial
igual que en un proceso nuevo y copia esos pesos en el sitio a la red ya compilada: es el mismo entrenamiento.

Cada trial entrena sus S semillas A LA VEZ, una por trabajador (--n-semillas, 1 por defecto: cada GPU corre un trial
distinto; con 2 semillas y 2 GPUs, una por GPU y el trial tarda lo que una sola corrida). En cada punto de log cada trabajador manda su val_score y ESPERA la respuesta del
orquestador ("seguir" o "parar"); el orquestador reporta a Optuna la MEDIA entre las semillas del trial y, si se poda,
las detiene en ese mismo punto: el trabajador corta el entrenamiento y queda
libre para el trial siguiente sin perder lo compilado. Si un trabajador muere (error de CUDA, por ejemplo), el trial
queda FAIL y el trabajador se relanza para el siguiente.

--procesos-por-gpu P (default 1) lanza P trabajadores por GPU y corre varios trials a la vez (TPE con "constant liar"
para que los trials simultáneos no propongan lo mismo). Solo conviene si la GPU queda ociosa esperando a la CPU: medir
antes (p. ej. --n-trials 4 con P = 1 y P = 2 y comparar minutos por trial).

Caché de compilación: los trabajadores usan la caché de inductor/AOTAutograd en disco (--cache-compilacion, default
.cache/torchinductor en la raíz). Un trabajador que se relanza, o una sesión nueva que retoma el estudio con
esa carpeta, recupera los kernels ya compilados en vez de generarlos de nuevo.

Objetivo
--------
Cada trial entrena desde cero con --updates-por-trial updates (750 por defecto; el LR coseno y la entropía se recocen
sobre ese presupuesto, y se usan los mismos HP_POR_NODOS del tamaño que en producción, p. ej. LR_FINAL_FRAC) en escenarios
de entrenamiento, y se mide con el val_score de am_training.ValidacionSimulada: margen USD del greedy en los
escenarios fijos de septiembre, con las fallas penalizadas (el criterio con el que se elige el checkpoint). Los escenarios de
prueba (octubre) no se usan nunca aquí.
  · Valor de una semilla: media de sus 3 últimas validaciones (menos ruido que el último punto). Valor del trial:
    media entre semillas. Con una sola semilla (default) el ranking es ruidoso (Henderson et al. 2018): por eso la
    confirmación.
  · Pruning: MedianPruner sobre la media entre semillas, desde el 50 % del presupuesto.
  · El primer trial de un estudio nuevo es la configuración actual de config.py (referencia).

Confirmación
------------
El máximo entre muchos trials cortos y ruidosos favorece al que tuvo suerte. Al terminar la búsqueda, los --confirmar
mejores (5) y la referencia se reentrenan con los updates del entrenamiento real (config.get_n_updates; 2000 a 20 nodos)
y --semillas-confirmacion semillas que la búsqueda no usó (1 por defecto: la 142); gana el de mayor valor medio y es el que queda en
best_ppo_hyperparams.json. Es resumible (confirmacion.json). --confirmar 0 la quita. Con una sola semilla, una ventaja
pequeña entre candidatos puede ser azar del entrenamiento.

Uso
---
  python hpo_optuna.py                       # 50 trials, 20 nodos, semilla 42, confirmación de 5
  python hpo_optuna.py --horas 11.5          # total 11.5 h: la búsqueda deja sitio para la confirmación
  python hpo_optuna.py --n-trials 30 --confirmar 3                  # versión corta
  python hpo_optuna.py --n-trials 1 --confirmar 0                   # medir cuánto tarda un trial
  python hpo_optuna.py --sampler random      # control: TPE debe ganarle con el mismo presupuesto
  python hpo_optuna.py --procesos-por-gpu 2  # 2 trials a la vez (medir antes si conviene)

Resumible: el estudio vive en <salida>/optuna_study.db y al relanzar sigue hasta --n-trials (cuentan los completos y
los podados). Un trial cortado porque la sesión murió se detecta por su heartbeat y se repite con los mismos
hiperparámetros. El nombre del estudio lleva el sampler y el presupuesto por trial: cambiarlos abre un estudio nuevo.

Salida (results/<N>nodes/ por defecto)
--------------------------------------
  optuna_study.db              estudio (SQLite, resumible)
  optuna_trials.csv            todos los trials (se reescribe tras cada uno)
  best_ppo_hyperparams.json    el mejor de la búsqueda hasta el momento y, al final, el ganador de la confirmación
  confirmacion.json            valor de cada candidato confirmado
  optuna_optimization_history.png, optuna_param_importances.png
"""

import torch  # noqa: F401 — antes que pandas: en Windows, al revés, falla la carga de c10.dll

import argparse
from collections import deque
import atexit
import gc
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import optuna

import am_training
import config
from config import SEED, set_seeds, gpus_fisicas

HPO_NUM_NODES = 20   # tamaño en el que se corre el HPO (el primero de transfer_learning.NODE_SEQUENCE)

# Nombres (de config.py / am_training) de los hiperparámetros que salen del HPO.
HP_TUNEADOS = (
    "PPO_LR", "PPO_LR_CRITICO_MULT", "PPO_CLIP_EPS", "PPO_GAE_LAMBDA",
    "PPO_ENTROPY_COEF_START", "PPO_ENTROPY_COEF_END",
    "PPO_ENTROPY_COEF_PRECIO_START", "PPO_ENTROPY_COEF_PRECIO_END",
    "SELF_CRITICAL_COEF",
)

_RAIZ = os.path.dirname(os.path.abspath(__file__))
_MARCA = "@@HPO "             # prefijo de las líneas del protocolo trabajador → orquestador
_PASO_POR_TANDA = 100_000     # separa los pasos reportados de cada tanda de semillas (más semillas que trabajadores)
_ESPERA_FIN_S = 600           # tras "parar", cuánto se espera a que el trabajador cierre su entrenamiento
_FRAC_SIN_PODA = 0.5          # fracción de los updates de un trial antes de la cual no se poda
_SEMILLA_CONFIRMACION = 100   # las semillas de la confirmación son SEED + 100, + 101, …: no vistas en la búsqueda


# ─────────────────────────────────────────────────────────────────────────────
# Hiperparámetros: espacio de búsqueda y aplicación
# ─────────────────────────────────────────────────────────────────────────────

def _a_config(p: dict) -> dict:
    """Parámetros de Optuna (nombres del trial) → nombres de config.py. El final de cada entropía (destino y precio) se
    busca como fracción del inicial (siempre decae)."""
    return {
        "PPO_LR":                 p["ppo_lr"],
        "PPO_LR_CRITICO_MULT":    p["lr_critico_mult"],
        "PPO_CLIP_EPS":           p["ppo_clip_eps"],
        "PPO_GAE_LAMBDA":         p["ppo_gae_lambda"],
        "PPO_ENTROPY_COEF_START": p["entropy_start"],
        "PPO_ENTROPY_COEF_END":   p["entropy_start"] * p["entropy_end_ratio"],
        "PPO_ENTROPY_COEF_PRECIO_START": p["entropy_price_start"],
        "PPO_ENTROPY_COEF_PRECIO_END":   p["entropy_price_start"] * p["entropy_price_end_ratio"],
        "SELF_CRITICAL_COEF":     p["self_critical_coef"],
    }


def _sugerir(trial: optuna.Trial) -> dict:
    """Espacio de búsqueda (contiene la configuración actual de config.py, que es el primer trial). Rangos en torno a
    la literatura de PPO (Schulman et al. 2017; Andrychowicz et al. 2021; Huang et al. 2022). λ no llega a 1
    (retornos Monte Carlo puros)."""
    return _a_config({
        "ppo_lr":                trial.suggest_float("ppo_lr", 3e-5, 5e-4, log=True),
        "lr_critico_mult":       trial.suggest_float("lr_critico_mult", 2.0, 30.0, log=True),
        "ppo_clip_eps":          trial.suggest_float("ppo_clip_eps", 0.1, 0.3),
        "ppo_gae_lambda":        trial.suggest_float("ppo_gae_lambda", 0.90, 0.99),
        "entropy_start":         trial.suggest_float("entropy_start", 0.005, 0.1, log=True),
        "entropy_end_ratio":     trial.suggest_float("entropy_end_ratio", 0.05, 1.0),
        "entropy_price_start":     trial.suggest_float("entropy_price_start", 0.005, 0.15, log=True),
        "entropy_price_end_ratio": trial.suggest_float("entropy_price_end_ratio", 0.05, 1.0),
        "self_critical_coef":    trial.suggest_float("self_critical_coef", 0.0, 1.0),
    })


def _referencia() -> dict:
    """La configuración actual de config.py en nombres de Optuna (primer trial de un estudio nuevo)."""
    return {
        "ppo_lr":                config.PPO_LR,
        "lr_critico_mult":       config.PPO_LR_CRITICO_MULT,
        "ppo_clip_eps":          config.PPO_CLIP_EPS,
        "ppo_gae_lambda":        config.PPO_GAE_LAMBDA,
        "entropy_start":         config.PPO_ENTROPY_COEF_START,
        "entropy_end_ratio":     config.PPO_ENTROPY_COEF_END / config.PPO_ENTROPY_COEF_START,
        "entropy_price_start":     config.PPO_ENTROPY_COEF_PRECIO_START,
        "entropy_price_end_ratio": config.PPO_ENTROPY_COEF_PRECIO_END / config.PPO_ENTROPY_COEF_PRECIO_START,
        "self_critical_coef":    config.SELF_CRITICAL_COEF,
    }


def aplicar_hiperparametros(hps: dict) -> None:
    """Escribe los hiperparámetros en am_training (lo que lee run_am_training) y en config."""
    for name, value in hps.items():
        if name not in HP_TUNEADOS:
            raise KeyError(f"{name} no es un hiperparámetro del HPO ({HP_TUNEADOS})")
        setattr(am_training, name, value)
        setattr(config, name, value)


def _fijar_semilla(semilla: int) -> None:
    """La semilla del entrenamiento en todo lo que la lee: am_training.SEED (rollout y nodos de inicio), config.SEED
    (cabezas con RNG propio: precio y sesgo de aristas) y los generadores globales."""
    am_training.SEED = config.SEED = int(semilla)
    set_seeds(int(semilla))


def _semillas(n: int) -> list:
    """Las n semillas de un trial de la búsqueda: SEED (42), 43, …"""
    return [SEED + i for i in range(n)]


def _semillas_confirmacion(n: int) -> list:
    """Las n semillas de un candidato de la confirmación: 142, 143, …, ninguna usada para elegirlo."""
    return [s + _SEMILLA_CONFIRMACION for s in _semillas(n)]


def _updates_sin_poda(updates: int) -> int:
    return int(_FRAC_SIN_PODA * updates)


def _dir_salida(num_nodes: int) -> str:
    return os.path.join(_RAIZ, "results", f"{num_nodes}nodes")


# ─────────────────────────────────────────────────────────────────────────────
# Trabajador persistente: entrena trial tras trial en la GPU que ve
# ─────────────────────────────────────────────────────────────────────────────
# Protocolo (una línea JSON por mensaje):
#   orquestador → trabajador (stdin):  {"cmd": "entrenar", "seed", "hps", "updates"} | {"cmd": "seguir"} |
#                                      {"cmd": "parar"} | {"cmd": "salir"}
#   trabajador → orquestador (stdout, con _MARCA):  {"tipo": "listo"} | {"tipo": "val", "step", "val"} |
#                                                   {"tipo": "fin", "ok", "segundos"}
# Tras cada "val" el trabajador espera "seguir" o "parar". Cualquier otra línea de stdout es log del entrenamiento.

def _hora() -> str:
    return time.strftime("%H:%M:%S")


def _dur(segundos: float) -> str:
    """Duración legible: 45 s, 7.3 min o 2.15 h."""
    if segundos < 90:
        return f"{segundos:.0f} s"
    if segundos < 5400:
        return f"{segundos / 60:.1f} min"
    return f"{segundos / 3600:.2f} h"


def _emitir(d: dict) -> None:
    sys.stdout.write(_MARCA + json.dumps(d) + "\n")
    sys.stdout.flush()


def _leer_orden() -> dict:
    """Siguiente orden del orquestador; si el orquestador murió (stdin cerrado), el trabajador termina."""
    linea = sys.stdin.readline()
    if not linea:
        raise SystemExit(0)
    return json.loads(linea)


def _worker(args) -> None:
    """Carga datos una vez y entrena cada orden "entrenar" con los mismos RecursosEntrenamiento (entorno, validación,
    compilaciones y red), hasta "salir" o hasta que se cierre su entrada estándar."""
    from mercado.creencia import aplicar_creencia
    from mercado.fuente_generador import adjuntar_fuente
    from mercado.market_process import MarketProcess
    from problem_data import load_matrices

    t0 = time.time()
    am_training.VAL_CHECKS = 20        # valida solo en los puntos de log (n_updates // 20), los que ve el HPO
    time_matrix, _, _, distance_arr, diesel_arr, _, avail_expected_arr, reward_global_p95 = load_matrices(args.num_nodes)
    market_process = MarketProcess(args.num_nodes)
    adjuntar_fuente(market_process)      # config.FUENTE_MERCADO: la misma fuente (y tablas) que main.py
    print(aplicar_creencia(market_process), flush=True)   # y la misma creencia (las features P(ganar) del DRL dependen de ella)
    avail_expected_arr, reward_global_p95 = market_process.tablas_del_agente(distance_arr, diesel_arr, avail_expected_arr,
                                                                             reward_global_p95)
    est_lane = market_process.estadisticas_dow(distance_arr, diesel_arr)
    recursos = am_training.RecursosEntrenamiento()
    print(f"Trabajador listo en {time.time() - t0:.0f} s (dispositivo {config.DEVICE}, "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})", flush=True)
    _emitir({"tipo": "listo", "segundos": time.time() - t0})

    while True:
        orden = _leer_orden()
        if orden.get("cmd") == "salir":
            return
        if orden.get("cmd") != "entrenar":
            continue                   # "seguir"/"parar" atrasados de un trial que ya terminó: no aplican
        t_trial = time.time()
        # Los mismos overrides del tamaño que en producción (p. ej. LR_FINAL_FRAC), salvo lo que propone el trial.
        config.configurar_hp(args.num_nodes)
        for name in HP_TUNEADOS:
            config.HP_OVERRIDES.pop(name, None)
        aplicar_hiperparametros(orden["hps"])
        updates = int(orden["updates"])
        am_training.get_n_updates = lambda n, u=updates: u
        _fijar_semilla(orden["seed"])

        ritmo = {"t": time.time(), "step": 0}      # desde el punto de log anterior (el primero incluye compilar)

        def _cb(step, n_updates, log_entry):
            v = log_entry.get("val_score")
            if v is None:
                return False
            ahora = time.time()
            s_upd = (ahora - ritmo["t"]) / max(1, int(step) - ritmo["step"])
            _emitir({"tipo": "val", "step": int(step), "val": float(v), "s_upd": s_upd})
            orden = _leer_orden()
            ritmo["t"], ritmo["step"] = time.time(), int(step)   # sin contar la espera a la otra semilla
            return orden.get("cmd") == "parar"

        try:
            am_training.run_am_training(
                time_matrix, distance_arr, diesel_arr, args.num_nodes, market_process,
                reward_global_p95=reward_global_p95, avail_expected_arr=avail_expected_arr, est_lane=est_lane,
                trial_callback=_cb, recursos=recursos,
            )
        except SystemExit:
            raise
        except BaseException:          # noqa: BLE001 — el orquestador decide; el estado de CUDA puede estar roto
            traceback.print_exc()
            _emitir({"tipo": "fin", "ok": False, "segundos": time.time() - t_trial})
            sys.stdout.flush()
            os._exit(1)
        gc.collect()                   # optimizadores y tensores del trial (la memoria de los CUDA graphs se queda)
        _emitir({"tipo": "fin", "ok": True, "segundos": time.time() - t_trial})


# ─────────────────────────────────────────────────────────────────────────────
# Orquestador: trabajadores persistentes y trials sobre ellos
# ─────────────────────────────────────────────────────────────────────────────

class _FalloEntrenamiento(Exception):
    """Un trabajador terminó con error: el trial queda FAIL y el estudio sigue."""


class _Trabajador:
    """Un subproceso `--worker` atado a una GPU. Un hilo lee su salida: guarda las últimas líneas del trial en curso y pasa los
    mensajes del protocolo a la cola del trial que lo tiene asignado."""

    def __init__(self, gpu, ranura: int, ctx: dict):
        self.gpu, self.ranura, self.ctx = gpu, ranura, ctx
        self.nombre = f"gpu{gpu if gpu is not None else 'cpu'}_{ranura}"
        self.proceso = None
        self.lock = threading.Lock()
        self.salida = None
        self.destino, self.idx = None, None

    def vivo(self) -> bool:
        return self.proceso is not None and self.proceso.poll() is None

    def arrancar(self) -> None:
        ctx = self.ctx
        entorno = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        entorno.setdefault("OMP_NUM_THREADS", ctx["hilos"])
        # Caché de compilación en disco compartida por los trabajadores (y entre sesiones si la carpeta persiste).
        entorno.setdefault("TORCHINDUCTOR_CACHE_DIR", ctx["cache_compilacion"])
        entorno.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        entorno.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
        if self.gpu is not None:
            entorno["CUDA_VISIBLE_DEVICES"] = self.gpu
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--num-nodes", str(ctx["num_nodes"])]
        self.proceso = subprocess.Popen(cmd, cwd=_RAIZ, env=entorno, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                        bufsize=1)
        threading.Thread(target=self._leer, args=(self.proceso,), daemon=True).start()

    def _leer(self, proceso) -> None:
        for linea in proceso.stdout:
            with self.lock:
                if self.salida is not None:
                    self.salida.append(linea)
                destino, idx = self.destino, self.idx
            if linea.startswith(_MARCA):
                d = json.loads(linea[len(_MARCA):])
                if d["tipo"] == "listo":
                    print(f"[{_hora()}] trabajador {self.nombre}: listo en {d['segundos']:.0f} s "
                          f"(datos, entorno y validación cargados; compila en su primer trial)", flush=True)
                if destino is not None:
                    destino.put((d["tipo"], idx, d))
        codigo = proceso.wait()
        with self.lock:
            destino, idx = self.destino, self.idx
        # Solo si sigue siendo el proceso actual: el aviso tardío de uno ya relanzado no debe tumbar al trial nuevo.
        if destino is not None and proceso is self.proceso:
            destino.put(("muerto", idx, {"codigo": codigo}))

    def asignar(self, destino: queue.Queue, idx: int, salida: deque) -> None:
        """Lo ata a un trial: sus mensajes van a `destino` con el índice `idx` y su salida a `salida`. Lo relanza
        si murió (vuelve a compilar)."""
        with self.lock:
            self.destino, self.idx, self.salida = destino, idx, salida
        if not self.vivo():
            print(f"  (trabajador {self.nombre}: arrancando{' de nuevo' if self.proceso is not None else ''})",
                  flush=True)
            self.arrancar()

    def soltar(self) -> None:
        with self.lock:
            self.destino, self.idx = None, None

    def enviar(self, d: dict) -> bool:
        try:
            self.proceso.stdin.write(json.dumps(d) + "\n")
            self.proceso.stdin.flush()
            return True
        except (OSError, ValueError, AttributeError):   # proceso muerto o stdin cerrado
            return False

    def matar(self) -> None:
        if self.vivo():
            self.proceso.kill()
            try:
                self.proceso.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass

    def cerrar(self) -> None:
        if self.vivo():
            self.enviar({"cmd": "salir"})
            try:
                self.proceso.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.matar()


class _Pool:
    """Trabajadores libres. tomar(n) entrega n a la vez (atómico: dos trials simultáneos no se quedan con la mitad
    cada uno), en GPUs distintas siempre que se pueda."""

    def __init__(self, trabajadores: list):
        self.libres = list(trabajadores)
        self.cond = threading.Condition()

    def tomar(self, n: int) -> list:
        with self.cond:
            while len(self.libres) < n:
                self.cond.wait(timeout=1.0)            # con timeout: Ctrl-C corta también en Windows
            elegidos, gpus = [], set()
            for w in self.libres:
                if len(elegidos) < n and w.gpu not in gpus:
                    elegidos.append(w)
                    gpus.add(w.gpu)
            for w in self.libres:
                if len(elegidos) < n and w not in elegidos:
                    elegidos.append(w)
            for w in elegidos:
                self.libres.remove(w)
            return elegidos

    def devolver(self, trabajadores: list) -> None:
        with self.cond:
            self.libres.extend(trabajadores)
            self.cond.notify_all()


def _final(salida: deque) -> str:
    return "".join(salida) or "(sin salida)"


def _cerrar_tanda(trabajadores: list, ocupados: set, ya_parados: set, cola: queue.Queue) -> None:
    """Deja libres los trabajadores de una tanda: a los que siguen entrenando les manda "parar" (si no se lo mandó ya)
    y espera su "fin"; al que no responde a tiempo lo mata (el próximo trial lo relanza)."""
    for i in ocupados - ya_parados:
        trabajadores[i].enviar({"cmd": "parar"})
    limite = time.time() + _ESPERA_FIN_S
    pendientes = set(ocupados)
    while pendientes and time.time() < limite:
        try:
            tipo, i, _ = cola.get(timeout=1.0)
        except queue.Empty:
            continue
        if tipo in ("fin", "muerto"):
            pendientes.discard(i)
    for i in pendientes:
        print(f"  (trabajador {trabajadores[i].nombre} no cerró su entrenamiento: se mata y se relanzará)", flush=True)
        trabajadores[i].matar()
    for w in trabajadores:
        w.soltar()


def _correr_trial(trial: optuna.Trial, hps: dict, ctx: dict, etiqueta: str = "") -> float:
    """Entrena las semillas del trial en paralelo (tandas de un trabajador por semilla), reporta la media entre
    semillas en cada punto de log y poda en el acto. Devuelve la media entre semillas de la media de sus 3 últimas
    validaciones."""
    semillas, U = ctx["semillas"], ctx["updates"]
    trabajadores = ctx["pool"].tomar(ctx["por_trial"])
    t0 = time.time()
    valor_semilla = {}
    try:
        tandas = [semillas[i:i + len(trabajadores)] for i in range(0, len(semillas), len(trabajadores))]
        for t, tanda in enumerate(tandas):
            ws = trabajadores[:len(tanda)]
            cola = queue.Queue()
            salidas = [deque(maxlen=25) for _ in tanda]
            ocupados, ya_parados = set(), set()
            vals = [dict() for _ in tanda]
            ritmos = [float("nan")] * len(tanda)
            try:
                for i, (w, semilla) in enumerate(zip(ws, tanda)):
                    w.asignar(cola, i, salidas[i])
                    if not w.enviar({"cmd": "entrenar", "seed": semilla, "hps": hps, "updates": U}):
                        raise _FalloEntrenamiento(f"el trabajador {w.nombre} no recibe órdenes")
                    ocupados.add(i)
                while ocupados:
                    try:
                        tipo, i, d = cola.get(timeout=1.0)   # con timeout: Ctrl-C corta también en Windows
                    except queue.Empty:
                        continue
                    if tipo == "listo":
                        continue
                    if tipo == "muerto" or (tipo == "fin" and not d["ok"]):
                        ocupados.discard(i)
                        detalle = f"código {d['codigo']}" if tipo == "muerto" else "excepción"
                        raise _FalloEntrenamiento(f"la semilla {tanda[i]} terminó con error ({detalle}):\n"
                                                  + _final(salidas[i]))
                    if tipo == "fin":
                        ocupados.discard(i)
                        continue
                    paso, v = d["step"], d["val"]
                    vals[i][paso] = v
                    ritmos[i] = d.get("s_upd", float("nan"))
                    if not all(paso in x for x in vals):
                        continue
                    en_paso = [x[paso] for x in vals]
                    media = float(np.mean(en_paso))
                    s_upd = float(np.nanmean(ritmos[:len(tanda)])) if any(map(math.isfinite, ritmos)) else float("nan")
                    hechos = t * U + paso                         # updates hechos por semilla (todas las tandas)
                    total = len(tandas) * U
                    t_trial = time.time() - t0
                    resto = (total - hechos) * s_upd if math.isfinite(s_upd) else float("nan")
                    print(f"[{_hora()}] trial {trial.number}{etiqueta} | update {paso}/{U}"
                          f"{f' (tanda {t + 1}/{len(tandas)})' if len(tandas) > 1 else ''} "
                          f"| val {media:.0f} USD (semillas {', '.join(f'{x:.0f}' for x in en_paso)}) "
                          f"| {s_upd:.2f} s/update | trial {_dur(t_trial)}"
                          f"{f', faltan ~{_dur(resto)}' if math.isfinite(resto) and resto > 0 else ''} "
                          f"| sesión {_dur(time.time() - ctx['t_inicio'])}", flush=True)
                    podar = False
                    if math.isfinite(media):
                        trial.report(media, t * _PASO_POR_TANDA + paso)
                        podar = trial.should_prune()
                    for j in ocupados:
                        ws[j].enviar({"cmd": "parar" if podar else "seguir"})
                    if podar:
                        ya_parados |= ocupados
                        raise optuna.TrialPruned(f"podado en el update {paso} (val {media:.0f} USD)")
            finally:
                _cerrar_tanda(ws, ocupados, ya_parados, cola)
            for semilla, x in zip(tanda, vals):
                ultimos = [x[k] for k in sorted(x)][-3:]
                valor_semilla[semilla] = float(np.mean(ultimos)) if ultimos else float("nan")
    finally:
        ctx["pool"].devolver(trabajadores)

    trial.set_user_attr("val_por_semilla", {str(s): v for s, v in valor_semilla.items()})
    trial.set_user_attr("minutos", (time.time() - t0) / 60)
    return float(np.mean(list(valor_semilla.values())))


def _guardar_estado(study: optuna.Study, out_dir: str, ctx: dict) -> None:
    """Tabla de trials y, si hay alguno completo, el mejor hasta ahora (escritura atómica)."""
    with ctx["lock_salida"]:
        study.trials_dataframe().to_csv(os.path.join(out_dir, "optuna_trials.csv"), index=False)
        completos = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completos:
            return
        best = study.best_trial
        contenido = {
            "hiperparametros": _a_config(best.params), "trial": best.number, "val_score": best.value,
            "val_por_semilla": best.user_attrs.get("val_por_semilla"), "estudio": study.study_name,
            "num_nodes": ctx["num_nodes"], "updates_por_trial": ctx["updates"], "semillas": ctx["semillas"],
            "trials_completos": len(completos),
        }
        _escribir_json(os.path.join(out_dir, "best_ppo_hyperparams.json"), contenido)


# ─────────────────────────────────────────────────────────────────────────────
# Confirmación: los mejores de la búsqueda, reentrenados completos con una semilla nueva
# ─────────────────────────────────────────────────────────────────────────────

class _SinPoda:
    """Lo que _correr_trial usa de un trial, para un entrenamiento de confirmación: no reporta ni poda."""

    def __init__(self, number: int):
        self.number, self.user_attrs = number, {}

    def report(self, valor, paso) -> None:
        pass

    def should_prune(self) -> bool:
        return False

    def set_user_attr(self, nombre, valor) -> None:
        self.user_attrs[nombre] = valor


def _candidatos(study: optuna.Study, k: int) -> list:
    """Los k mejores trials completos de la búsqueda y, si no está entre ellos, el de referencia (config.py)."""
    completos = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    mejores = sorted(completos, key=lambda t: t.value, reverse=True)[:k]
    if any(t.user_attrs.get("referencia") for t in mejores):
        return mejores
    return mejores + [t for t in completos if t.user_attrs.get("referencia")][:1]


def _reserva_confirmacion_s(dur_trial_s: float, updates: int, tandas: int, updates_conf: int, tandas_conf: int,
                            n_candidatos: int, n_jobs: int) -> float:
    """Segundos que tomará la confirmación, a partir de lo que dura un trial completo de la búsqueda: cada candidato
    cuesta dur_trial_s escalado por (updates × tandas), y corren n_jobs candidatos a la vez."""
    por_candidato = dur_trial_s * (updates_conf * tandas_conf) / (updates * tandas)
    return math.ceil(n_candidatos / n_jobs) * por_candidato


def _escribir_json(path: str, contenido: dict) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(contenido, f, indent=2)
    os.replace(path + ".tmp", path)


def _confirmar(study: optuna.Study, out_dir: str, ctx: dict, k: int, updates: int, semillas: list, n_jobs: int,
               correr) -> dict:
    """Reentrena los candidatos (_candidatos) con `updates` updates y las semillas `semillas`, elige el de mayor valor
    medio y lo exporta a best_ppo_hyperparams.json. `correr(trial, hps)` → (valor, valor por semilla) entrena un
    candidato. Cada resultado se guarda en confirmacion.json: al relanzar solo corren los que faltan. Retorna los
    hiperparámetros ganadores ({} si ninguno terminó)."""
    candidatos = _candidatos(study, k)
    path = os.path.join(out_dir, "confirmacion.json")
    clave = {"estudio": study.study_name, "updates": updates, "semillas": list(semillas)}
    hechos = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            guardado = json.load(f)
        if guardado.get("clave") == clave:
            hechos = guardado["candidatos"]
    pendientes = [t for t in candidatos if str(t.number) not in hechos]
    print(f"\n[{_hora()}] Confirmación: {len(candidatos)} candidatos (trials "
          f"{', '.join(str(t.number) for t in candidatos)}), {updates} updates × semillas {list(semillas)}"
          + (f" | {len(candidatos) - len(pendientes)} ya hechos" if len(pendientes) < len(candidatos) else ""),
          flush=True)
    lock = threading.Lock()

    def uno(t):
        try:
            valor, por_semilla = correr(_SinPoda(t.number), _a_config(t.params))
        except _FalloEntrenamiento as e:
            print(f"[aviso] la confirmación del trial {t.number} falló (se repite al relanzar):\n{e}", flush=True)
            return
        with lock:
            hechos[str(t.number)] = {"val": valor, "val_por_semilla": por_semilla, "val_busqueda": t.value}
            _escribir_json(path, {"clave": clave, "candidatos": hechos})
        print(f"== [{_hora()}] confirmación del trial {t.number}: val {valor:.0f} USD "
              f"(en la búsqueda {t.value:.0f})", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ejecutor:
        list(ejecutor.map(uno, pendientes))
    listos = [t for t in candidatos if str(t.number) in hechos and math.isfinite(hechos[str(t.number)]["val"])]
    if not listos:
        print("Ninguna confirmación terminó: queda el mejor de la búsqueda.")
        return {}
    ganador = max(listos, key=lambda t: hechos[str(t.number)]["val"])
    mejores = _a_config(ganador.params)
    _escribir_json(os.path.join(out_dir, "best_ppo_hyperparams.json"), {
        "hiperparametros": mejores, "trial": ganador.number, "val_score": hechos[str(ganador.number)]["val"],
        "val_por_semilla": hechos[str(ganador.number)]["val_por_semilla"], "estudio": study.study_name,
        "num_nodes": ctx["num_nodes"], "updates_por_trial": ctx["updates"], "semillas": ctx["semillas"],
        "confirmacion": {"updates": updates, "semillas": list(semillas),
                         "candidatos": {str(t.number): hechos[str(t.number)] for t in listos},
                         "sin_terminar": [t.number for t in candidatos if t not in listos]},
    })
    print(f"\n{'=' * 70}\n  Ganador de la confirmación: trial #{ganador.number}\n{'=' * 70}")
    for t in sorted(listos, key=lambda t: -hechos[str(t.number)]["val"]):
        print(f"  trial {t.number:>4}{' (config.py)' if t.user_attrs.get('referencia') else '':<12} "
              f"confirmación {hechos[str(t.number)]['val']:7.0f} USD | búsqueda {t.value:7.0f} USD")
    return mejores


def _graficos(study: optuna.Study, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

    for nombre, fn in (("optuna_optimization_history.png", plot_optimization_history),
                       ("optuna_param_importances.png", plot_param_importances)):
        try:
            fn(study)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, nombre), dpi=150)
        except Exception as e:      # noqa: BLE001 — un gráfico que falla no invalida el estudio
            print(f"[aviso] no se pudo generar {nombre}: {e}")
        finally:
            plt.close("all")


def run(num_nodes: int = HPO_NUM_NODES, n_trials: int = 50, updates_por_trial: int = 750,
        n_semillas: int = 1, sampler_name: str = "tpe", horas: float = None, salida: str = None,
        procesos_por_gpu: int = 1, cache_compilacion: str = None, confirmar: int = 5,
        updates_confirmacion: int = None, semillas_confirmacion: int = 1) -> dict:
    """Corre (o continúa) el estudio, confirma los mejores y devuelve los hiperparámetros ganadores (nombres de
    config.py)."""
    from mercado.fuente_generador import verificar_bancos
    from mercado.market_process import asegurar_parametros

    verificar_bancos(num_nodes)      # antes de lanzar nada: están los bancos de la fuente de config.FUENTE_MERCADO
    optuna.logging.set_verbosity(optuna.logging.WARNING)   # el progreso lo imprime este módulo (más corto)
    out_dir = salida or _dir_salida(num_nodes)
    os.makedirs(out_dir, exist_ok=True)
    asegurar_parametros()        # antes de lanzar: ningún subproceso reajusta el proceso de mercado a la vez

    gpus = gpus_fisicas()
    procesos_por_gpu = max(1, int(procesos_por_gpu))
    semillas = _semillas(n_semillas)
    n_trabajadores = len(gpus) * procesos_por_gpu
    por_trial = min(n_semillas, n_trabajadores)          # trabajadores que ocupa cada trial
    n_jobs = max(1, n_trabajadores // por_trial)         # trials a la vez
    confirmar = max(0, int(confirmar))
    U_conf = int(updates_confirmacion or config.get_n_updates(num_nodes))
    semillas_conf = _semillas_confirmacion(semillas_confirmacion)
    por_conf = min(len(semillas_conf), n_trabajadores)
    n_jobs_conf = max(1, n_trabajadores // por_conf)
    tandas = lambda n, por: -(-n // por)
    ctx = {"num_nodes": num_nodes, "updates": updates_por_trial, "semillas": semillas,
           "por_trial": por_trial,
           "hilos": str(max(1, (os.cpu_count() or 2) // n_trabajadores)),
           "cache_compilacion": os.path.abspath(cache_compilacion or os.path.join(_RAIZ, ".cache", "torchinductor")),
           "lock_salida": threading.Lock()}
    os.makedirs(ctx["cache_compilacion"], exist_ok=True)

    storage = optuna.storages.RDBStorage(
        f"sqlite:///{os.path.join(out_dir, 'optuna_study.db')}",
        engine_kwargs={"connect_args": {"timeout": 60}},          # varios hilos escriben (trials simultáneos)
        heartbeat_interval=60, grace_period=300,
        failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=1),
    )
    study_name = f"ppo_hpo_{num_nodes}nodes_{sampler_name}_u{updates_por_trial}_s{n_semillas}"
    if config.FUENTE_MERCADO != "datos":       # otro mercado, otro estudio: no se mezclan los trials con los de días reales
        study_name += f"_{config.FUENTE_MERCADO}"
    if sampler_name == "random":
        sampler = optuna.samplers.RandomSampler(seed=SEED)
    else:
        # multivariate: modela la distribución conjunta (p. ej. LR con clip y con el múltiplo del crítico).
        # constant_liar: con trials simultáneos, los que corren cuentan como malos y TPE no propone lo mismo dos veces.
        sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True, n_startup_trials=10,
                                             constant_liar=n_jobs > 1)
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True, direction="maximize", sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=_updates_sin_poda(updates_por_trial)),
    )
    if not study.trials:
        study.enqueue_trial(_referencia(), user_attrs={"referencia": "config.py"})

    terminados = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    hechos = sum(t.state in terminados for t in study.trials)
    faltan = max(0, n_trials - hechos)
    en_gpu = [g for g in gpus if g is not None]
    print(f"Estudio '{study_name}' ({os.path.relpath(out_dir, _RAIZ)}/optuna_study.db): {hechos} trials "
          f"terminados, faltan {faltan} para llegar a {n_trials}")
    print(f"Por trial: {updates_por_trial} updates × {n_semillas} semillas {semillas} | "
          f"{n_trabajadores} trabajador(es) persistente(s) en {f'las GPUs {en_gpu}' if en_gpu else 'la CPU'} "
          f"({procesos_por_gpu} por GPU) | {n_jobs} trial(s) a la vez, {tandas(n_semillas, por_trial)} tanda(s) "
          f"por trial" + (f" | tope de tiempo {horas} h (con la confirmación)" if horas else ""))
    if confirmar:
        print(f"Después: confirmación de los {confirmar} mejores y de config.py con {U_conf} updates × semillas "
              f"{semillas_conf}")
    print(f"Caché de compilación: {ctx['cache_compilacion']}")
    trabajadores = [_Trabajador(g, p, ctx) for p in range(procesos_por_gpu) for g in gpus]
    if faltan:                            # sin búsqueda pendiente, los arranca la confirmación al asignarles trabajo
        # Todos arrancan ya (en paralelo): importan, cargan datos y arman lo fijo mientras Optuna prepara el trial.
        for w in trabajadores:
            w.arrancar()
    ctx["pool"] = _Pool(trabajadores)

    def _cerrar_todos():
        for w in trabajadores:
            w.cerrar()
    atexit.register(_cerrar_todos)

    t_inicio = time.time()
    ctx["t_inicio"] = t_inicio
    duraciones = []                      # trials completos de esta sesión (para el tope de horas)
    sesion = {"iniciados": 0, "COMPLETE": 0, "PRUNED": 0, "FAIL": 0, "segundos": []}
    lock_sesion = threading.Lock()

    def al_terminar(study_, trial_):
        _guardar_estado(study_, out_dir, ctx)
        seg = trial_.duration.total_seconds() if trial_.duration is not None else float("nan")
        with lock_sesion:
            sesion[trial_.state.name] = sesion.get(trial_.state.name, 0) + 1
            if trial_.state in terminados and math.isfinite(seg):
                sesion["segundos"].append(seg)
            if trial_.state == optuna.trial.TrialState.COMPLETE and math.isfinite(seg):
                duraciones.append(seg)
            n_term = sesion["COMPLETE"] + sesion["PRUNED"]
            prom = float(np.mean(sesion["segundos"])) if sesion["segundos"] else float("nan")
        transcurrido = time.time() - t_inicio
        restantes = max(0, faltan - n_term)
        eta = restantes * prom / n_jobs if math.isfinite(prom) else float("nan")
        valor = f" val {trial_.value:.0f} USD" if trial_.value is not None else ""
        mejor = f" | mejor: #{study_.best_trial.number} ({study_.best_value:.0f} USD)" if any(
            t.state == optuna.trial.TrialState.COMPLETE for t in study_.trials) else ""
        print(f"== [{_hora()}] trial {trial_.number}: {trial_.state.name}{valor} en {_dur(seg)}{mejor}\n"
              f"   sesión: {n_term}/{faltan} terminados ({sesion['COMPLETE']} completos, {sesion['PRUNED']} podados, "
              f"{sesion['FAIL']} fallidos) | transcurrido {_dur(transcurrido)} | promedio {_dur(prom)}/trial"
              + (f" | faltan ~{_dur(eta)} (fin ~{time.strftime('%H:%M', time.localtime(time.time() + eta))})"
                 if math.isfinite(eta) and restantes else ""), flush=True)
        if horas and duraciones:
            reserva = 0.0 if not confirmar else _reserva_confirmacion_s(
                float(np.median(duraciones)), updates_por_trial, tandas(n_semillas, por_trial), U_conf,
                tandas(len(semillas_conf), por_conf), confirmar + 1, n_jobs_conf)
            if transcurrido + max(duraciones) + reserva > horas * 3600:
                print(f"Tope de {horas} h: no alcanza otro trial completo"
                      + (f" más la confirmación (~{_dur(reserva)})" if reserva else "")
                      + "; se detiene la búsqueda (es resumible).")
                study_.stop()

    def objective(trial):
        hps = _sugerir(trial)
        with lock_sesion:
            sesion["iniciados"] += 1
            k = sesion["iniciados"]
        etiqueta = f" ({k}/{faltan} de la sesión)"
        print(f"\n== [{_hora()}] trial {trial.number}{etiqueta} empieza | sesión {_dur(time.time() - t_inicio)}\n   "
              + ", ".join(f"{nombre}={v:.4g}" for nombre, v in hps.items()), flush=True)
        return _correr_trial(trial, hps, ctx, etiqueta)

    def correr_candidato(trial, hps):
        ctx_conf = dict(ctx, updates=U_conf, semillas=semillas_conf, por_trial=por_conf)
        valor = _correr_trial(trial, hps, ctx_conf, " (confirmación)")
        return valor, trial.user_attrs.get("val_por_semilla")

    confirmados = {}
    try:
        if faltan:
            study.optimize(objective, n_trials=faltan, n_jobs=n_jobs, catch=(_FalloEntrenamiento,),
                           callbacks=[al_terminar])
        _guardar_estado(study, out_dir, ctx)
        if confirmar and any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
            confirmados = _confirmar(study, out_dir, ctx, confirmar, U_conf, semillas_conf, n_jobs_conf,
                                     correr_candidato)
    finally:
        _cerrar_todos()

    print(f"\n[{_hora()}] Sesión de HPO: {_dur(time.time() - t_inicio)} | {sesion['COMPLETE']} completos, "
          f"{sesion['PRUNED']} podados, {sesion['FAIL']} fallidos en esta sesión", flush=True)
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print("Ningún trial completo todavía: no hay ganador.")
        return {}
    mejores = confirmados or _a_config(study.best_params)
    print(f"\n{'=' * 70}\n  Mejor trial de la búsqueda: #{study.best_trial.number}  (val_score = {study.best_value:.2f} "
          f"USD)\n  Hiperparámetros exportados ({'ganador de la confirmación' if confirmados else 'mejor de la búsqueda'}):"
          f"\n{'=' * 70}")
    for k, v in mejores.items():
        print(f"  {k:24s} = {v:.6g}")
    print(f"Guardados en {os.path.relpath(out_dir, _RAIZ)}/best_ppo_hyperparams.json: para entrenar con ellos, cópialos a config.py.")
    _graficos(study, out_dir)
    return mejores


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-nodes", type=int, default=HPO_NUM_NODES)
    p.add_argument("--n-trials", type=int, default=50, help="Trials terminados (completos o podados) a alcanzar")
    p.add_argument("--updates-por-trial", type=int, default=750)
    p.add_argument("--n-semillas", type=int, default=1,
                   help="Semillas por trial, en paralelo (una por trabajador) y promediadas")
    p.add_argument("--sampler", type=str, default="tpe", choices=["tpe", "random"],
                   help="'random' sirve de control: si TPE no le gana con el mismo presupuesto, domina el ruido")
    p.add_argument("--horas", type=float, default=None,
                   help="Tope total, con la confirmación: la búsqueda deja de empezar trials cuando no cabe otro más la "
                        "confirmación (p. ej. 11.5 en Kaggle)")
    p.add_argument("--confirmar", type=int, default=5,
                   help="Mejores trials (más config.py) que se reentrenan completos para elegir; 0 = sin confirmación")
    p.add_argument("--updates-confirmacion", type=int, default=None,
                   help="Updates de la confirmación. Default: los del entrenamiento del tamaño (config.get_n_updates)")
    p.add_argument("--semillas-confirmacion", type=int, default=1,
                   help="Semillas por candidato confirmado (142, 143, …: no vistas en la búsqueda)")
    p.add_argument("--salida", type=str, default=None, help="Carpeta del estudio. Default: results/<N>nodes")
    p.add_argument("--procesos-por-gpu", type=int, default=1,
                   help="Trabajadores por GPU; > 1 corre varios trials a la vez (medir antes si conviene)")
    p.add_argument("--cache-compilacion", type=str, default=None,
                   help="Carpeta de la caché de torch.compile. Default: .cache/torchinductor en la raíz")
    # Uso interno (lo lanza el orquestador): un trabajador persistente.
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.worker:
        _worker(args)
    else:
        run(num_nodes=args.num_nodes, n_trials=args.n_trials, updates_por_trial=args.updates_por_trial,
            n_semillas=args.n_semillas, sampler_name=args.sampler, horas=args.horas, salida=args.salida,
            procesos_por_gpu=args.procesos_por_gpu,
            cache_compilacion=args.cache_compilacion, confirmar=args.confirmar,
            updates_confirmacion=args.updates_confirmacion, semillas_confirmacion=args.semillas_confirmacion)
