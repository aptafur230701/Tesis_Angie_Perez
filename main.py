"""
main.py
=======
Punto de entrada: para cada tamaño de red, entrenamiento y evaluación.

  1. Datos              (problem_data.py)
  2. Entrenamiento      (PPO, am_training.py, con los hiperparámetros de config.py)
  3. Evaluación         (evaluation.py: escenarios simulados con salida en el período de prueba, octubre; DRL,
                         baselines B1-B3 y cota UB-IM)
  4. Resultados         (Excel de resumen y escenarios_AM.csv)
  5. Validación del precio (validate_pricing.py: pricing_val/, solo con precio aprendido)

El barrido de sensibilidad de la aceptación va aparte: python validate_pricing.py --num-nodes N --barrido.

Uso
---
  NODOS=20,50,100 python main.py

  Los tamaños se corren en orden y cada uno parte del checkpoint de su tamaño fuente si existe (transfer learning, ver
  transfer_learning.tamano_fuente); si no, entrena desde cero. Todo lo demás (bancos de escenarios, tablas, cachés) se
  genera solo si falta. Sin NODOS se usa NODE_SIZES, en main(). Si un tamaño falla, se imprime el error y
  se sigue con el siguiente. Los hiperparámetros salen solo de config.py.

  Variables de entorno: NODOS, PRECIO (o --precio), EVAL_ONLY=1 (solo evalúa el checkpoint guardado), SOLO_ENTRENAR,
  SOLO_BASELINES y FUENTE_<N> (tamaño del que parte N).

Mercado de los episodios (config.py): FUENTE_MERCADO=generador (por defecto: bancos de escenarios, ver mercado/generar_banco.py)
o datos (días reales); REGIMEN_MERCADO (entrenamiento, o alterna solo para evaluar) y TABLAS_MERCADO. Con el generador se
entrena con el régimen de entrenamiento y después se comparan los regímenes con `python comparar_regimenes.py`. La corrida
imprime la fuente al inicio del log, y el banco de escenarios (uno solo, de 194 nodos, que sirve a todos los tamaños) tiene que
existir antes de empezar: si falta se genera, y se comprueba antes de borrar nada.

Ablación de la decisión de precio (--precio, o la variable de entorno PRECIO)
----------------------------------------------------------------------------
  Cada brazo entrena y evalúa el DRL con una regla de precio (reglas_precio.py): mediana (p50 en todos los tramos),
  miope (el precio que maximiza la ganancia esperada del tramo) o aprendido (el modelo principal). Varios separados por
  comas corren en paralelo, uno por GPU:
    NODOS=20,50,100 python main.py --precio mediana,miope,aprendido
  Resultados en results/<N>nodes/precio_<regla>/ y checkpoints en checkpoints/precio_<regla>/. Cada brazo hace su
  propia cadena de transfer, y se comprueba antes de borrar nada. Cada tamaño con los tres brazos tiene su
  results/<N>nodes/ablacion_<N>nodos.xlsx. Si los brazos se corrieron en máquinas distintas,
  `python comparar_ablacion.py` rehace las tablas.

Repartir la corrida entre máquinas
----------------------------------
  SOLO_ENTRENAR=1   entrena y guarda checkpoint, gráfica de PPO, el tiempo de entrenamiento
                    (tiempo_entrenamiento.json) y las curvas (curvas_entrenamiento.npz); sin tabla de B3 y sin
                    evaluación.
  SOLO_BASELINES=1  por tamaño de NODOS: tabla de B3, B1, B2, B3 y UB-IM al caché de la evaluación
                    (datos/cache_eval/). No entrena, no necesita checkpoints y no borra nada.
  Después, en la MISMA máquina de los baselines (los sorteos de escenarios dependen de ella), con checkpoints/ y
  results/ traídos de las de entrenamiento:
    NODOS=20,50,100 PRECIO=mediana,miope,aprendido EVAL_ONLY=1 python main.py

Al arrancar (salvo EVAL_ONLY=1) se borra lo de corridas anteriores de los tamaños y brazos pedidos.
"""

import argparse
import json
import os
import subprocess
import tempfile
import sys
import threading
import time
import warnings
import traceback
import torch
import numpy as np

import comparar_ablacion

warnings.filterwarnings("ignore")

from config import (
    SEED, DEVICE, MARKET_SEED_EVAL,
    HP_OVERRIDES, configurar_hp, gpus_fisicas,
    get_n_updates, PPO_N_EPISODES_PER_UPDATE, set_seeds,
    AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF,
)
from problem_data import load_matrices
from baselines.dp_relajada import RejillaDelPlan, cargar_o_calcular_tabla, tabla_vigente
from evaluation import (
    calcular_baselines, evaluar_escenarios_simulados, imprimir_resumen,
    save_results, plot_diagnostics, plot_ppo_diagnostics,
)
from mercado.market_process import MarketProcess, asegurar_parametros
from mercado.fuente_generador import adjuntar_fuente, verificar_bancos
from reglas_precio import REGLAS_ENTRENAMIENTO
from registro_exploracion import guardar_registro
from excel_report import guardar_escenarios, agregar_rutas_y_precios, agregar_hoja_tiempos
from stats_analysis import append_comparacion_to_excel
from transfer_learning import (
    NODE_SEQUENCE, build_agent_for_training, load_checkpoint_compatible, tamano_fuente,
)

# Brazo de la ablación del precio que corre este proceso (lo pone _correr_brazos); None en el orquestador y en una
# corrida sin --precio.
BRAZO = os.environ.get("BRAZO") or None

# Tiempo de entrenamiento de un tamaño, en su carpeta de resultados: la evaluación posterior (EVAL_ONLY=1) lo reporta
# aunque el entrenamiento se haya corrido con SOLO_ENTRENAR=1, sin Excel de resultados.
ARCHIVO_TIEMPO = "tiempo_entrenamiento.json"
# Recompensa por episodio y pérdida por update: con ellas y la evaluación se dibuja DRL_Training_Diagnostics_AM.png.
ARCHIVO_CURVAS = "curvas_entrenamiento.npz"
ARCHIVO_FALLO = "ERROR_ENTRENAMIENTO.txt"       # solo si el entrenamiento se cortó


def _solo_entrenar() -> bool:
    """SOLO_ENTRENAR=1. Se lee del entorno: los subprocesos de los brazos lo heredan."""
    return os.environ.get("SOLO_ENTRENAR", "0") == "1"


def _cache_baselines(num_nodes: int, market=None) -> str:
    """Caché de B1, B2, B3 y UB-IM de la evaluación de un tamaño. Con el generador (`market.etiqueta_cache()`) hay uno por régimen y por
    tablas, para que evaluar en otro régimen o en días reales no pise los baselines ya calculados; con "datos" es el de siempre."""
    etiqueta = "" if market is None else market.etiqueta_cache()
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "cache_eval",
                        f"baselines_prueba_{num_nodes}nodos{etiqueta}.pkl")


def _run_am(
    NUM_NODES, time_matrix, distance_arr, diesel_arr, cwd, market_process,
    pretrained_agent=None, pretrained_critic=None,
    reward_global_p95=1.0, avail_expected_arr=None,
    best_checkpoint_path=None, est_lane=None, precio="aprendido", historial=None,
):
    """Pipeline AM: entrenamiento PPO (escenarios simulados del proceso exógeno, en
    DEVICE) → checkpoint."""
    from am_training import run_am_training

    print(f"Device           : {DEVICE}")
    print(f"Training episodes: {get_n_updates(NUM_NODES) * PPO_N_EPISODES_PER_UPDATE}")
    set_seeds(SEED)
    t0 = time.time()
    agent_am, critic, ep_rewards, ep_losses, training_log = run_am_training(
        time_matrix, distance_arr, diesel_arr, NUM_NODES, market_process,
        avail_expected_arr=avail_expected_arr,
        reward_global_p95=reward_global_p95,
        pretrained_agent=pretrained_agent,
        pretrained_critic=pretrained_critic,
        best_checkpoint_path=best_checkpoint_path,
        est_lane=est_lane,
        precio=precio,
        historial=historial,
    )
    train_time = time.time() - t0
    print(f"Training time: {train_time:.1f} s")

    torch.save(
        {"agent": agent_am.state_dict(), "critic": critic.state_dict(),
         **({} if precio == "aprendido" else {"precio": precio})},
        os.path.join(cwd, f"am_checkpoint_{NUM_NODES}nodes.pt"),
    )
    return agent_am, critic, ep_rewards, ep_losses, train_time, training_log


def _checkpoint_path(checkpoint_dir: str, num_nodes: int, best: bool = False) -> str:
    """Último update (am_checkpoint_<N>nodes.pt) o mejor update de validación (..._best.pt)."""
    sufijo = "_best" if best else ""
    return os.path.join(checkpoint_dir, f"am_checkpoint_{num_nodes}nodes{sufijo}.pt")


def _load_agent(checkpoint_dir: str, num_nodes: int, best: bool = False, precio: str = "aprendido") -> tuple:
    """Carga agente + critic entrenados desde checkpoint sin reentrenar.

    Usa load_checkpoint_compatible (transfer_learning.py) en vez de un
    load_state_dict estricto: rechaza con un mensaje claro los checkpoints de otra arquitectura, y es idéntico a un
    load estricto para los compatibles con la actual.
    """
    from am_training import exigir_pesos_finitos

    path = _checkpoint_path(checkpoint_dir, num_nodes, best)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint no encontrado: {path}")
    entrenado = torch.load(path, map_location="cpu", weights_only=False).get("precio", "aprendido")
    if entrenado != precio:
        raise ValueError(f"{path} se entrenó con precio '{entrenado}' y se pide '{precio}' (--precio / PRECIO)")
    agent, critic = load_checkpoint_compatible(
        path, num_nodes, AM_D_H, AM_N_HEADS, AM_N_LAYERS, AM_D_FF, verbose=False
    )
    exigir_pesos_finitos(agent, critic, f"en {path}")
    agent.eval()
    critic.eval()
    print(f"Checkpoint cargado: {path}")
    return agent, critic


def _tiempo_entrenamiento_previo(output_dir: str) -> float:
    """Tiempo de entrenamiento del DRL de la corrida que produjo el checkpoint (ARCHIVO_TIEMPO); 0.0 si no está.

    Con EVAL_ONLY no se entrena; sin esto el Excel regrabado perdería ese tiempo."""
    ruta = os.path.join(output_dir, ARCHIVO_TIEMPO)
    if not os.path.exists(ruta):
        return 0.0
    with open(ruta, encoding="utf-8") as f:
        return float(json.load(f)["segundos"])


def _curvas_entrenamiento_previas(output_dir: str) -> tuple:
    """(recompensas, pérdidas) de ARCHIVO_CURVAS; listas vacías si no está (entonces no se dibuja el diagnóstico)."""
    ruta = os.path.join(output_dir, ARCHIVO_CURVAS)
    if not os.path.exists(ruta):
        return [], []
    with np.load(ruta) as z:
        return z["recompensas"].tolist(), z["perdidas"].tolist()


class TablaB3EnParalelo:
    """La tabla V de B3 calculándose en OTRA GPU (subproceso `python -m baselines.dp_relajada`) mientras se entrena: la
    tabla sirve solo para la evaluación.

    Solo con dos o más GPUs visibles (el entrenamiento usa una) y si la tabla guardada no coincide con
    los datos. El subproceso ve solo la otra GPU (CUDA_VISIBLE_DEVICES) y deja la tabla en el .npz de siempre; la
    evaluación espera a que termine y la carga de ahí. Si el subproceso falla, la evaluación la recalcula."""

    def __init__(self, proceso, salida, gpu: str):
        self.proceso, self.salida, self.gpu = proceso, salida, gpu
        self.t0 = time.time()

    @staticmethod
    def lanzar(num_nodes, market_process, time_matrix, distance_arr, diesel_arr):
        """El subproceso, o None si no hace falta (tabla vigente) o no hay una segunda GPU."""
        if DEVICE.type != "cuda" or torch.cuda.device_count() < 2:
            return None
        if tabla_vigente(market_process, time_matrix, distance_arr, diesel_arr):
            return None
        otra = next(i for i in range(torch.cuda.device_count()) if i != DEVICE.index)
        visibles = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = visibles.split(",")[otra].strip() if visibles else str(otra)   # el índice físico de la otra GPU
        entorno = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
        raiz = os.path.dirname(os.path.abspath(__file__))
        salida = tempfile.TemporaryFile()                  # anónimo, fuera del proyecto: se borra solo al cerrarlo
        proceso = subprocess.Popen(
            [sys.executable, "-m", "baselines.dp_relajada", "--num-nodes", str(num_nodes)],
            cwd=raiz, env=entorno, stdout=salida, stderr=subprocess.STDOUT)
        print(f"Tabla de B3 (DP): calculándose en paralelo en la GPU {gpu} ({torch.cuda.get_device_name(otra)})")
        return TablaB3EnParalelo(proceso, salida, gpu)

    def esperar(self) -> None:
        """Espera al subproceso y muestra su salida."""
        if self.proceso.poll() is None:
            print("Tabla de B3 (DP): esperando el cálculo en paralelo...", flush=True)
        codigo = self.proceso.wait()
        self.salida.seek(0)
        salida = self.salida.read().decode("utf-8", errors="replace").strip()
        self.salida.close()
        print(f"Tabla de B3 (DP): el cálculo en paralelo (GPU {self.gpu}) terminó "
              f"{'bien' if codigo == 0 else f'con error (código {codigo}); se recalcula aquí'} "
              f"a los {time.time() - self.t0:.0f} s de lanzado. Su salida:")
        for linea in salida.splitlines()[-15:]:
            print(f"    {linea}")

    def cancelar(self) -> None:
        if self.proceso.poll() is None:
            self.proceso.terminate()


def _texto_tabla(tabla) -> str:
    """La tabla V de B3 en una línea del resumen."""
    if tabla is None:
        return "no tratable"
    if isinstance(tabla, RejillaDelPlan):
        return "no se calcula (B3 planifica cada episodio con el pronóstico)"
    return f"{tabla.tiempo_calculo:.1f} s"


def _evaluate_and_report(
    agent, NUM_NODES, time_matrix,
    distance_arr, diesel_arr, ep_rewards, ep_losses,
    train_time, summary_rows, cwd, label,
    avail_expected_arr=None, reward_global_p95=1.0, market_process=None,
    semilla_eval=MARKET_SEED_EVAL, tabla_en_paralelo=None, precio="aprendido",
):
    """Evaluación en los escenarios de prueba + resumen + guardado de archivos.

    DRL, B1, B2 y B3 sobre M escenarios simulados con día de salida en el período de prueba
    (octubre) y la cota UB-IM. Ni el ajuste del proceso, ni el entrenamiento, ni las tablas de los baselines, ni la
    elección del checkpoint usaron esos días.

    La tabla de B3 se carga o se calcula aquí, después de esperar a `tabla_en_paralelo` (TablaB3EnParalelo) si la hay;
    es None si no es tratable.
    """
    # Antes de evaluar (decenas de minutos): los archivos de salida tienen que poderse sobrescribir. En Windows
    # un Excel abierto bloquea el archivo y la evaluación se perdería al final.
    for nombre in (f"DRL_Routing_Summary_{label}.xlsx", f"escenarios_{label}.csv"):
        ruta = os.path.join(cwd, nombre)
        if os.path.exists(ruta):
            try:
                open(ruta, "r+b").close()
            except PermissionError:
                raise PermissionError(f"{ruta} está abierto en otro programa (¿Excel?): ciérralo y vuelve a correr")
    if tabla_en_paralelo is not None:
        tabla_en_paralelo.esperar()
    tabla = cargar_o_calcular_tabla(market_process, time_matrix, distance_arr, diesel_arr)
    # B1, B2, B3 y UB-IM no dependen del DRL: se calculan una vez por nº de nodos y se reusan
    # entre corridas mientras no cambien el proceso, la tabla V ni el diseño.
    print(f"\n--- Evaluación en los escenarios de prueba ({_texto_prueba(market_process)}) ---")
    sim_df = evaluar_escenarios_simulados(
        agent, market_process, tabla, time_matrix, distance_arr, diesel_arr, NUM_NODES,
        avail_expected_arr, reward_global_p95, periodo="test",
        cache_path=_cache_baselines(NUM_NODES, market_process),
        semilla_eval=semilla_eval,
        precio_drl=precio,
    )

    print(f"\n{'='*60}")
    print(f"  SUMMARY — {NUM_NODES} nodes  [{label}]")
    print(f"{'='*60}")
    imprimir_resumen(sim_df, f"Escenarios de prueba ({_texto_prueba(market_process)})")
    print(f"\n  Entrenamiento del DRL        : {train_time:.1f} s")
    print("  Tabla V de B3                : " + _texto_tabla(tabla))
    print(f"{'='*60}")

    summary_rows.append({
        "Model":                  label,
        "Node Size":              NUM_NODES,
        "DRL Training Time (s)":  train_time,
        "DP Table Time (s)":      float("nan") if tabla is None or isinstance(tabla, RejillaDelPlan) else tabla.tiempo_calculo,
    })

    excel_path = os.path.join(cwd, f"DRL_Routing_Summary_{label}.xlsx")
    plot_path  = os.path.join(cwd, f"DRL_Training_Diagnostics_{label}.png")

    save_results(sim_df, summary_rows, excel_path)
    append_comparacion_to_excel(excel_path, sim_df)
    agregar_rutas_y_precios(excel_path, sim_df)
    agregar_hoja_tiempos(excel_path, sim_df, train_time,
                         torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else "CPU")
    guardar_escenarios(sim_df, os.path.join(cwd, f"escenarios_{label}.csv"))
    if ep_rewards:
        plot_diagnostics(ep_rewards, ep_losses, sim_df, NUM_NODES, plot_path)

    # Validación de la decisión de precio (nivel según el estado y margen de mejora): results/<N>nodes/pricing_val/
    if precio == "aprendido":                         # con una regla fija no hay decisión de precio que validar
        from validate_pricing import validar_pricing
        validar_pricing(agent, NUM_NODES, time_matrix, distance_arr, diesel_arr,
                        avail_expected_arr, reward_global_p95, market_process, cwd, tabla=tabla)

    return sim_df


def _run_one_size(
    NUM_NODES, cwd,
    EVAL_ONLY, USE_TRANSFER, EVAL_BEST_CHECKPOINT,
    TRANSFER_DE_ESTA_CORRIDA=False, PRECIO="aprendido",
):
    """Pipeline completo (entrenamiento + evaluación) para un solo tamaño de grafo.

    Aislado en su propia función para que main() pueda llamarlo en secuencia sobre varios
    NUM_NODES: cada llamada guarda su checkpoint y sus resultados antes de que empiece la
    siguiente, y build_agent_for_training (transfer_learning.py) recoge automáticamente el
    checkpoint del tamaño fuente (el anterior en NODE_SEQUENCE salvo la variable FUENTE_<N>).
    """
    configurar_hp(NUM_NODES)       # hiperparámetros del tamaño (config.HP_POR_NODOS)

    summary_rows = []

    print(f"\n{'='*60}")
    print(f"  AM — {NUM_NODES} nodes")
    print(f"  Hiperparámetros propios de este tamaño: {dict(HP_OVERRIDES) or 'ninguno (los de config.py)'}")
    print(f"  Semilla de entrenamiento (SEED): {SEED}")
    print(f"  Regla de precio del DRL: {PRECIO}")
    if BRAZO:
        print(f"  Brazo: {BRAZO} (resultados en results/{NUM_NODES}nodes/{BRAZO}/, checkpoints en checkpoints/{BRAZO}/)")
    print(f"{'='*60}")

    set_seeds(SEED)

    # Con BRAZO, resultados y checkpoints van en una subcarpeta propia.
    output_dir = os.path.join(cwd, "results", f"{NUM_NODES}nodes", *([BRAZO] if BRAZO else []))
    os.makedirs(output_dir, exist_ok=True)

    # Carpeta compartida de checkpoints (para transfer learning entre tamaños).
    checkpoint_dir = os.path.join(cwd, "checkpoints", *([BRAZO] if BRAZO else []))
    os.makedirs(checkpoint_dir, exist_ok=True)

    time_matrix, _, _, distance_arr, diesel_arr, _, avail_expected_arr, reward_global_p95 = load_matrices(NUM_NODES)

    # ── Proceso exógeno de cargas y tarifas ──────────────────────────────────
    # Ajustado con los días de entrenamiento. El entrenamiento usa escenarios de entrenamiento, la validación
    # (checkpoint) escenarios de septiembre y la evaluación (B2, B3, UB-IM) escenarios de octubre.
    asegurar_parametros()
    market_process = MarketProcess(NUM_NODES)
    adjuntar_fuente(market_process)      # config.FUENTE_MERCADO: "generador" (bancos, por defecto) o "datos" (días reales)
    # Lo que el agente sabe del mercado (disponibilidad esperada, P95 del reward, estadísticas por lane, desviación del índice): con las
    # tablas del generador (config.TABLAS_MERCADO, o las de la fuente), las de sus días de referencia en vez de las de los días reales.
    avail_expected_arr, reward_global_p95 = market_process.tablas_del_agente(distance_arr, diesel_arr, avail_expected_arr,
                                                                             reward_global_p95)
    est_lane = market_process.estadisticas_dow(distance_arr, diesel_arr)   # una vez por nº de nodos

    # La tabla de B3 sale solo de los días de entrenamiento (como el DRL) y se usa solo en la evaluación: con una segunda
    # GPU se calcula mientras se entrena, y la evaluación la espera.
    tabla_par = None
    if not EVAL_ONLY and not _solo_entrenar():
        tabla_par = TablaB3EnParalelo.lanzar(NUM_NODES, market_process, time_matrix, distance_arr, diesel_arr)
    try:
        return _entrenar_y_evaluar(NUM_NODES, cwd, EVAL_ONLY, USE_TRANSFER, EVAL_BEST_CHECKPOINT,
                            TRANSFER_DE_ESTA_CORRIDA, summary_rows, output_dir, checkpoint_dir, time_matrix,
                            distance_arr, diesel_arr, avail_expected_arr, reward_global_p95, market_process, est_lane,
                            tabla_par, PRECIO)
    except BaseException:
        if tabla_par is not None:        # el tamaño falló: no dejar el cálculo corriendo solo
            tabla_par.cancelar()
        raise


def _guardar_historial(output_dir, num_nodes, ep_rewards, ep_losses, segundos, training_log) -> None:
    """Lo que deja un entrenamiento en results/<N>nodes/: tiempo, curvas y gráfico."""
    with open(os.path.join(output_dir, ARCHIVO_TIEMPO), "w", encoding="utf-8") as _f:
        json.dump({"segundos": segundos}, _f)
    np.savez_compressed(os.path.join(output_dir, ARCHIVO_CURVAS),
                        recompensas=np.asarray(ep_rewards, dtype=np.float32),      # float32: son millones de episodios
                        perdidas=np.asarray(ep_losses, dtype=np.float32))
    plot_ppo_diagnostics(training_log, num_nodes, os.path.join(output_dir, "PPO_Diagnostics_AM.png"))
    guardar_registro(output_dir, training_log)          # solo si corrió con REGISTRO_EXPLORACION=1


def _guardar_historial_fallido(output_dir, num_nodes, historial: dict, segundos: float, error: Exception) -> None:
    """Entrenamiento cortado: deja el traceback en ARCHIVO_FALLO (marca que esos resultados son de una corrida que
    falló) y el historial hasta el corte. No lanza: el error que importa es el del entrenamiento."""
    try:
        ruta = os.path.join(output_dir, ARCHIVO_FALLO)
        with open(ruta, "w", encoding="utf-8") as _f:
            _f.write("".join(traceback.format_exception(type(error), error, error.__traceback__)))
        print(f"\nEl entrenamiento se cortó; motivo en: {ruta}")
        if historial.get("training_log"):
            _guardar_historial(output_dir, num_nodes, historial["recompensas"], historial["perdidas"], segundos,
                               historial["training_log"])
    except Exception:       # noqa: BLE001
        print("  AVISO: no se pudo guardar todo el historial del entrenamiento cortado:")
        traceback.print_exc()


def _entrenar_y_evaluar(NUM_NODES, cwd, EVAL_ONLY, USE_TRANSFER, EVAL_BEST_CHECKPOINT,
                        TRANSFER_DE_ESTA_CORRIDA, summary_rows, output_dir, checkpoint_dir, time_matrix, distance_arr, diesel_arr,
                        avail_expected_arr, reward_global_p95, market_process, est_lane, tabla_par=None,
                        precio="aprendido"):
    """Entrenamiento (o carga del checkpoint con EVAL_ONLY) y evaluación de un tamaño (lo llama _run_one_size).
    Devuelve el aviso de NaN del entrenamiento (am_training.resumen_no_finitos) o None."""
    usar_best, aviso_nan = False, None
    if EVAL_ONLY:
        usar_best = EVAL_BEST_CHECKPOINT and os.path.exists(_checkpoint_path(checkpoint_dir, NUM_NODES, True))
        agent_am, critic  = _load_agent(checkpoint_dir, NUM_NODES, best=usar_best, precio=precio)
        ep_r, ep_l = _curvas_entrenamiento_previas(output_dir)
        t, training_log = _tiempo_entrenamiento_previo(output_dir), []
    else:
        agent_pretrained, critic_pretrained = build_agent_for_training(
            checkpoint_dir, NUM_NODES, use_transfer=USE_TRANSFER,
            d_h=AM_D_H, n_heads=AM_N_HEADS, n_layers=AM_N_LAYERS, d_ff=AM_D_FF,
            de_esta_corrida=TRANSFER_DE_ESTA_CORRIDA,
        )
        historial, t0 = {}, time.time()
        try:
            agent_am, critic, ep_r, ep_l, t, training_log = _run_am(
                NUM_NODES, time_matrix, distance_arr, diesel_arr, checkpoint_dir, market_process,
                agent_pretrained, critic_pretrained,
                reward_global_p95=reward_global_p95,
                avail_expected_arr=avail_expected_arr,
                best_checkpoint_path=_checkpoint_path(checkpoint_dir, NUM_NODES, True),
                est_lane=est_lane,
                precio=precio,
                historial=historial,
            )
        except Exception as e:
            _guardar_historial_fallido(output_dir, NUM_NODES, historial, time.time() - t0, e)
            raise
        from am_training import resumen_no_finitos
        aviso_nan = resumen_no_finitos(training_log)
        if aviso_nan:
            print(f"\n  ERROR en {NUM_NODES} nodos: {aviso_nan}")
        _guardar_historial(output_dir, NUM_NODES, ep_r, ep_l, t, training_log)

        if _solo_entrenar():
            print(f"\nSOLO_ENTRENAR: sin evaluación. Checkpoint guardado en: "
                  f"{os.path.relpath(checkpoint_dir, cwd)}/am_checkpoint_{NUM_NODES}nodes.pt")
            return aviso_nan
        best_path = _checkpoint_path(checkpoint_dir, NUM_NODES, True)
        if EVAL_BEST_CHECKPOINT and os.path.exists(best_path):
            usar_best = True
            print("Se evalúa el mejor update de validación (EVAL_BEST_CHECKPOINT).")
            agent_am, critic = _load_agent(checkpoint_dir, NUM_NODES, best=True, precio=precio)
        else:
            print("Se evalúa el último update.")

    _evaluate_and_report(
        agent_am, NUM_NODES, time_matrix,
        distance_arr, diesel_arr, ep_r, ep_l, t,
        summary_rows, output_dir, label="AM",
        avail_expected_arr=avail_expected_arr,
        reward_global_p95=reward_global_p95,
        market_process=market_process,
        semilla_eval=MARKET_SEED_EVAL,
        tabla_en_paralelo=tabla_par,
        precio=precio,
    )

    print(f"\nDone! Checkpoint guardado en: {os.path.relpath(checkpoint_dir, cwd)}/am_checkpoint_{NUM_NODES}nodes.pt")
    return aviso_nan


# ─────────────────────────────────────────────────────────────────────────────
# Brazos de la ablación del precio en paralelo
# ─────────────────────────────────────────────────────────────────────────────

_IMPRESION = threading.Lock()
_PROCESOS = []                       # subprocesos vivos (para terminarlos si el orquestador se corta)


def _correr_con_prefijo(cmd: list, entorno: dict, prefijo: str, salida: list) -> int:
    """Corre `cmd` y reenvía cada línea de su salida a la consola con [prefijo]; las deja además en `salida`."""
    raiz = os.path.dirname(os.path.abspath(__file__))
    proceso = subprocess.Popen(cmd, cwd=raiz, env=entorno, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
    _PROCESOS.append(proceso)
    for linea in proceso.stdout:
        salida.append(linea)
        texto = f"[{prefijo}] {linea.rstrip()}"
        with _IMPRESION:
            try:
                print(texto, flush=True)
            except UnicodeEncodeError:        # consola sin UTF-8: nunca cortar la lectura (el hijo se bloquearía)
                cod = getattr(sys.stdout, "encoding", None) or "ascii"
                print(texto.encode(cod, errors="replace").decode(cod), flush=True)
    return proceso.wait()


def _lineas_de_error(salida: list) -> list:
    """Las líneas "ERROR en ..." de la salida de una corrida; si no tiene ninguna (murió sin llegar a su resumen: sin
    memoria, kill, error al arrancar), su última línea."""
    lineas = [x.strip() for x in salida if x.strip()]
    errores = list(dict.fromkeys(x for x in lineas if x.startswith("ERROR en ")))
    return errores or lineas[-1:]


def _verificar_fuentes(node_sizes: list, nombres: list, cwd: str) -> None:
    """Antes de borrar o entrenar nada: cada brazo (precio_<regla>) tiene el modelo de origen de cada tamaño, sea porque
    se entrena antes en esta misma corrida o porque ya está en checkpoints/<brazo>/ y se entrenó con esa regla."""
    for nombre in nombres:
        regla = nombre.removeprefix("precio_")
        for i, N in enumerate(node_sizes):
            fuente = tamano_fuente(N) if N in NODE_SEQUENCE else None
            if fuente is None or fuente in node_sizes[:i]:
                continue
            if fuente in node_sizes:
                raise ValueError(f"NODOS={node_sizes}: {N} parte de {fuente}, que está después; ponlos en orden.")
            ruta = _checkpoint_path(os.path.join(cwd, "checkpoints", nombre), fuente)
            if not os.path.exists(ruta):
                continue                      # sin modelo previo, ese tamaño entrena desde cero (transfer_learning avisa)
            entrenado = torch.load(ruta, map_location="cpu", weights_only=False).get("precio", "aprendido")
            if entrenado != regla:
                raise ValueError(f"{ruta} se entrenó con precio '{entrenado}' y es la fuente del brazo '{regla}'.")


def _correr_brazos(brazos: dict, node_sizes: list, cwd: str) -> list:
    """Corre cada brazo ({precio_<regla>: variables de entorno}) como un `python main.py` aparte (BRAZO=<nombre>), cada
    uno en su GPU, y al terminar escribe results/<N>nodes/ablacion_<N>nodos.xlsx de cada tamaño con los tres brazos
    (de esta corrida o de anteriores).

    La tabla de B3 de cada tamaño (solo para la evaluación) va primero en la cola de la última GPU, y el brazo asignado
    a esa GPU arranca cuando termina. Con una sola GPU (o en CPU) los brazos van uno tras otro. La salida de cada
    proceso se ve en la consola con su nombre como prefijo. Devuelve los nombres de los brazos que terminaron bien."""
    asegurar_parametros()                        # antes de lanzar: ningún subproceso reajusta el mercado a la vez
    gpus = gpus_fisicas()
    nombres = list(brazos)
    gpus_brazos = gpus[:len(nombres)] if len(gpus) > len(nombres) else gpus
    entorno_tabla = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if gpus[-1] is not None:
        entorno_tabla["CUDA_VISIBLE_DEVICES"] = gpus[-1]
    tabla_cmd = lambda N: [sys.executable, "-m", "baselines.dp_relajada", "--num-nodes", str(N)]
    colas = {g: [] for g in gpus}                 # por GPU: lista de (nombre, cmd, entorno) en orden
    if gpus[-1] is not None and not _solo_entrenar():      # primero en la cola de la última GPU
        for N in node_sizes:
            colas[gpus[-1]].append((f"tabla B3 {N}n", tabla_cmd(N), entorno_tabla))
    hilos_cpu = str(max(1, (os.cpu_count() or 2) // max(1, min(len(nombres), len(gpus_brazos)))))
    for i, nombre in enumerate(nombres):
        gpu = gpus_brazos[i % len(gpus_brazos)]
        entorno = dict(os.environ, BRAZO=nombre, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                       **{k: str(v) for k, v in brazos[nombre].items()})
        entorno.setdefault("OMP_NUM_THREADS", hilos_cpu)
        if gpu is not None:
            entorno["CUDA_VISIBLE_DEVICES"] = gpu
        colas[gpu].append((nombre, [sys.executable, os.path.abspath(__file__)], entorno))

    print(f"\n{'='*60}\n  Brazos de precio: {len(nombres)} en {len([g for g in gpus if g is not None]) or 'CPU'} GPU(s)")
    for g, cola in colas.items():
        print(f"    GPU {g if g is not None else '(CPU)'}: {' → '.join(n for n, *_ in cola) or '—'}")
    print(f"{'='*60}", flush=True)

    codigos, salidas, t0 = {}, {}, time.time()

    def correr_cola(cola):
        for nombre, cmd, entorno in cola:
            salidas[nombre] = []
            try:
                codigos[nombre] = _correr_con_prefijo(cmd, entorno, nombre, salidas[nombre])
            except Exception as e:                # noqa: BLE001 — un brazo que no arranca no frena a los otros
                codigos[nombre] = f"no arrancó ({type(e).__name__}: {e})"

    hilos = [threading.Thread(target=correr_cola, args=(cola,), daemon=True) for cola in colas.values() if cola]
    try:
        for h in hilos:
            h.start()
        for h in hilos:
            while h.is_alive():
                h.join(timeout=1.0)
    except BaseException:
        for p in _PROCESOS:                       # el orquestador se cortó: no dejar corridas huérfanas en las GPUs
            if p.poll() is None:
                p.terminate()
        raise

    con_errores = any(codigo != 0 for codigo in codigos.values())
    print(f"\n{'='*60}\n  Brazos terminados{' CON ERRORES' if con_errores else ''} en {(time.time() - t0) / 3600:.2f} h")
    for nombre, codigo in codigos.items():
        print(f"    {nombre}: {'OK' if codigo == 0 else f'ERROR (código {codigo}); ver su salida'}")
        if codigo != 0:
            for linea in _lineas_de_error(salidas.get(nombre, [])):
                print(f"        {linea}")
    print(f"{'='*60}")
    ok = [n for n in nombres if codigos.get(n) == 0]
    if not _solo_entrenar():               # sin evaluación nueva: no comparar contra lo que quede de corridas anteriores
        tabla = comparar_ablacion.consolidar(cwd)
        if not tabla.empty:
            print("\n  Ablación del precio, tamaños con los tres brazos (A − B; Holm por tamaño):")
            comparar_ablacion.imprimir(tabla)
            print("  → results/<N>nodes/ablacion_<N>nodos.xlsx")
    return ok


# Archivos de results/<N>nodes/ que NO son salida de una corrida sino su entrada (el HPO): se conservan al limpiar.
_ENTRADAS_HPO = ("optuna_study.db", "optuna_trials.csv", "best_ppo_hyperparams.json",
                 "optuna_optimization_history.png", "optuna_param_importances.png", "confirmacion.json")


def _limpiar_salidas_previas(node_sizes: list, cwd: str) -> None:
    """Corrida sin --precio: borra lo que dejaron corridas anteriores de los tamaños que se van a entrenar, para que
    results/ solo traiga esta corrida. Por tamaño N: results/<N>nodes/ salvo las entradas del HPO, y
    checkpoints/am_checkpoint_<N>nodes*.pt. No toca otros tamaños (fuente del transfer), la tabla de B3
    (baselines/datos/) ni nada de los brazos de la ablación (precio_<regla>: solo los borra _limpiar_brazos)."""
    import glob
    import shutil

    borrados = []
    for N in node_sizes:
        res = os.path.join(cwd, "results", f"{N}nodes")
        if os.path.isdir(res):
            for nombre in os.listdir(res):
                if nombre in _ENTRADAS_HPO or nombre.startswith(("precio_", "ablacion_")):
                    continue
                ruta = os.path.join(res, nombre)
                shutil.rmtree(ruta) if os.path.isdir(ruta) else os.remove(ruta)
                borrados.append(os.path.relpath(ruta, cwd))
        for ruta in glob.glob(os.path.join(cwd, "checkpoints", f"am_checkpoint_{N}nodes*.pt")):
            os.remove(ruta)
            borrados.append(os.path.relpath(ruta, cwd))
    if borrados:
        print(f"Salidas de corridas anteriores borradas ({len(borrados)}): {', '.join(sorted(borrados))}")


def _limpiar_brazos(node_sizes: list, nombres: list, cwd: str) -> None:
    """Como _limpiar_salidas_previas, pero solo lo de los brazos `nombres` (precio_<regla>): results/<N>nodes/<brazo>/ y
    sus checkpoints, y la tabla ablacion_<N>nodos.xlsx de esos tamaños (se rehace al terminar). No toca el modelo
    principal ni los otros brazos."""
    import glob
    import shutil

    borrados = []
    for N in node_sizes:
        for nombre in nombres:
            res = os.path.join(cwd, "results", f"{N}nodes", nombre)
            if os.path.isdir(res):
                shutil.rmtree(res)
                borrados.append(os.path.relpath(res, cwd))
            for ruta in glob.glob(os.path.join(cwd, "checkpoints", nombre, f"am_checkpoint_{N}nodes*.pt")):
                os.remove(ruta)
                borrados.append(os.path.relpath(ruta, cwd))
        ruta = os.path.join(cwd, "results", f"{N}nodes", f"ablacion_{N}nodos.xlsx")
        if os.path.exists(ruta):
            os.remove(ruta)
    if borrados:
        print(f"Salidas anteriores de estos brazos borradas ({len(borrados)}): {', '.join(sorted(borrados))}")


def _leer_precios(argv: list, entorno: dict) -> list:
    """Las reglas de precio pedidas con --precio a,b o con la variable de entorno PRECIO (el argumento gana); lista vacía
    si no se pidió ninguna. ValueError con un nombre desconocido o repetido."""
    ap = argparse.ArgumentParser(prog="main.py", allow_abbrev=False)
    ap.add_argument("--precio", help=f"regla(s) de precio del DRL, separadas por comas: {', '.join(REGLAS_ENTRENAMIENTO)}")
    pedido = ap.parse_args(argv).precio
    if pedido is None:
        pedido = entorno.get("PRECIO") or None
    if pedido is None:
        return []
    precios = [p.strip() for p in pedido.split(",")]
    malos = [p for p in precios if p not in REGLAS_ENTRENAMIENTO]
    if malos or len(set(precios)) != len(precios):
        raise ValueError(f"--precio {pedido!r}: usa {', '.join(REGLAS_ENTRENAMIENTO)}, sin repetir")
    return precios


def _texto_prueba(market) -> str:
    """De dónde salen los escenarios de prueba, para los títulos del log: días reales de octubre o banco de prueba del generador."""
    if market.fuente is None:
        return "salidas en octubre"
    return f"banco de prueba del generador, régimen {market.fuente['regimen']}"


def _imprimir_mercado() -> None:
    """La fuente del mercado de la corrida (config.py), en el log: de ella depende qué son los escenarios, las tablas y B3."""
    import config
    tablas = config.TABLAS_MERCADO or config.FUENTE_MERCADO
    texto = f"Mercado: fuente={config.FUENTE_MERCADO}"
    if config.FUENTE_MERCADO == "generador":
        texto += f" | régimen={config.REGIMEN_MERCADO} | bancos={config.BANCOS_DIR}"
    print(f"{texto} | tablas de agente y baselines={tablas} | B3 "
          f"{'con memoria del mercado (plan por episodio)' if tablas == 'generador' else 'con tabla global (días reales)'}", flush=True)


def _imprimir_entorno() -> None:
    """Hardware y modo de cómputo al inicio del log (para saber, al leer un log, en qué máquina y con qué numérica
    corrió)."""
    from config import PRECISION_MIXTA, PRECISION_MIXTA_DTYPE, COMPILAR_PPO, COMPILAR_ROLLOUT, ROLLOUT_GRAFO, MODO_COMPILAR
    print(f"torch {torch.__version__} | Python {sys.version.split()[0]} | CPUs visibles: {os.cpu_count()} | "
          f"hilos de torch: {torch.get_num_threads()}")
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(DEVICE)
        print(f"GPU: {p.name} ({p.total_memory / 2**30:.0f} GiB, sm_{p.major}{p.minor}) de {torch.cuda.device_count()} "
              f"visibles | precisión mixta: {PRECISION_MIXTA_DTYPE if PRECISION_MIXTA else 'no'} | compilar PPO: "
              f"{COMPILAR_PPO} ({MODO_COMPILAR}) | rollout grabado: {ROLLOUT_GRAFO} | rollout compilado: "
              f"{COMPILAR_ROLLOUT}", flush=True)
    else:
        print("GPU: ninguna (CPU: tamaños de prueba, no son resultados)", flush=True)


def _anunciar_tamano(i: int, node_sizes: list) -> None:
    """En el log, por qué tamaño va la corrida (el i-ésimo, desde 0, de node_sizes)."""
    print(f"\n>>> Tamaño {i + 1} de {len(node_sizes)}: {node_sizes[i]} nodos "
          f"(corrida: {' → '.join(str(n) for n in node_sizes)})", flush=True)


def _baselines_de_un_tamano(num_nodes: int) -> None:
    """SOLO_BASELINES=1, un tamaño: tabla de B3, B1, B2, B3 y UB-IM al caché que lee la evaluación."""
    print(f"\n{'='*60}\n  Baselines — {num_nodes} nodos\n{'='*60}", flush=True)
    t0 = time.time()
    time_matrix, _, _, distance_arr, diesel_arr, *_ = load_matrices(num_nodes)
    asegurar_parametros()
    market = MarketProcess(num_nodes)
    adjuntar_fuente(market)               # los baselines ven la misma fuente y las mismas tablas que la corrida
    tabla = cargar_o_calcular_tabla(market, time_matrix, distance_arr, diesel_arr)
    df = calcular_baselines(market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes, periodo="test",
                            cache_path=_cache_baselines(num_nodes, market), semilla_eval=MARKET_SEED_EVAL)
    print(f"\n  Margen medio (USD) en los escenarios de prueba, {num_nodes} nodos:")
    for metodo, margen in df.groupby("metodo", sort=False)["margen"].mean().items():
        print(f"    {metodo:<6} {margen:8.1f}")
    print(f"    UB-IM  {df['ub_im'].mean():8.1f}")
    print("  Tabla V de B3: " + _texto_tabla(tabla))
    print(f"  Tiempo del tamaño: {(time.time() - t0) / 60:.1f} min → {_cache_baselines(num_nodes, market)}", flush=True)


def _validar_corridas_parciales(precios: list, entorno: dict) -> None:
    """Combinaciones de SOLO_ENTRENAR / SOLO_BASELINES sin sentido: ValueError antes de borrar o calcular nada."""
    activas = [v for v in ("SOLO_ENTRENAR", "SOLO_BASELINES") if entorno.get(v, "0") == "1"]
    if not activas:
        return
    if len(activas) > 1:
        raise ValueError("SOLO_ENTRENAR y SOLO_BASELINES no van juntas: son corridas distintas")
    if entorno.get("EVAL_ONLY", "0") == "1":
        raise ValueError(f"{activas[0]} no va con EVAL_ONLY=1")
    if activas[0] == "SOLO_BASELINES" and precios:
        raise ValueError("SOLO_BASELINES no admite --precio / PRECIO: los baselines son los mismos para todos los brazos")


def main():
    precios = _leer_precios(sys.argv[1:], os.environ)          # antes de todo: un nombre mal escrito no borra nada
    _validar_corridas_parciales(precios, os.environ)
    # Tamaños a correr, en orden. La cadena completa de transfer_learning.NODE_SEQUENCE es
    # (20 → 50 → 100 → 150 → 194): cada tamaño arranca con el checkpoint de su tamaño fuente (el anterior: 100 parte de 50,
    # transfer_learning.tamano_fuente). Para correr uno solo, deja aquí un único elemento, p. ej. [20].
    NODE_SIZES      = [20, 50, 100]   # NODOS=50 (o NODOS=20,50,100,150,194) lo cambia sin editar el archivo
    if os.environ.get("NODOS"):   # pisa la línea de arriba
        NODE_SIZES = [int(n) for n in os.environ["NODOS"].split(",") if n.strip()]
    EVAL_ONLY       = os.environ.get("EVAL_ONLY", "0") == "1"   # True (EVAL_ONLY=1): carga checkpoint y salta entrenamiento
    USE_TRANSFER    = True   # True: inicializa los pesos desde el checkpoint del tamaño fuente. False: entrena desde pesos aleatorios con la
                              # arquitectura de config.py.
    EVAL_BEST_CHECKPOINT = True   # True (por defecto): evalúa el update con mejor margen en validación
                                 # (checkpoints/am_checkpoint_<N>nodes_best.pt), la misma regla para todos los brazos;
                                 # elegir el máximo entre muchas validaciones infla ese margen de validación, así que el
                                 # resultado a reportar es el de prueba. False: evalúa el último update. El checkpoint
                                 # am_checkpoint_<N>nodes.pt (último) se guarda siempre, y es el que usa el transfer learning.
    # ──────────────────────────────────────────────────────────────────────────

    # Antes de borrar o calcular nada: con FUENTE_MERCADO=generador (o TABLAS_MERCADO=generador) están los bancos que se van a leer.
    # Los que faltan se generan (un solo banco de 194 nodos por régimen y período, que sirve a todos los tamaños de NODE_SIZES). Por defecto
    # usa los núcleos que la máquina asignó, limitados por la RAM libre (~1,5 GB cada uno); BANCOS_PROCESOS=N fija el número y
    # GENERAR_BANCOS=0 desactiva la generación (falla si falta alguno).
    verificar_bancos(NODE_SIZES, entrenar=not EVAL_ONLY and os.environ.get("SOLO_BASELINES", "0") != "1",
                     generar=os.environ.get("GENERAR_BANCOS", "1") != "0",
                     procesos=int(os.environ["BANCOS_PROCESOS"]) if os.environ.get("BANCOS_PROCESOS") else None)

    cwd = os.path.dirname(os.path.abspath(__file__))
    if not BRAZO:
        _imprimir_entorno()
        _imprimir_mercado()

    if os.environ.get("SOLO_BASELINES", "0") == "1":
        # Ni entrena ni limpia: results/ y checkpoints/ quedan como estaban.
        fallidos = []
        for i, N in enumerate(NODE_SIZES):
            try:
                _anunciar_tamano(i, NODE_SIZES)
                _baselines_de_un_tamano(N)
            except Exception:
                fallidos.append(N)
                print(f"\n  FALLARON los baselines de {N} nodos — se sigue con el siguiente")
                traceback.print_exc()
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if fallidos:
            print(f"\n  Tamaños que fallaron: {fallidos}")
            sys.exit(1)
        print(f"\n  Baselines listos: {NODE_SIZES}. Evalúa en ESTA máquina (EVAL_ONLY=1) para reutilizarlos.")
        return

    if precios and not BRAZO:
        # Ablación del precio: este proceso solo orquesta; cada brazo es un `python main.py` con PRECIO=<regla>.
        brazos = {f"precio_{p}": {"PRECIO": p} for p in precios}
        if not EVAL_ONLY:
            if USE_TRANSFER:
                _verificar_fuentes(NODE_SIZES, list(brazos), cwd)     # antes de borrar nada
            _limpiar_brazos(NODE_SIZES, list(brazos), cwd)
        ok = _correr_brazos(brazos, NODE_SIZES, cwd)
        if len(ok) < len(brazos):
            sys.exit(1)
        return
    precio = precios[0] if precios else "aprendido"

    # Corrida nueva sin --precio: fuera lo de corridas anteriores (EVAL_ONLY usa esos archivos).
    if not BRAZO and not EVAL_ONLY:
        _limpiar_salidas_previas(NODE_SIZES, cwd)

    fallidos, errores = [], {}          # fallidos: no terminaron; errores: motivo por tamaño (incluye los NaN)
    for i, NUM_NODES in enumerate(NODE_SIZES):
        try:
            _anunciar_tamano(i, NODE_SIZES)
            # Fuente del transfer: el checkpoint del tamaño fuente (tamano_fuente), entrenado antes en esta corrida o ya
            # presente en la carpeta de checkpoints.
            previo = tamano_fuente(NUM_NODES) if NUM_NODES in NODE_SEQUENCE else None
            de_esta_corrida = previo in NODE_SIZES[:i]
            # Un brazo de la ablación toma la fuente del transfer solo de su propia carpeta de checkpoints.
            if de_esta_corrida and previo in fallidos:
                raise RuntimeError(f"{previo} nodos falló en esta corrida: no hay checkpoint del que partir.")
            aviso = _run_one_size(
                NUM_NODES, cwd,
                EVAL_ONLY, USE_TRANSFER, EVAL_BEST_CHECKPOINT,
                de_esta_corrida or (bool(precios) and previo is not None), precio,
            )
            if aviso:
                errores[NUM_NODES] = f"terminó, pero {aviso}"
        except Exception as e:
            fallidos.append(NUM_NODES)
            errores[NUM_NODES] = f"no terminó. {type(e).__name__}: {(str(e).splitlines() or [''])[0]}"
            print(f"\n{'!'*60}")
            print(f"  FALLÓ el tamaño {NUM_NODES} nodos — se continúa con el siguiente de NODE_SIZES")
            print(f"{'!'*60}")
            traceback.print_exc()
        finally:
            # Libera la memoria GPU del tamaño recién corrido (o del intento fallido) antes de
            # pasar al siguiente: todos los tamaños comparten el mismo proceso, y sin esto la
            # memoria reservada (y su fragmentación) se acumula de un tamaño al siguiente.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"  Secuencia terminada{' CON ERRORES' if errores else ''}: {NODE_SIZES}")
    if errores:
        for N, motivo in errores.items():
            print(f"  ERROR en {N} nodos: {motivo}")
        print(f"  Sin errores: {[N for N in NODE_SIZES if N not in errores] or 'ninguno'}")
    else:
        print("  Todos los tamaños terminaron sin errores.")
    print(f"{'='*60}")
    if errores:
        sys.exit(1)             # el orquestador y correr_gpu.sh se enteran por el código de salida


if __name__ == "__main__":
    main()
