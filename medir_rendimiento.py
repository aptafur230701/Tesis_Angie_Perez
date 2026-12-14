"""
medir_rendimiento.py
====================
Tiempo por update, por fase, y memoria de GPU del entrenamiento a cada tamaño de red, con unas pocas actualizaciones.
No guarda checkpoints ni toca results/. Sirve para saber si un tamaño cabe en una GPU y cuánto tardaría (solo usa
am_training.run_am_training).

    python medir_rendimiento.py                          # 20 nodos, 8 updates
    python medir_rendimiento.py --nodos 20,100,150,194   # cada tamaño en un proceso aparte
    python medir_rendimiento.py --nodos 20,100 --updates 20 --comparar-relleno   # PPO_RELLENAR_MINIBATCH: no / sí

--sin-corte pone el LR en 0: la KL queda en 0, el PPO corre siempre todas las épocas y el tiempo de PPO es comparable
entre corridas (con entrenamiento normal depende de cuántas veces corta por KL). --comparar-relleno lo activa solo.

La estimación del entrenamiento completo es orientativa: las primeras actualizaciones tienen episodios y número de
cotizaciones distintos a los del final.
"""

import argparse
import os
import subprocess
import sys

import numpy as np

DESCARTAR = 2          # primeras actualizaciones: compilación y grabado


def medir(num_nodes: int, updates: int, sin_corte: bool = False) -> None:
    import torch

    import am_training
    from config import DEVICE, VAL_CHECKS, configurar_hp, set_seeds, SEED
    from mercado.creencia import aplicar_creencia
    from mercado.fuente_generador import adjuntar_fuente
    from mercado.market_process import MarketProcess, asegurar_parametros
    from problem_data import load_matrices

    set_seeds(SEED)
    asegurar_parametros()
    configurar_hp(num_nodes)
    tm, _, _, dist, diesel, _, avail, p95 = load_matrices(num_nodes)
    market = MarketProcess(num_nodes)
    adjuntar_fuente(market)                     # config.FUENTE_MERCADO: se mide con el mismo mercado que la corrida
    aplicar_creencia(market)                    # y con la misma creencia (cambia las features, no el costo)
    avail, p95 = market.tablas_del_agente(dist, diesel, avail, p95)
    est = market.estadisticas_dow(dist, diesel)
    updates_completo = am_training.get_n_updates(num_nodes)
    am_training.get_n_updates = lambda n: updates
    if sin_corte:
        am_training.PPO_LR = 0.0
        am_training.VIGIA_ACTOR_UPDATES = updates + 1          # con LR 0 el actor no cambia: es lo que se busca
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log = am_training.run_am_training(tm, dist, diesel, num_nodes, market, avail_expected_arr=avail,
                                      reward_global_p95=p95, est_lane=est)[4]

    medidas = log[min(DESCARTAR, len(log) - 1):]
    media = lambda k: float(np.mean([e.get(k, 0.0) for e in medidas]))
    t_val = media("t_validacion")                  # aquí valida en cada update; en la corrida completa, ~VAL_CHECKS veces
    t_update = media("t_total") - t_val
    horas = (t_update * updates_completo + t_val * min(VAL_CHECKS, updates_completo)) / 3600.0
    print(f"\n=== {num_nodes} nodos en {DEVICE} ({len(medidas)} updates medidos"
          f"{', sin corte por KL' if sin_corte else ''}, relleno del último minibatch: "
          f"{'sí' if am_training.PPO_RELLENAR_MINIBATCH else 'no'}) ===")
    if DEVICE.type == "cuda":
        total = torch.cuda.get_device_properties(DEVICE).total_memory / 2**30
        print(f"GPU: {torch.cuda.get_device_name(DEVICE)} | memoria máxima {torch.cuda.max_memory_allocated() / 2**30:.2f} "
              f"GiB usados, {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reservados, de {total:.2f} GiB")
    print("s/update: " + " | ".join(f"{n} {media('t_' + n):.3f}" for n in ("escenarios", "rollout", "gae", "ppo", "otro"))
          + f" | total sin validación {t_update:.3f} | una validación {t_val:.2f}")
    print(f"cotizaciones por episodio {media('cotizaciones_por_ep'):.1f}")
    print(f"entrenamiento completo ({updates_completo} updates): ~{horas:.1f} h", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tiempo y memoria del entrenamiento por tamaño de red")
    ap.add_argument("--nodos", default="20", help="tamaños separados por comas")
    ap.add_argument("--updates", type=int, default=8, help=f"updates por tamaño (los {DESCARTAR} primeros no cuentan)")
    ap.add_argument("--sin-corte", action="store_true", help="LR 0: el PPO corre todas las épocas")
    ap.add_argument("--comparar-relleno", action="store_true",
                    help="mide cada tamaño sin y con PPO_RELLENAR_MINIBATCH (con --sin-corte)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    nodos = [int(n) for n in args.nodos.split(",")]
    if len(nodos) == 1 and not args.comparar_relleno:
        medir(nodos[0], args.updates, args.sin_corte)
        return
    variantes = ("0", "1") if args.comparar_relleno else (None,)
    fallos = []
    for n in nodos:                                          # cada medida en un proceso aparte
        for v in variantes:
            orden = [sys.executable, __file__, "--nodos", str(n), "--updates", str(args.updates)]
            if args.sin_corte or args.comparar_relleno:
                orden.append("--sin-corte")
            entorno = None if v is None else dict(os.environ, PPO_RELLENAR_MINIBATCH=v)
            if subprocess.run(orden, env=entorno).returncode:
                fallos.append(n if v is None else f"{n} (relleno={v})")
    if fallos:
        sys.exit(f"no terminaron: {fallos}")


if __name__ == "__main__":
    main()
