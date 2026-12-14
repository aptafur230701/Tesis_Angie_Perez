"""
creencia.py
===========
Creencia imperfecta del planificador sobre la aceptación (a0, b, γ).

Con creencia = mundo, B2, B3, la regla miope y las features P(ganar) del DRL calcularían con los mismos (a0, b, γ) que sortean si
se gana. Un planificador real no los conoce: los estima con las cotizaciones que ha visto, y esa estimación tiene error de muestreo.
Por eso la corrida fija en el mercado una creencia ESTIMADA así (`market.fijar_creencia`); el mundo no cambia. Es la de siempre
(config.CREENCIA, por defecto "estimada:500"), no un modo opcional: todo punto de entrada que arma un mercado la aplica.
La creencia es única para la corrida: B1-B3 y el DRL (sus features) reciben la misma, y todos se evalúan contra el mismo mundo.
Tampoco depende del tamaño de la red: las cotizaciones usan los LTR de los 194 hubs y el mundo no depende de num_nodes, así que con
el mismo N y la misma semilla la creencia es idéntica en 20, 50 y 100 nodos (la cadena de transfer learning se entrena con una sola).

Se cambia con la variable de entorno CREENCIA (la lee config.CREENCIA; la heredan los brazos de la ablación):

    CREENCIA no definida                    estimada:500 (el valor de config.CREENCIA)
    CREENCIA=estimada:N[:semilla]           (a0, b, γ) estimados por máxima verosimilitud con N cotizaciones históricas simuladas
                                            del mundo (semilla por defecto: SEMILLA_CREENCIA)
    CREENCIA=a0,b,gamma                     una creencia explícita, p. ej. -0.6,1.2,0.9 (para barridos de sesgo)
    CREENCIA=mundo                          creencia = mundo: la referencia sin error de modelo (los resultados anteriores a la creencia)

Las N cotizaciones históricas: cada una tiene el LTR de un hub (de los 194) y un día de entrenamiento al azar (del banco de
entrenamiento del generador si el mercado es el del generador; de los días reales de entrenamiento si no), un nivel de precio u al azar
entre U_NIVELES (el planificador probó todos los niveles) y un resultado ganó/perdió sorteado con la aceptación del MUNDO. Con
ellas se ajusta P(ganar | u) = σ(a − b·logit(u)), a = a0 + γ·ln(LTR/LTR_REF), el mismo modelo que usa todo el código: el error de
la creencia es solo el de estimar sus tres parámetros con N datos, no de forma del modelo. A mayor N, más cerca del mundo.
"""

import json
import os

import numpy as np
from scipy.optimize import minimize

from config import (ACEPTACION_A_MAX, ACEPTACION_A_MIN, CREENCIA, TRAIN_DAYS, TRAIN_START, U_NIVELES, validar_aceptacion)
from pricing import prob_ganar, ubicacion_aceptacion

SEMILLA_CREENCIA = 20261214          # semilla por defecto del muestreo de las cotizaciones históricas
ARCHIVO_CREENCIA = "creencia.json"
_COTAS = ((ACEPTACION_A_MIN, ACEPTACION_A_MAX), (0.05, 10.0), (0.0, 5.0))   # a0, b > 0, γ ≥ 0


def _neg_loglik(theta, ltr, u, gano, ltr_ref) -> float:
    a0, b, gamma = theta
    p = prob_ganar(u, ubicacion_aceptacion(ltr, ltr_ref, a0, gamma), b).clip(1e-12, 1.0 - 1e-12)
    return float(-np.sum(gano * np.log(p) + (1.0 - gano) * np.log1p(-p)))


def _ltr_de_estimacion(market) -> tuple:
    """(ltr (R, 194), texto): los LTR de los 194 hubs de los que salen las cotizaciones históricas, y de dónde son. Con el mercado
    del generador (`market.fuente` o `market.fuente_tablas`), los del banco de entrenamiento (régimen "entrenamiento"), que es el
    mercado en el que el planificador "ha cotizado"; con los datos reales, los días de entrenamiento. Si el banco no es el único de
    194 hubs (un .npz de un tamaño, el formato anterior), se usan los días reales: así la creencia no depende del tamaño de la red."""
    f = market.fuente if market.fuente is not None else market.fuente_tablas
    if f is not None:
        from mercado.fuente_generador import _ruta_existente
        ruta = _ruta_existente("entrenamiento", "train", market.num_nodes, f.get("carpeta"))
        archivo = os.path.join(ruta, "ltr.npy")
        if os.path.isdir(ruta) and os.path.exists(archivo):
            ltr = np.load(archivo, mmap_mode="r")                              # (escenarios, días, 194)
            if ltr.shape[-1] == market.ltr_hub_todos.shape[1]:
                return ltr.reshape(-1, ltr.shape[-1]), f"banco de entrenamiento {os.path.basename(ruta)} ({ltr.shape[0]} escenarios)"
    return market.ltr_hub_todos[TRAIN_START:TRAIN_DAYS], "días reales de entrenamiento"


def estimar_creencia(market, n_cotizaciones: int, semilla: int = SEMILLA_CREENCIA) -> tuple:
    """(a0, b, γ) estimados por máxima verosimilitud con `n_cotizaciones` cotizaciones históricas simuladas del mundo de `market`
    (ver el docstring del módulo). Determinista dada la semilla. No cambia `market`."""
    if n_cotizaciones < 30:
        raise ValueError(f"n_cotizaciones debe ser >= 30 (es {n_cotizaciones}): con menos no se identifican 3 parámetros")
    rng = np.random.default_rng(semilla)
    ltr_dias, _ = _ltr_de_estimacion(market)                                 # (R, 194): los 194 hubs, no solo los num_nodes de la red
    ltr = np.asarray(ltr_dias[rng.integers(0, ltr_dias.shape[0], n_cotizaciones), rng.integers(0, ltr_dias.shape[1], n_cotizaciones)],
                     dtype=np.float64)
    u = rng.choice(np.asarray(U_NIVELES, dtype=np.float64), n_cotizaciones)
    p_mundo = prob_ganar(u, ubicacion_aceptacion(ltr, market.ltr_ref, market.a0, market.gamma), market.b)
    gano = (rng.random(n_cotizaciones) < p_mundo).astype(np.float64)
    ajuste = minimize(_neg_loglik, x0=np.array([-0.5, 1.0, 0.5]), args=(ltr, u, gano, market.ltr_ref),
                      method="L-BFGS-B", bounds=_COTAS)
    if not ajuste.success:
        raise RuntimeError(f"no convergió la estimación de la creencia: {ajuste.message}")
    return tuple(float(x) for x in ajuste.x)


def leer_creencia(texto: str, market):
    """La creencia pedida en `texto` (por defecto config.CREENCIA) como (a0, b, γ), o None si pide "mundo" (creencia = mundo).
    ValueError si el formato no es ninguno de los de arriba."""
    t = (CREENCIA if texto is None else texto).strip().lower()
    if t == "mundo":
        return None
    if t.startswith("estimada:"):
        partes = t.split(":")[1:]
        try:
            n = int(partes[0])
            semilla = int(partes[1]) if len(partes) > 1 else SEMILLA_CREENCIA
            if len(partes) > 2:
                raise ValueError
        except ValueError:
            raise ValueError(f"CREENCIA={texto!r}: el formato es estimada:N o estimada:N:semilla (enteros)") from None
        return estimar_creencia(market, n, semilla)
    try:
        a0, b, gamma = (float(x) for x in t.split(","))
    except ValueError:
        raise ValueError(f"CREENCIA={texto!r}: usa 'mundo', 'estimada:N[:semilla]' o 'a0,b,gamma'") from None
    validar_aceptacion(b, gamma, ACEPTACION_A_MIN, ACEPTACION_A_MAX)
    return (a0, b, gamma)


def aplicar_creencia(market, texto: str = None, output_dir: str = None) -> str:
    """Fija en `market` la creencia que pide `texto` (por defecto config.CREENCIA, la de la corrida), antes de calcular nada que
    dependa de ella (estadísticas del agente, planes de B2 y B3) y DESPUÉS de adjuntar la fuente (la estimación lee el banco de
    entrenamiento). Con "mundo" no toca nada. Si se da `output_dir`, deja ahí creencia.json con el mundo y la creencia.
    Devuelve una línea para el log."""
    texto = CREENCIA if texto is None else texto
    creencia = leer_creencia(texto, market)
    if creencia is None:
        return "Creencia sobre la aceptación: = mundo (CREENCIA=mundo)"
    market.fijar_creencia(*creencia)
    mundo = (market.a0, market.b, market.gamma)
    origen = _ltr_de_estimacion(market)[1] if texto.strip().lower().startswith("estimada:") else "valores explícitos"
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, ARCHIVO_CREENCIA), "w", encoding="utf-8") as f:
            json.dump(dict(pedido=texto, num_nodes=market.num_nodes, origen_ltr=origen,
                           mundo=dict(zip(("a0", "b", "gamma"), mundo)),
                           creencia=dict(zip(("a0", "b", "gamma"), creencia))), f, indent=2)
    fmt = lambda t: f"a0={t[0]:+.3f} b={t[1]:.3f} γ={t[2]:.3f}"
    return f"Creencia sobre la aceptación ({texto}; LTR: {origen}): {fmt(creencia)} | mundo: {fmt(mundo)}"
