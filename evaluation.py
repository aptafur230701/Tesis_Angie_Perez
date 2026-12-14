"""
evaluation.py
=============
Evaluación posterior al entrenamiento:
  · ejecutar_lote                — corre una política sobre B episodios a la vez en el entorno (GPU)
  · evaluar_escenarios_simulados     — DRL y B1, B2, B3 sobre los mismos escenarios simulados con día
                                   de salida en el período de PRUEBA (octubre), + UB-IM (cota)
  · resumen_metodos              — márgenes, gaps, aceptación y métricas operativas por método
  · save_results, plot_*         — Excel y figuras

Split temporal (config.periodos): el proceso de mercado, el DRL y las tablas de B2 y B3 salen solo de los días
de entrenamiento; la validación (sep) elige el checkpoint; aquí se reporta sobre prueba (oct). La única
cota es UB-IM (información del mercado), que se resuelve escenario a escenario con el escenario evaluado.

Arnés único: cada política corre sobre TODOS los episodios a la vez en
`VectorRoutingEnv`, en el dispositivo (la GPU en el servidor). En cada paso la política elige destino y precio
para las filas activas; si la carga se pierde, vuelve a decidir en el mismo nodo con la lane enmascarada. El DRL
decide en un solo forward batcheado y los baselines (B1, B2, B3, baselines/politicas.py) también deciden para
todas las filas a la vez, con la `ObsLote` del entorno (máscara, tablero observado, nodo y hora). Nadie
ve el competidor. Todos los métodos corren sobre el MISMO `Escenarios` (los
mismos tableros y competidores: números aleatorios comunes).

Métodos reportados:
  · DRL                  — destino y precio del DRL.
  · B1, B2, B3           — destino del baseline, precio con REGLA_PRECIO_BASELINES (miope).
Si la tabla de la DP es "no tratable" a ese tamaño (tabla None, baselines/dp_relajada.py), B3 no se calcula y el
resumen lo reporta como "no tratable" (un resultado válido, no un error).

El margen de una ruta es la suma del reward de cada lane en USD con el precio cotizado
(env.last_raw_reward: p·d − c si se ganó la carga, −c si fue VACÍO, 0 en un rechazo).

El harness también sabe correr "DRL-dest+<regla>" (destino del DRL, precio con mediana, miope o la tabla de B3): solo lo
usa validate_pricing; el aporte del precio se reporta con la ablación (comparar_ablacion.py).
"""

import hashlib
import os
import pickle
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from config import (
    DEVICE, MAX_DURATION, MARKET_DIAS_EPISODIO,
    MARKET_SEED_EVAL, MARKET_M_EVAL_WORLDS, REGLA_PRECIO_BASELINES, REPOSICION_MAX_MILLAS, UBIM_DT_HORAS,
    REWARD_SCALE_FACTOR, get_val_worlds, get_test_worlds,
)
from baselines.politicas import (
    ObsLote, PoliticaB1, PoliticaB2, PoliticaB3, calcular_ev_esperado, cotizar_regla,
)
from baselines.b3_memoria import PoliticaB3Memoria
from baselines.pronostico_mercado import ModeloPronostico, cargar_o_ajustar_pronostico
from greedy_rollout import EntradasAgente, construir_features, contexto_agente
from model.encoder import COT_COLS
from pricing import REGLAS_PRECIO, U_NIVELES_ARR, N_NIVELES, prob_ganar, prob_ganar_t, ubicacion_aceptacion_t, precios_niveles_t
from routing_env import VectorRoutingEnv
from baselines.dp_relajada import FRAC_MEMORIA_LIBRE, PENALIZACION_USD, es_falta_de_memoria, memoria_libre
from reglas_precio import crear_regla
from config import COTIZACIONES_MAX_POR_NODO
from baselines.ub_im import solve_ub_im_lote
from mercado.market_process import FIRMA_COMPETIDOR
from stats_analysis import gap_pct, ic_bootstrap_media

_BASELINES = ("B1", "B2", "B3")   # no dependen del agente: se calculan una vez y se cachean
_METODOS = ("DRL",) + _BASELINES
# Nombre visible de cada método en los reportes (los códigos internos — "DRL-dest+miope", "UB-IM", … — quedan en
# los datos y en escenarios_AM.csv), qué decide (columnas "destino" y "precio" del resumen) y el grupo en que se reporta.
_PRECIO_TRAMO = "El que maximiza la ganancia esperada del tramo, sin mirar los siguientes"
NOMBRE = {
    "DRL": "DRL (modelo propuesto)",
    "B1": "B1 · Mejor tramo inmediato",
    "B2": "B2 · Plan con promedios",
    "B3": "B3 · Programación dinámica",
    "UB-IM": "Máximo teórico (información del mercado)",
}
DECISION = {
    "DRL": ("El DRL, pensando en todo el ciclo", "El DRL, según el mercado del día"),
    "B1": ("La ciudad con mayor ganancia esperada en el próximo tramo", _PRECIO_TRAMO),
    "B2": ("En cada ciudad replanifica el resto de la ruta con cargas y tarifas promedio", _PRECIO_TRAMO),
    "B3": ("Tabla de programación dinámica calculada con el mercado promedio",
           f"El de la misma tabla (hasta {COTIZACIONES_MAX_POR_NODO} intentos por ciudad)"),
    "UB-IM": ("Conoce de antemano el mercado de todo el ciclo (cargas, tarifas y aceptación de cada día)",
              "El mejor nivel para cada carga, sin conocer la oferta del competidor"),
}
GRUPO_DRL, GRUPO_BASELINES, GRUPO_COTAS = (
    "Modelo propuesto",
    "Métodos de comparación",
    "Referencias (no son métodos aplicables en la práctica)")


def _grupo(metodo: str) -> str:
    if metodo == "DRL":
        return GRUPO_DRL
    return GRUPO_COTAS if metodo.startswith("UB-") else GRUPO_BASELINES


# El método "DRL" cuando se entrenó con una regla de precio (ablación, main.py --precio).
_PRECIO_ENTRENADO = {
    "mediana": "Regla fija: mediana en todos los tramos",
    "miope": "Regla fija: la que maximiza la ganancia esperada del tramo",
}


def _describir(metodo: str, precio_drl: str = None) -> dict:
    destino, precio = DECISION.get(metodo, ("", ""))
    nombre = NOMBRE.get(metodo, metodo)
    if metodo == "DRL" and precio_drl in _PRECIO_ENTRENADO:
        nombre, precio = f"DRL (precio {precio_drl})", _PRECIO_ENTRENADO[precio_drl]
    return {"grupo": _grupo(metodo), "nombre": nombre, "destino": destino, "precio": precio}
NOTA_NO_TRATABLE = ("no se calcula: con este número de ciudades el cálculo es demasiado largo o no cabe en memoria")


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ── Políticas del arnés ──────────────────────────────────────

class PoliticaBaseline:
    """Una política baseline (B1, B2, B3) sobre el lote: lee la `ObsLote` del entorno y decide destino y precio de
    todas las filas a la vez, en el dispositivo."""

    def __init__(self, politica, nombre: str):
        self.p, self.nombre = politica, nombre
        self.precio = "regla"

    def decidir(self, env, masks, activo) -> tuple:
        return self.p.decidir(ObsLote.del_entorno(env, masks, con_mercado=getattr(self.p, "usa_mercado", False)), activo)


class PoliticaDRL:
    """El agente como política del arnés: destino con la cabeza de destino (argmax, batcheado en el dispositivo);
    precio con la cabeza de precio (precio="drl"), con una regla fija (comparación a ruta fija) o con la tabla de B3 ("dp").
    Lee el estado observable del entorno (las mismas features que en el entrenamiento)."""

    def __init__(self, ctx, precio: str = "drl"):
        if precio not in ("drl", "dp") and precio not in REGLAS_PRECIO:
            raise ValueError(f"precio desconocido: {precio!r}")
        if precio == "dp" and "B3" not in ctx.politicas:
            raise ValueError('precio="dp" necesita la tabla de la DP (B3); a este tamaño no se calculó')
        self.ctx, self.precio = ctx, precio
        self.nombre = "DRL" if precio == "drl" else f"DRL-dest+{precio}"

    def decidir(self, env, masks, activo) -> tuple:
        c = self.ctx
        with torch.no_grad():
            feats = construir_features(env, c.entradas(env))
            h_t, emb = contexto_agente(c.agent, feats)
            cot = feats["node_feats"][..., COT_COLS]
            a, o = c.agent.decoder.greedy_cotizacion(h_t, emb, masks, feats["opciones"], cot)
        if self.precio == "dp":
            b3 = c.politicas["B3"]
            obs = ObsLote.del_entorno(env, masks, con_mercado=getattr(b3, "usa_mercado", False))
            o = b3.precio_en(obs, a, activo)
        elif self.precio != "drl":
            obs = ObsLote.del_entorno(env, masks)
            o = cotizar_regla(obs, a, c.politicas["B1"]._est(env.device), self.precio)
        return a, o


# ── Arnés: una política, B episodios ─────────────────────────

def ejecutar_lote(politica, env, escenarios, nodos, distance_arr) -> list:
    """Corre `politica` sobre los B episodios de `escenarios` (nodos de inicio `nodos`) y devuelve una lista de B dicts
    con las métricas de cada ruta.

    Métricas: margen (suma de env.last_raw_reward, más PENALIZACION_USD si el ciclo falla: la misma penalización del
    entrenamiento y de la DP de B3), violacion (no cerró el ciclo en casa dentro de max_duration; no salir
    de casa por no tener ninguna jugada, env.sin_salida, no es violación), frac_millas_cargadas, n_cargas,
    duracion, ms_decision (tiempo de decisión por paso: el del lote dividido por las filas activas), ruta (solo
    viajes), n_cotizaciones, n_ganadas, horas_rechazo, niveles (lista) y n_bajo_be (cargas ganadas a un precio menor
    que el costo por milla de la lane).
    Detalle por arco: `pasos` (una entrada por step: cotización ganada, cotización perdida, viaje vacío, con el nivel, el percentil u, el precio cotizado, la mediana, P(ganar), el precio del competidor,
    las millas, el reward del paso y el estado del mercado de la decisión) y `ruta_precios`, la misma ruta en texto,
    p. ej. "3→7 cotiza 2.95 USD/mi (u=0.6) ✗ | 3→5 cotiza 2.80 USD/mi (u=0.4) ✓ | 5→3 vacío".
    """
    masks = env.reset(escenarios, nodos)
    B = env.B
    activo = env.active.clone()
    sin_salida = env.sin_salida.cpu().numpy()
    filas = torch.arange(B, device=env.device)
    log, t_dec, n_dec = [], 0.0, 0
    for _ in range(env.max_steps):
        if not bool(activo.any()):
            break
        _sync()
        t0 = time.perf_counter()
        a, o = politica.decidir(env, masks, activo)
        _sync()
        t_dec += time.perf_counter() - t0
        n_dec += int(activo.sum())
        cur = env.current_node
        antes = dict(
            a=a, o=o, activo=activo, i=cur, t=env.time_elapsed.double(), precios_a=env.precios_row[filas, a],
            mediana=env.rate_row_obs[filas, a].double(), a_creida=env.ubicacion, b_creida=env.pendiente,
            a_real=env.ubicacion_real, b_real=env.pendiente_real, dia=env.current_day, ltr=env.ltr_actual,
            ind_i=env.market_index[filas, cur], ind_j=env.market_index[filas, a], n_rech=env.n_rechazos,
            costo_a=env.cost_rows[filas, a],
        )
        _, term, masks = env.step(a, o)
        despues = dict(raw=env.last_raw_reward.double(), cotizo=env.last_cotizo, gano=env.last_gano,
                       precio=env.last_precio, pcomp=env.last_precio_competidor,
                       t2=env.time_elapsed.double(), viol=env.last_time_violation, term=term)
        log.append({k: v.cpu().numpy() for k, v in {**antes, **despues}.items()})
        activo = activo & ~term
    ms = 1000.0 * t_dec / n_dec if n_dec else float("nan")
    dur = env.time_elapsed.double().cpu().numpy()
    nodos = env.start_node.cpu().numpy()
    return [_metricas_episodio(b, log, int(nodos[b]), bool(sin_salida[b]), float(dur[b]), ms,
                               distance_arr) for b in range(B)]


def _metricas_episodio(b, log, casa, sin_salida, duracion, ms, distance_arr) -> dict:
    """Las métricas de `ejecutar_lote` para el episodio b, a partir del registro por paso (numpy)."""
    ruta = [casa]
    margen = millas_carg = millas_tot = horas_rech = 0.0
    n_cargas = n_cot = n_bajo_be = 0
    niveles, pasos = [], []
    cerro = sin_salida                                  # sin ninguna jugada desde casa: no sale (válido)
    for L in log:
        if not L["activo"][b]:
            break
        i, a, o = int(L["i"][b]), int(L["a"][b]), int(L["o"][b])
        cotizo, gano = bool(L["cotizo"][b]), bool(L["gano"][b])
        raw = float(L["raw"][b])
        t_antes, t_despues = float(L["t"][b]), float(L["t2"][b])
        mediana = float(L["mediana"][b])
        d_ia = float(distance_arr[i, a])
        break_even = float(L["costo_a"][b] / d_ia) if (o < N_NIVELES and a != i) else float("nan")
        margen += raw
        u = float(U_NIVELES_ARR[o]) if cotizo else float("nan")
        pasos.append(dict(
            paso=len(pasos) + 1, desde=i, hacia=a,
            accion=(("cotiza y gana" if gano else "cotiza y pierde") if cotizo else "viaja vacío"),
            nivel=o if cotizo else None, u=u,
            precio_cotizado_usd_mi=float(L["precios_a"][b, o]) if cotizo else float("nan"),
            mediana_usd_mi=mediana,
            p_ganar_creida=float(prob_ganar(u, float(L["a_creida"][b]), float(L["b_creida"]))) if cotizo else float("nan"),
            p_ganar_real=float(prob_ganar(u, float(L["a_real"][b]), float(L["b_real"]))) if cotizo else float("nan"),
            precio_competidor_usd_mi=float(L["pcomp"][b]) if cotizo else float("nan"),
            millas=0.0 if (cotizo and not gano) else d_ia,
            reward_usd=raw, horas_transcurridas=t_antes, horas_paso=t_despues - t_antes, break_even_usd_mi=break_even,
            # Estado del mercado en la decisión (validate_pricing lo usa para estudiar el precio).
            dia_abs=int(L["dia"][b]), ltr=float(L["ltr"][b]), a_creida=float(L["a_creida"][b]),
            b_creida=float(L["b_creida"]), a_real=float(L["a_real"][b]), b_real=float(L["b_real"]),
            indice_origen=float(L["ind_i"][b]), indice_destino=float(L["ind_j"][b]),
            rechazos_previos=int(L["n_rech"][b]),
        ))
        if cotizo:
            n_cot += 1
            niveles.append(o)
        if cotizo and not gano:
            horas_rech += t_despues - t_antes
        else:                                             # viajó (ganó o VACÍO)
            ruta.append(a)
            millas_tot += d_ia
            if gano:
                millas_carg += d_ia
                n_cargas += 1
                if raw < 0:                               # ganó por debajo del costo de la lane
                    n_bajo_be += 1
        if L["term"][b]:
            cerro = (len(ruta) > 1 and ruta[-1] == casa) and not bool(L["viol"][b])
            break
    if not cerro:
        margen += PENALIZACION_USD
    return dict(
        margen=margen, violacion=not cerro,
        frac_millas_cargadas=millas_carg / millas_tot if millas_tot > 0 else float("nan"),
        millas_totales=millas_tot, millas_cargadas=millas_carg, n_cargas=n_cargas, duracion=duracion,
        ms_decision=ms, ruta=ruta, n_cotizaciones=n_cot, n_ganadas=n_cargas, horas_rechazo=horas_rech,
        niveles=niveles,
        n_bajo_be=n_bajo_be, pasos=pasos, ruta_precios=ruta_con_precios(pasos),
        precios_por_arco=precios_por_arco(pasos),
    )


def precios_por_arco(pasos) -> str:
    """Los arcos recorridos con el precio al que se ganó la carga (USD/milla), una línea por arco, p. ej.
    "1-5: 2.40" o "5-3: vacío". Es el precio con que se calcula el margen de la ruta."""
    lineas = []
    for p in pasos:
        tramo = f"{p['desde']}-{p['hacia']}"
        if p["accion"] == "viaja vacío":
            lineas.append(f"{tramo}: vacío")
        elif p["accion"] == "cotiza y gana":
            lineas.append(f"{tramo}: {p['precio_cotizado_usd_mi']:.2f}")
    return "\n".join(lineas)


def ruta_con_precios(pasos) -> str:
    """La ruta en texto, un tramo por paso: precio cotizado y si se ganó (✓) o se perdió (✗), viaje vacío."""
    partes = []
    for p in pasos:
        tramo = f"{p['desde']}→{p['hacia']}"
        if p["accion"] == "viaja vacío":
            partes.append(f"{tramo} vacío")
        else:
            marca = "✓" if p["accion"] == "cotiza y gana" else "✗"
            partes.append(f"{tramo} cotiza {p['precio_cotizado_usd_mi']:.2f} USD/mi (u={p['u']:.1f}) {marca}")
    return " | ".join(partes)


class ContextoEval:
    """Datos, entorno y políticas comunes de una evaluación."""

    def __init__(self, agent, market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes,
                 avail_expected_arr, reward_global_p95, precio_drl: str = "aprendido"):
        self.agent = None if agent is None else agent.to(DEVICE).eval()
        self.market, self.tabla = market, tabla
        self.T = np.asarray(time_matrix, dtype=float)
        self.dist, self.diesel, self.N = distance_arr, diesel_arr, num_nodes
        self.avail, self.p95 = avail_expected_arr, reward_global_p95
        self.est = market.estadisticas_dow(distance_arr, diesel_arr)            # entrada del DRL, una vez por evaluación
        self.ev = calcular_ev_esperado(market, distance_arr, diesel_arr)     # la tabla de B2 (solo entra a la huella del caché)
        self.env = VectorRoutingEnv(time_matrix, distance_arr, diesel_arr, market, device=DEVICE)
        self._entradas = None
        # La regla con la que se entrenó el DRL ("DRL" cotiza con ella; las "DRL-dest+x" la reemplazan por x).
        self.regla_drl = crear_regla(precio_drl, self.T, distance_arr, diesel_arr, DEVICE)
        b1 = PoliticaB1(self.T, distance_arr, diesel_arr)
        t0 = time.perf_counter()
        b2 = PoliticaB2(market, self.T, distance_arr, diesel_arr)
        self.t_init_b2 = time.perf_counter() - t0       # parte de la preparación de B2 (la otra es su tabla)
        self.politicas = {"B1": b1, "B2": b2}
        self.tiempos = {}                               # {baseline: columnas de tiempo de sus filas} y "UB-IM"
        if tabla is not None:                      # None: la DP es "no tratable" ⇒ sin B3
            if market.fuente_tablas is None:       # días reales: no hay banco del que estimar un pronóstico, B3 es el de la tabla global
                self.politicas["B3"] = PoliticaB3(tabla, self.T, distance_arr, diesel_arr)
            else:                                  # tablas del generador: B3 lee el estado del mercado y planifica cada episodio
                t0 = time.perf_counter()
                modelo = ModeloPronostico(cargar_o_ajustar_pronostico(market), market.tablas)
                self.politicas["B3"] = PoliticaB3Memoria(tabla, market, self.T, distance_arr, diesel_arr, modelo,
                                                         tiempo_prep=time.perf_counter() - t0)
        self.baselines = tuple(b for b in _BASELINES if b in self.politicas)

    def entradas(self, env) -> EntradasAgente:
        if self._entradas is None:
            self._entradas = EntradasAgente.crear(env, self.avail, self.est, self.p95, regla=self.regla_drl)
        return self._entradas

    def politica(self, nombre: str):
        """La política del arnés para el método `nombre` (DRL, DRL-dest+<regla>, DRL-dest+dp o un baseline)."""
        if nombre == "DRL":
            return PoliticaDRL(self, "drl")
        if nombre.startswith("DRL-dest+"):
            return PoliticaDRL(self, nombre.split("+", 1)[1])
        return PoliticaBaseline(self.politicas[nombre], nombre)


# ── Escenarios de evaluación ─────────────────────────────────────

def _asignacion_balanceada(n_valores: int, M: int, rng) -> np.ndarray:
    """M valores en [0, n_valores) donde cada uno aparece ⌊M/n⌋ o ⌈M/n⌉ veces, en orden aleatorio."""
    base = np.tile(np.arange(n_valores), -(-M // n_valores))[:M]
    return rng.permutation(base)


def dias_de_salida(num_dias: int) -> int:
    """Cuántos de los primeros días de un período de `num_dias` días sirven de salida: los que dejan ver
    MARKET_DIAS_EPISODIO días distintos sin salir del período. Más tarde el entorno se queda sin días y repite el
    último."""
    return max(1, num_dias - MARKET_DIAS_EPISODIO + 1)


def disenar_escenarios(num_nodes: int, M: int, market, periodo: str = "test",
                   semilla: int = MARKET_SEED_EVAL) -> dict:
    """Diseño de M episodios con día de salida en `periodo` ("val" o "test", `MarketProcess.periodo`) a partir
    de `semilla`.

    Cada nodo aparece ⌊M/N⌋ o ⌈M/N⌉ veces y cada día de la semana ⌊M/7⌋ o ⌈M/7⌉ veces; los
    dos se barajan por separado, así que el día no queda atado al nodo. start_day es un día absoluto del período
    con ese día de la semana, elegido entre los que dejan el episodio completo dentro del período (con octubre:
    oct 1–26). Los escenarios (cargas y competidores) se sortean después en el dispositivo con la misma semilla
    (`escenarios_eval`, con dia_max = último día del período).
    """
    ini, fin = market.periodo(periodo)
    rng = np.random.default_rng(semilla)
    nodos = _asignacion_balanceada(num_nodes, M, rng)
    dows = _asignacion_balanceada(7, M, rng)
    dias = ini + np.arange(dias_de_salida(fin - ini))
    dow_dia = market.dia_semana(dias)
    inicio = np.array([rng.choice(dias[dow_dia == d]) for d in dows], dtype=np.int64)
    return dict(nodo=nodos.astype(np.int64), dow=dows.astype(np.int64), start_day=inicio, dia_max=fin - 1)


def mundos_de_evaluacion(market, periodo: str = "test") -> int:
    """M, el número de escenarios de evaluación del `periodo`: con "datos", MARKET_M_EVAL_WORLDS; con "generador", los del banco del
    período para este tamaño de red (get_val_worlds o get_test_worlds, y en la prueba como mucho MARKET_M_EVAL_WORLDS): no se pueden pedir
    más episodios que escenarios."""
    if market.fuente is None:
        return MARKET_M_EVAL_WORLDS
    if periodo == "val":
        return get_val_worlds(market.num_nodes)
    return min(get_test_worlds(market.num_nodes), MARKET_M_EVAL_WORLDS)


def escenarios_eval(market, dia0_abs, dia_max_abs: int, semilla: int, periodo: str = "test"):
    """Los escenarios simulados de los episodios (uno por día de salida `dia0_abs`): cargas y competidores del
    proceso, sorteados en el dispositivo con `semilla`. Ningún día pasa de `dia_max_abs` (el fin del período).
    `periodo` ("val" o "test") solo cuenta con la fuente "generador": decide de qué banco salen los escenarios."""
    g = torch.Generator(device=DEVICE).manual_seed(int(semilla))
    return market.episodios(periodo, np.asarray(dia0_abs), MARKET_DIAS_EPISODIO, dia_max_abs, g)


# ── UB-IM ─────────────────────────────────────────────────────

def escenarios_ub_im(market, escenarios) -> tuple:
    """(loads (M, D, N, N), precios (M, D, N, N, K), P (M, D, N, K)) para solve_ub_im_lote, en el dispositivo de los
    escenarios: el día d es el tablero que ve el entorno al llegar el día dia0 + d (recortado al último día con datos).
    precios son los USD/milla de cada nivel con los cuantiles del escenario y P = σ(a − b·logit(u_k)) del hub de origen ese día, con a del LTR* del escenario
    y la aceptación del MUNDO (es una cota del proceso verdadero; sin creencia fijada coincide con lo que observa el agente). Los competidores de las cargas NO se usan: UB-IM no los conoce."""
    tab = market.tensores(escenarios.loads.device)
    dev = escenarios.loads.device
    D = escenarios.loads.shape[1]
    u_niv = torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64, device=dev)
    precios = precios_niveles_t(escenarios.cuant[:, :D].double(), u_niv, tab["pct"])             # (M, D, N, N, K)
    a = ubicacion_aceptacion_t(escenarios.ltr, tab["ltr_ref"], tab["a0"], tab["gamma"])           # (M, D, N)
    P = prob_ganar_t(u_niv, a[..., None], tab["b"])                                              # (M, D, N, K)
    return escenarios.loads, precios, P


def bytes_por_escenario_ub_im(num_nodes: int, dias: int) -> int:
    """Memoria aproximada que ocupa un escenario en solve_ub_im_lote, en float64: el valor X (franjas, N); por día,
    cuantiles, precios y rewards (N, N, K); los ~5 temporales (N, N, K) de las cotizaciones y ~10 (N, N)."""
    franjas = int(np.floor(MAX_DURATION / UBIM_DT_HORAS + 1e-9)) + 2
    por_nivel = num_nodes * num_nodes * len(U_NIVELES_ARR)
    return 8 * (franjas * num_nodes + 3 * dias * por_nivel + 5 * por_nivel + 10 * num_nodes * num_nodes)


def bloque_ub_im(num_nodes: int, dias: int, device=None, libre: int = None) -> int:
    """Escenarios por bloque de UB-IM (primer intento, ver ub_im): los que quepan en FRAC_MEMORIA_LIBRE de la memoria
    libre de la GPU (`libre`, bytes; None ⇒ se consulta; en CPU, 256). El resultado no depende del bloque (la DP de
    cada escenario es independiente); con menos bloques se repite menos el loop de Python sobre las franjas de 5 min,
    que es lo que más tarda de la evaluación en redes grandes."""
    if libre is None:
        libre = memoria_libre(device if device is not None else DEVICE)
    if libre is None:
        return 256
    return max(1, int(FRAC_MEMORIA_LIBRE * libre // bytes_por_escenario_ub_im(num_nodes, dias)))


def ub_im(market, escenarios, time_matrix, distance_arr, diesel_arr, start_nodes, bloque: int = None) -> np.ndarray:
    """UB-IM de M escenarios (baselines.ub_im.solve_ub_im_lote): valor esperado de la mejor política que conoce de
    antemano el mercado completo del ciclo (no el competidor), vía DP hacia atrás en el dispositivo. Estado (nodo,
    franja de UBIM_DT_HORAS, rechazos de la visita): el camión puede revisitar nodos. Los insumos se arman por
    bloques de escenarios para no tener los precios de todos a la vez (`bloque`; None ⇒ bloque_ub_im, según la memoria libre). Si un
    bloque no cabe en memoria (redes grandes), se parte por la mitad y se repite: se calcula a cualquier tamaño."""
    if not bloque:
        dias, num_nodes = escenarios.loads.shape[1:3]
        bloque = bloque_ub_im(num_nodes, dias, escenarios.loads.device)
    out = np.empty(escenarios.B)
    ini = 0
    while ini < escenarios.B:
        idx = np.arange(ini, min(ini + bloque, escenarios.B))
        try:
            loads, precios, P = escenarios_ub_im(market,
                                                 escenarios.tomar(torch.as_tensor(idx, device=escenarios.loads.device)))
            out[idx] = solve_ub_im_lote(np.asarray(start_nodes)[idx], np.asarray(time_matrix, dtype=float), precios, P,
                                        loads, distance_arr, diesel_arr, MAX_DURATION, PENALIZACION_USD, bloque=bloque)
            ini += len(idx)
            continue
        except Exception as e:                                               # noqa: BLE001
            if not es_falta_de_memoria(e) or len(idx) == 1:
                raise
        # Fuera del except: el traceback ya no retiene los tensores del intento.
        loads = precios = P = None
        bloque = len(idx) // 2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  UB-IM: sin memoria; se sigue con bloques de {bloque} escenarios.", flush=True)
    return out


# ── Filas, caché y combinación ────────────────────────────────

# Tiempos (s) del método, repetidos en sus filas: preparación (tabla), evaluación de todos los escenarios y, en los
# baselines, el cálculo de UB-IM.
_COLS_TIEMPO = ("t_prep_s", "t_eval_s", "t_ub_im_s")

_COLS_METRICAS = ("margen", "violacion", "frac_millas_cargadas", "millas_totales", "millas_cargadas", "n_cargas", "duracion", "ms_decision", "ruta",
                  "ruta_precios", "precios_por_arco", "pasos", "n_cotizaciones", "n_ganadas", "horas_rechazo", "niveles",
                  "n_bajo_be")


def _fila(modo, escenario, nodo, dia_abs, dow, metodo, m, ub_im_val) -> dict:
    fila = {
        "modo": modo, "escenario": escenario, "nodo_inicio": int(nodo),
        "dia_abs": int(dia_abs), "start_day_idx": int(dia_abs), "dia_semana": int(dow), "metodo": metodo,
    }
    fila.update({c: m[c] for c in _COLS_METRICAS})
    fila["ub_im"] = ub_im_val
    return fila


def _firma_cache(ctx, *partes) -> str:
    """Huella de lo que determina los baselines y la cota: los parámetros del mercado, el ev, la tabla V
    de B3, la regla de precio de los baselines, el diseño de la evaluación y el dispositivo (los escenarios se
    sortean con el generador del dispositivo). Si cambia algo de eso, el caché no se reutiliza."""
    h = hashlib.sha1(ctx.market.firma_params().encode())
    h.update(np.ascontiguousarray(ctx.ev).tobytes())
    if isinstance(ctx.politicas.get("B3"), PoliticaB3Memoria):      # en modo "datos" no se añade nada: la huella no cambia
        h.update(ctx.politicas["B3"].firma_memoria().encode())       # B3 con memoria no lee la tabla V: su huella es la del plan
    elif ctx.tabla is None:
        h.update(b"dp no tratable")
    else:
        h.update(np.ascontiguousarray(ctx.tabla.V).tobytes())
    h.update(repr((partes, _BASELINES, DEVICE.type, MAX_DURATION, REGLA_PRECIO_BASELINES, "escenarios en el dispositivo", "lote", "UB-IM",
                   FIRMA_COMPETIDOR,
                   COTIZACIONES_MAX_POR_NODO, PENALIZACION_USD, REPOSICION_MAX_MILLAS, tuple(U_NIVELES_ARR))).encode())
    return h.hexdigest()


def _faltantes(df: pd.DataFrame, nombres=_BASELINES) -> set:
    """Baselines de `nombres` que `df` no trae."""
    return set(nombres) - set(df["metodo"])


def _completar_con_baselines(df: pd.DataFrame, baselines_fn, nombres=_BASELINES) -> pd.DataFrame:
    """Añade al caché los baselines de B1/B2/B3 que le falten, con la cota ya calculada — sin recalcularla ni
    recalcular los demás baselines. Usado como `completar` en evaluar_escenarios_simulados."""
    faltan = _faltantes(df, nombres)
    if not faltan:
        return df
    print(f"  completando el caché con {sorted(faltan)}", flush=True)
    extra = baselines_fn(faltan, df.groupby("escenario")["ub_im"].first())
    return pd.concat([df, extra], ignore_index=True)


def _filas_con_cache(cache_path, firma, calcular, verbose=True, completar=None) -> pd.DataFrame:
    """Filas de B1, B2, B3 y la cota (no dependen del DRL): se calculan una vez y se reusan.

    cache_path None ⇒ sin caché. Un caché con otra firma se recalcula y se sobrescribe.
    completar : función df → df que añade lo que le falte al caché vigente (un baseline que el caché no
        traiga) sin recalcular la cota ni los demás baselines."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            c = pickle.load(f)
        if c.get("firma") == firma:
            df = c["df"]
            if completar is not None:
                df_nuevo = completar(df)
                if len(df_nuevo) != len(df):
                    _guardar_cache(cache_path, firma, df_nuevo)
                    df = df_nuevo
            if verbose:
                print(f"  baselines y UB-IM: reutilizados de {cache_path}")
            return df
    df = calcular()
    if cache_path:
        _guardar_cache(cache_path, firma, df)
    return df


def _guardar_cache(cache_path, firma, df) -> None:
    """A un temporal y después os.replace: otro proceso
    nunca lee un caché a medio escribir."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = f"{cache_path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"firma": firma, "df": df}, f)
    os.replace(tmp, cache_path)


def _combinar(base: pd.DataFrame, drl: pd.DataFrame) -> pd.DataFrame:
    """Une las filas de baselines y del DRL ordenadas por (escenario, método)."""
    df = pd.concat([base, drl], ignore_index=True)
    orden_m = {m: n for n, m in enumerate(_METODOS)}
    clave = pd.DataFrame({"m": df["escenario"], "n": df["metodo"].map(orden_m)})
    return df.iloc[clave.sort_values(["m", "n"], kind="stable").index].reset_index(drop=True)


# ── Evaluación: escenarios simulados ──────────────────────────────

class _Casos:
    """Los episodios de una evaluación: nodo de inicio, día de salida y escenario de cada caso."""

    def __init__(self, nodos, dia0_abs, dows, escenarios):
        self.nodos, self.dia0, self.dows = nodos, dia0_abs, dows
        self.M = len(nodos)
        self.escenarios = escenarios

    @classmethod
    def desde_diseno(cls, dis: dict, escenarios) -> "_Casos":
        """Los casos de `disenar_escenarios` con sus escenarios. Con la fuente "generador" el día de la semana de la salida es el
        del escenario (el diseño se hizo sobre días reales) y no hay día absoluto: dia0 = -1."""
        if escenarios.dow is None:
            return cls(dis["nodo"], dis["start_day"], dis["dow"], escenarios)
        return cls(dis["nodo"], np.full(len(dis["nodo"]), -1, dtype=np.int64),
                   escenarios.dow[:, 0].cpu().numpy().astype(np.int64), escenarios)

    def filas(self, modo, metodo, res, cota, tiempos: dict = None) -> list:
        """Filas del DataFrame para los resultados `res` (lista del lote) de `metodo`; cota[m] = ub_im. `tiempos`:
        valores de _COLS_TIEMPO del método (iguales en todas sus filas; así sobreviven al caché y van al CSV)."""
        comunes = {c: (tiempos or {}).get(c, float("nan")) for c in _COLS_TIEMPO}
        return [{**_fila(modo, m, self.nodos[m], self.dia0[m], self.dows[m], metodo, res[m], cota[m]), **comunes}
                for m in range(self.M)]


def _calentar(politica, env, casos) -> None:
    """Una decisión que se descarta, antes de medir: lo que se arma en la primera llamada (matrices en el dispositivo,
    kernels, entradas del agente) no entra en el tiempo de evaluación ni en los ms por decisión. Solo con la primera fila activa:
    las políticas deciden de todas formas para todo el lote, y B3 con memoria no paga el plan de las demás."""
    masks = env.reset(casos.escenarios, casos.nodos)
    activo = torch.zeros_like(env.active)
    if bool(env.active.any()):
        activo[torch.nonzero(env.active)[0, 0]] = True
    politica.decidir(env, masks, activo)
    _sync()


def _correr_baselines(ctx, casos, modo, nombres=None, verbose=True) -> dict:
    """{método: resultados del lote} de los baselines (todos, o solo los de `nombres`)."""
    out = {}
    for nombre in ctx.baselines:
        if nombres is not None and nombre not in nombres:
            continue
        prep = float("nan")
        if nombre == "B2":                  # su tabla se arma antes: no entra en la evaluación ni en los ms por decisión
            _sync()
            t0 = time.perf_counter()
            ctx.politicas["B2"].preparar(ctx.env.device)
            _sync()
            prep = ctx.t_init_b2 + time.perf_counter() - t0
        elif nombre == "B3":
            b3 = ctx.politicas["B3"]
            prep = b3.tiempo_prep if isinstance(b3, PoliticaB3Memoria) else ctx.tabla.tiempo_calculo
        politica = ctx.politica(nombre)
        _calentar(politica, ctx.env, casos)
        t0 = time.perf_counter()
        out[nombre] = ejecutar_lote(politica, ctx.env, casos.escenarios, casos.nodos, ctx.dist)
        evaluacion = time.perf_counter() - t0
        ctx.tiempos[nombre] = dict(t_prep_s=prep, t_eval_s=evaluacion)
        if verbose:
            print(f"  {modo}: {nombre} en {evaluacion:.1f} s", flush=True)
    return out


def _cotas(ctx, casos, modo, verbose=True) -> dict:
    """{m: ub_im} de cada caso: UB-IM resuelto con el escenario evaluado."""
    t0 = time.perf_counter()
    im = ub_im(ctx.market, casos.escenarios, ctx.T, ctx.dist, ctx.diesel, casos.nodos)
    ctx.tiempos["UB-IM"] = time.perf_counter() - t0
    if verbose:
        print(f"  {modo}: UB-IM en {ctx.tiempos['UB-IM']:.1f} s", flush=True)
    return {m: float(im[m]) for m in range(casos.M)}


def _filas_baselines(ctx, casos, modo, cache_path, firma, verbose) -> pd.DataFrame:
    """Filas de los baselines y UB-IM sobre `casos`: no dependen del agente (ctx.agent puede ser None)."""
    def baselines(faltan=None, cota_previa=None):
        if faltan is None:
            cota = _cotas(ctx, casos, modo, verbose)
        else:
            cota = {m: float(v) for m, v in cota_previa.items()}
        res = _correr_baselines(ctx, casos, modo, faltan, verbose)
        filas = []
        for nombre, r in res.items():
            ub = ctx.tiempos["UB-IM"] if faltan is None else float("nan")        # con caché previo no se recalcula
            filas += casos.filas(modo, nombre, r, cota, dict(ctx.tiempos[nombre], t_ub_im_s=ub))
        return pd.DataFrame(filas)

    def completar(df):
        return _completar_con_baselines(df, baselines, ctx.baselines)

    return _filas_con_cache(cache_path, firma, baselines, verbose, completar)


def _evaluar(ctx, casos, modo, cache_path, firma, verbose) -> pd.DataFrame:
    """Baselines y UB-IM (con caché) + DRL, sobre los mismos episodios."""
    base = _filas_baselines(ctx, casos, modo, cache_path, firma, verbose)
    cota = {m: float(v) for m, v in base.groupby("escenario")["ub_im"].first().items()}
    filas = []
    for nombre in ("DRL",):
        politica = ctx.politica(nombre)
        _calentar(politica, ctx.env, casos)
        t0 = time.perf_counter()
        res = ejecutar_lote(politica, ctx.env, casos.escenarios, casos.nodos, ctx.dist)
        evaluacion = time.perf_counter() - t0
        filas += casos.filas(modo, nombre, res, cota, dict(t_eval_s=evaluacion))   # preparación: el entrenamiento
        if verbose:
            print(f"  {modo}: {nombre} en {evaluacion:.1f} s", flush=True)
    df = _combinar(base, pd.DataFrame(filas))
    df.attrs["dp_no_tratable"] = ctx.tabla is None
    _avisar_si_supera_cota(df)
    return df


def evaluar_escenarios_simulados(agent, market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes,
                             avail_expected_arr, reward_global_p95, periodo="test",
                             M=None, verbose=True,
                             cache_path=None, semilla_eval=MARKET_SEED_EVAL, precio_drl: str = "aprendido") -> pd.DataFrame:
    """DRL y B1, B2, B3 sobre los mismos M escenarios simulados.

    Los escenarios salen el día `periodo` ("test" = octubre, lo que se reporta). El DRL y las tablas de los baselines
    se construyeron solo con días de entrenamiento. Los mismos escenarios se usan en todos los métodos. Devuelve un
    DataFrame largo: una fila por (escenario, método) con el margen en USD, la factibilidad, las
    métricas de cotización y operativas y la cota ub_im del escenario.

    semilla_eval : semilla del diseño y del sorteo de los M escenarios (MARKET_SEED_EVAL). Usar un cache_path distinto por semilla.
    cache_path : B1, B2, B3 y UB-IM no dependen del DRL, así que con una ruta se calculan una
        sola vez y se reusan entre corridas (mientras no cambie el proceso, la tabla V ni el diseño).
    """
    ctx = ContextoEval(agent, market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes,
                       avail_expected_arr, reward_global_p95, precio_drl=precio_drl)
    M = mundos_de_evaluacion(market, periodo) if M is None else M
    casos, dia_max, firma = _casos_simulados(ctx, num_nodes, M, periodo, semilla_eval)
    df = _evaluar(ctx, casos, "simulado", cache_path, firma, verbose)
    df.attrs["precio_drl"] = precio_drl
    return df


def calcular_baselines(market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes, periodo="test",
                       M=None, verbose=True, cache_path=None, semilla_eval=MARKET_SEED_EVAL) -> pd.DataFrame:
    """Solo lo que no depende del DRL (B1, B2, B3 y UB-IM), sin modelo, al mismo caché que usa
    evaluar_escenarios_simulados con estos argumentos: la evaluación posterior, EN LA MISMA MÁQUINA, lo reutiliza (los
    sorteos de los escenarios dependen de ella). Devuelve las filas de todos esos métodos."""
    ctx = ContextoEval(None, market, tabla, time_matrix, distance_arr, diesel_arr, num_nodes, None, None)
    M = mundos_de_evaluacion(market, periodo) if M is None else M
    casos, dia_max, firma = _casos_simulados(ctx, num_nodes, M, periodo, semilla_eval)
    return _filas_baselines(ctx, casos, "simulado", cache_path, firma, verbose)


def _casos_simulados(ctx, num_nodes, M, periodo, semilla) -> tuple:
    """(casos, último día utilizable, firma del caché) de los M episodios simulados de `periodo`."""
    dis = disenar_escenarios(num_nodes, M, ctx.market, periodo=periodo, semilla=semilla)
    escenarios = escenarios_eval(ctx.market, dis["start_day"], dis["dia_max"], semilla, periodo)
    casos = _Casos.desde_diseno(dis, escenarios)
    firma = _firma_cache(ctx, "simulado", num_nodes, M, semilla, ctx.market.periodo(periodo))
    return casos, dis["dia_max"], firma


def _avisar_si_supera_cota(df: pd.DataFrame) -> None:
    """UB-IM es cota del margen ESPERADO (sobre los competidores) de toda política: en un escenario una política con
    suerte puede superarla, pero el margen medio de cada método no debería. Avisa si alguno la supera."""
    ok = df["ub_im"].notna()
    for (modo, metodo), g in df[ok].groupby(["modo", "metodo"]):
        if g["margen"].mean() > g["ub_im"].mean():
            print(f"  ⚠ {metodo} ({modo}): margen medio {g['margen'].mean():.0f} > UB-IM "
                  f"{g['ub_im'].mean():.0f}: revisar UB-IM frente al entorno.")


# ── Resumen ───────────────────────────────────────────────────

def resumen_metodos(df: pd.DataFrame) -> pd.DataFrame:
    """Margen medio, gap contra UB-IM y métricas operativas, por (modo, método).

    Cada fila trae grupo, destino y precio (qué decide el método, ver DECISION) y dif_vs_drl_usd: margen del
    método − margen del DRL en los mismos escenarios (media pareada; negativo = por debajo del DRL).
    Métricas de cotización: u_medio (percentil u medio por cotización) y cargas_bajo_be_pct (% de las cargas ganadas
    cobradas por debajo del costo de la lane).
    El gap compara promedios sobre los mismos escenarios: (UB-IM − método) / |UB-IM| · 100.
    margen_medio va con su IC del 95 % por bootstrap sobre escenarios (BOOTSTRAP_B remuestreos,
    semilla fija): margen_ic95_low / margen_ic95_high. Cada grupo (modo, método) usa su
    propio Generator con la semilla fija, así que el IC no depende del orden de las filas.
    Se añade la fila de UB-IM (cota), separada de los métodos. Si df.attrs["dp_no_tratable"], B3 aparece como fila
    con nota "no tratable".
    """
    filas = []
    for modo, g in df.groupby("modo", sort=False):
        escenarios = g.drop_duplicates("escenario")
        drl = g[g["metodo"] == "DRL"].set_index("escenario")["margen"]

        def dif_vs_drl(serie_por_escenario):
            if drl.empty or (serie_por_escenario is drl):
                return float("nan") if drl.empty else 0.0
            d = (serie_por_escenario - drl).dropna()
            return float(d.mean()) if len(d) else float("nan")
        for metodo in [m for m in _METODOS if m in set(g["metodo"])]:
            gm = g[g["metodo"] == metodo]
            ic = ic_bootstrap_media(gm["margen"])
            n_gan = gm["n_ganadas"].sum()
            niv = [n for lista in gm["niveles"] for n in lista]
            filas.append({
                "modo": modo, "metodo": metodo, **_describir(metodo, df.attrs.get("precio_drl")), "n_escenarios": len(gm),
                "margen_medio": gm["margen"].mean(),
                "margen_ic95_low": ic[0], "margen_ic95_high": ic[1],
                "dif_vs_drl_usd": (0.0 if metodo == "DRL"
                                   else dif_vs_drl(gm.set_index("escenario")["margen"])),
                "gap_ub_im_pct": gap_pct(gm["ub_im"], gm["margen"]),
                "millas_totales_medias": gm["millas_totales"].mean(),
                "u_medio": float(np.mean(U_NIVELES_ARR[np.asarray(niv, dtype=int)])) if niv else float("nan"),
                "cargas_bajo_be_pct": 100.0 * gm["n_bajo_be"].sum() / n_gan if n_gan else float("nan"),
                "nota": None,
            })
        if df.attrs.get("dp_no_tratable"):
            filas.append({"modo": modo, "metodo": "B3", **_describir("B3"), "n_escenarios": 0,
                          "nota": NOTA_NO_TRATABLE})
        if escenarios["ub_im"].notna().any():
            ic = ic_bootstrap_media(escenarios["ub_im"])
            filas.append({"modo": modo, "metodo": "UB-IM", **_describir("UB-IM"),
                          "n_escenarios": int(escenarios["ub_im"].notna().sum()),
                          "margen_medio": escenarios["ub_im"].mean(),
                          "margen_ic95_low": ic[0], "margen_ic95_high": ic[1],
                          "dif_vs_drl_usd": dif_vs_drl(escenarios.set_index("escenario")["ub_im"]),
                          "nota": None})
    return pd.DataFrame(filas)


# Columnas del resumen de consola: (columna, encabezado, formato).
_COLS_CONSOLA = (
    ("metodo", "método", "{}"), ("precio", "precio", "{}"),
    ("margen_medio", "margen USD", "{:,.0f}"), ("dif_vs_drl_usd", "Δ vs DRL", "{:+,.0f}"),
    ("gap_ub_im_pct", "gap UB-IM %", "{:.1f}"), ("u_medio", "u cotizado", "{:.2f}"),
    ("cargas_bajo_be_pct", "bajo BE %", "{:.0f}"),
)


def imprimir_resumen(df: pd.DataFrame, titulo: str) -> None:
    """Resumen compacto para la consola, por modo y grupo (DRL, baselines, cotas).

    El detalle completo (IC, millas cargadas, dinero en la mesa, …) va al Excel."""
    res = resumen_metodos(df)
    print(f"\n  {titulo}")
    def fmt(v, f):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        try:
            return f.format(v)
        except (ValueError, TypeError):
            return str(v)
    for _, gk in res.groupby("modo", sort=False):
        print()
        tabla = [[enc for _, enc, _ in _COLS_CONSOLA]]
        for grupo, gg in gk.groupby("grupo", sort=False):
            tabla.append([f"· {grupo}"])
            for _, r in gg.iterrows():
                fila = [fmt(r.get(c), f) for c, _, f in _COLS_CONSOLA]
                if isinstance(r.get("nota"), str) and r["nota"] == NOTA_NO_TRATABLE:
                    fila = [r["metodo"], "no tratable"] + ["—"] * (len(_COLS_CONSOLA) - 2)
                tabla.append(fila)
        anchos = [max(len(f[i]) for f in tabla if len(f) > 1) for i in range(len(_COLS_CONSOLA))]
        for f in tabla:
            if len(f) == 1:
                print(f"    {f[0]}")
            else:
                print("    " + "  ".join(v.ljust(a) if i < 2 else v.rjust(a) for i, (v, a) in enumerate(zip(f, anchos))))
    if (res["nota"] == NOTA_NO_TRATABLE).any():
        print(f"\n  B3: {NOTA_NO_TRATABLE}")


# ── Output ────────────────────────────────────────────────────
def save_results(sim_df, resumen_rows, output_path):
    from excel_report import build_formatted_excel
    build_formatted_excel(sim_df, resumen_rows, output_path)
    print(f"Results saved → {output_path}")


def plot_ppo_diagnostics(training_log: list, num_nodes: int, output_path: str):
    """Gráfica 2×3 con métricas internas de PPO por update.

    Métricas graficadas
    -------------------
    Fila 1 : Reward promedio | Explained Variance | Entropía (destino y precio) | Rutas válidas
    Fila 2 : Policy Loss + Value Loss | KL Divergence | Clip Fraction | Cotización (aceptación y nivel)
    """
    try:
        import pandas as pd
        df = pd.DataFrame(training_log)

        fig, axes = plt.subplots(2, 4, figsize=(24, 10))
        fig.suptitle(
            f'PPO Internal Diagnostics — {num_nodes} nodes', fontsize=14
        )

        updates = df["update"].values

        def _plot(ax, y, title, ylabel, color, hline=None, hline_label=None):
            ax.plot(updates, y, linewidth=0.9, color=color)
            ax.set_title(title); ax.set_xlabel("PPO Update"); ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if hline is not None:
                ax.axhline(hline, color="red", linestyle="--", linewidth=0.8,
                           label=hline_label or f"{hline}")
                ax.legend(fontsize=8)

        # greedy_reward / greedy_valid_rate solo se registran cada log_freq
        # updates — el resto queda NaN en el DataFrame. dropna() evita que la
        # línea se corte en cada hueco.
        greedy_df = df.dropna(subset=["greedy_reward"]) if "greedy_reward" in df else None

        ax_reward = axes[0, 0]
        # La recompensa muestreada viene escalada y la greedy en USD: a la misma escala para compararlas.
        ax_reward.plot(updates, df["reward"] * REWARD_SCALE_FACTOR, linewidth=0.9, color="steelblue",
                       label="Sampled reward (con bonos)")
        if greedy_df is not None and not greedy_df.empty:
            ax_reward.plot(greedy_df["update"], greedy_df["greedy_reward"],
                           linewidth=1.4, color="darkorange", marker="o", markersize=3,
                           label="Greedy reward")
        ax_reward.set_title("Avg Reward per Update"); ax_reward.set_xlabel("PPO Update")
        ax_reward.set_ylabel("Reward"); ax_reward.grid(True, alpha=0.3); ax_reward.legend(fontsize=8)

        _plot(axes[0, 1], df["explained_var"], "Critic Explained Variance", "Expl. Var.", "mediumseagreen",
              hline=0.5, hline_label="threshold 0.5")
        ax_ent = axes[0, 2]
        ax_ent.plot(updates, df["entropy"], linewidth=0.9, color="mediumpurple", label="Destino")
        if "entropy_precio" in df:
            ax_ent.plot(updates, df["entropy_precio"], linewidth=0.9, color="seagreen", label="Precio")
        ax_ent.set_title("Policy Entropy"); ax_ent.set_xlabel("PPO Update"); ax_ent.set_ylabel("Entropy")
        ax_ent.grid(True, alpha=0.3); ax_ent.legend(fontsize=8)

        ax_valid = axes[0, 3]
        if greedy_df is not None and not greedy_df.empty:
            ax_valid.plot(greedy_df["update"], greedy_df["greedy_valid_rate"],
                          linewidth=1.4, color="teal", marker="o", markersize=3)
            ax_valid.set_ylim(-0.05, 1.05)
        ax_valid.set_title("Greedy Valid Route Rate"); ax_valid.set_xlabel("PPO Update")
        ax_valid.set_ylabel("Valid Rate"); ax_valid.grid(True, alpha=0.3)

        ax_loss = axes[1, 0]
        ax_loss.plot(updates, df["policy_loss"], linewidth=0.9, color="coral",    label="Policy loss")
        ax_loss.plot(updates, df["value_loss"],  linewidth=0.9, color="goldenrod", label="Value loss")
        ax_loss.set_title("Policy & Value Loss"); ax_loss.set_xlabel("PPO Update")
        ax_loss.set_ylabel("Loss"); ax_loss.grid(True, alpha=0.3); ax_loss.legend(fontsize=8)

        _plot(axes[1, 1], df["kl_divergence"], "Approx KL Divergence",   "KL",           "tomato",
              hline=0.02, hline_label="target 0.02")
        _plot(axes[1, 2], df["clip_fraction"], "PPO Clip Fraction",       "Clip Frac.",   "darkorange",
              hline=0.1, hline_label="ref 0.10")
        ax_cot = axes[1, 3]
        if "tasa_aceptacion" in df:
            ax_cot.plot(updates, df["tasa_aceptacion"], linewidth=0.9, color="steelblue", label="Aceptación")
            ax_cot.set_ylim(-0.05, 1.05)
            ax_cot.set_ylabel("Aceptación (rollout)")
            ax_niv = ax_cot.twinx()
            ax_niv.plot(updates, df["nivel_medio"], linewidth=0.9, color="darkorange", label="Nivel medio")
            ax_niv.set_ylim(-0.3, 9.3)
            ax_niv.set_ylabel("Nivel cotizado medio (0-9)")
            lineas = ax_cot.get_lines() + ax_niv.get_lines()
            ax_cot.legend(lineas, [l.get_label() for l in lineas], fontsize=8)
        ax_cot.set_title("Cotización (rollout)"); ax_cot.set_xlabel("PPO Update")
        ax_cot.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"PPO diagnostics plot saved → {output_path}")
    except Exception as e:
        print(f"Warning: could not generate PPO diagnostics plot: {e}")


def plot_diagnostics(episode_rewards, episode_losses, sim_df,
                     num_nodes, output_path):
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f'DRL Training Diagnostics — {num_nodes} nodes', fontsize=14)

        window = max(1, min(100, len(episode_rewards) // 5))

        ax1 = axes[0, 0]
        ax1.plot(pd.Series(episode_rewards).rolling(window).mean(),
                 linewidth=0.8, color='steelblue')
        ax1.set_title('Training rewards (rolling avg)')
        ax1.set_xlabel('Episode'); ax1.set_ylabel('Reward')
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        ax2.plot(pd.Series(episode_losses).rolling(window).mean(),
                 linewidth=0.8, color='coral')
        ax2.set_title('Training loss (rolling avg)')
        ax2.set_xlabel('Episode'); ax2.set_ylabel('Loss')
        ax2.grid(True, alpha=0.3)

        # Margen medio por nodo de inicio.
        g = sim_df
        x = np.arange(num_nodes); w = 0.35

        def _por_nodo(col, metodo=None):
            d = g if metodo is None else g[g['metodo'] == metodo]
            if metodo is None:
                d = d.drop_duplicates('escenario')
            return d.groupby('nodo_inicio')[col].mean().reindex(range(num_nodes)).fillna(0).to_numpy()

        drl = _por_nodo('margen', 'DRL')
        for ax, (label, vals, color) in zip(
            (axes[1, 0], axes[1, 1]),
            (('UB-IM', _por_nodo('ub_im'), 'forestgreen'), ('B3', _por_nodo('margen', 'B3'), 'steelblue')),
        ):
            ax.bar(x - w/2, vals, w, label=label, color=color, alpha=0.8)
            ax.bar(x + w/2, drl,  w, label='DRL',  color='coral', alpha=0.8)
            ax.set_title(f'DRL vs {label} por nodo de inicio (escenarios simulados)')
            ax.set_xlabel('Start node'); ax.set_ylabel('Margen (USD)')
            ax.set_xticks(x); ax.legend(); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"Diagnostics plot saved → {output_path}")
    except Exception as e:
        print(f"Warning: could not generate diagnostics plot: {e}")
