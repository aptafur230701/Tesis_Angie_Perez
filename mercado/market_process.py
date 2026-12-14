"""
market_process.py
=================
Generador de realizaciones diarias + índice de mercado
por nodo (nivel lento + rápido AR(1), estimado en fit_market_process.py).

Cuando el agente llega al nodo i el día real `dia`, el proceso sortea para cada lane (i, j) que
sale del nodo:
  1. cuántas cargas hay (Paso 4b-1): NegBin(m_{dia,i,j}, r_h).
     m es la media móvil de los 7 días anteriores ajustada por día de semana (`fit_market_process.estimar_m`);
     r_h es la dispersión del grupo de volumen h de la lane.
  2. los precios del día (Paso 4b-2): q1, q2, q3 y p90 se remuestrean por inversión de los cuantiles
     [min, q1, q2, q3, p90, max] del día real (o del día más cercano con cargas de esa misma lane), en percentiles
     Dirichlet de concentración n* + 1 (`pricing.formas_remuestreo`); mínimo y máximo quedan en los reales. De ellos salen
     los niveles de precio. Con n* = 0 quedan los reales.
  3. el load-to-truck del hub, recalculado con las cargas sorteadas (Paso 4b-3): LTR* = LTR real · n*_hub / cargas reales
     del hub, con las sumas sobre las lanes que salen del hub hacia los 194 destinos (sin la lane a sí mismo). Las de la
     red (N nodos) son las sorteadas una a una; el resto de destinos se sortea como un solo total con la media y la
     varianza de la suma de sus binomiales negativas.

El índice de mercado por nodo (lento/rápido/ρ/f, usado por `routing_env.market_index`) no
se simula con los días reales: el índice de cualquier día es el observado (`tensores()["indice"]`, `indice_historico`).
Con la fuente "generador" viene en el escenario del banco.

El proceso NO depende de las acciones del agente. Modos de uso:

  · Entrenamiento y evaluación (en el dispositivo, la GPU en el servidor): `sortear_escenarios(dia0, D, dia_max,
    generator)` sortea de una vez, para B episodios, las cargas de cada lane y día (Gamma-Poisson = NegBin), sus
    precios y una clave por episodio (`Escenarios`). El uniforme del competidor de cada carga no se guarda: se calcula
    de la clave cuando alguien la cotiza (`Escenarios.uniforme_competidor`, generador por contador Threefry). El
    entorno completa cada tablero con las tablas por día de `tensores()`.
  · Política que ignora el mercado (DP de B3 y B2): `sortear_cargas(nodos, días, rng)` con un día de
    ENTRENAMIENTO al azar del mismo día de la semana (sin anclar al día real del episodio): representa una
    política que conoce la distribución (con su estacionalidad semanal) pero ignora el estado del mercado.

Cotización conjunta: los precios de cada nivel son F⁻¹(u_k) con
los cuantiles del día, a es la ubicación de la aceptación logística en el nodo de origen (LTR* del escenario; a0, b y γ
son atributos del mercado, que el barrido de sensibilidad puede cambiar) y el percentil del mejor competidor de cada
carga es u_comp = σ((logit(U) + a) / b), con U el uniforme de esa carga (`Escenarios.uniforme_competidor`).
Los 6 cuantiles se ordenan al cargar (vienen desordenados en ~0.09 % de las lane-días con carga).

Toda la aleatoriedad sale de generadores propios (torch.Generator del dispositivo, numpy Generator o el generador
por contador de los competidores, que parte de la clave sorteada), nunca del estado global.
"""

import hashlib
import os
from dataclasses import dataclass, replace

import numpy as np
import torch

from config import (
    TRAIN_START, TRAIN_DAYS, U_NIVELES, UBDP_VARIANTES_PRECIO, periodos, validar_aceptacion,
    ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA, ACEPTACION_A_MIN, ACEPTACION_A_MAX,
)
from mercado.fit_market_process import (
    params_path, estimar_m, indice_observado, dia_de_semana as _dia_de_semana_fi,
)
from mercado.fit_market_process import main as _ajustar
from pricing import (
    interp_cuantiles as _interp_cuantiles,      # alias: validate_market_process lo importa con este nombre
    ubicacion_aceptacion, indice_nivel, lane_cost_row, precios_niveles, formas_remuestreo, interp_cuantiles_t, PCT_CUANTILES,
)
from problem_data import cargar_dias_mercado, lane_reward

_CLAVES_AJUSTE = ("f_w", "grupo_lane", "cortes_grupo", "r", "media_lane",
                  "rho", "indice_std", "frac_var_lento", "train_days", "train_start")
LTR_MUESTRAS = 200          # sorteos de LTR* por (día, hub) para los promedios de las políticas (B2, estadísticas del agente)
LTR_SEED = 20261201         # semilla de esos sorteos (junto con el día)


def _ajuste_vigente(z) -> bool:
    """True si el .npz abierto `z` trae todas las claves del ajuste y se ajustó con los días de entrenamiento actuales
    (TRAIN_START … TRAIN_DAYS − 1)."""
    return (all(k in z.files for k in _CLAVES_AJUSTE)
            and int(z["train_days"]) == TRAIN_DAYS and int(z["train_start"]) == TRAIN_START)
_COLS_Q = ("min", "q1", "q2", "q3", "p90", "max")


# ── Oferta de los competidores: generador por contador ─────────────────────────
# Threefry2x32 de 20 rondas (Salmon et al., 2011, Random123; el generador de jax.random). Con enteros de 32 bits en int64
# solo hay sumas, desplazamientos y XOR: nada se desborda y da los mismos bits en CPU, en GPU y dentro de un CUDA graph.
_THREEFRY_RONDAS = 20
_THREEFRY_ROTACIONES = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY_PARIDAD = 0x1BD11BDA
_M32 = 0xFFFFFFFF
FIRMA_COMPETIDOR = "competidor-threefry2x32-20"          # entra a las firmas de caché: otro sorteo, otros resultados


def threefry2x32(c0, c1, k0, k1) -> tuple:
    """(x0, x1): las dos palabras de 32 bits de Threefry2x32 para el contador (c0, c1) y la clave (k0, k1), tensores
    int64 en [0, 2^32) broadcastables entre sí."""
    claves = (k0, k1, k0 ^ k1 ^ _THREEFRY_PARIDAD)
    x0, x1 = (c0 + k0) & _M32, (c1 + k1) & _M32
    for r in range(_THREEFRY_RONDAS):
        giro = _THREEFRY_ROTACIONES[r % 8]
        x0 = (x0 + x1) & _M32
        x1 = (((x1 << giro) | (x1 >> (32 - giro))) & _M32) ^ x0
        if r % 4 == 3:
            s = r // 4 + 1
            x0 = (x0 + claves[s % 3]) & _M32
            x1 = (x1 + claves[(s + 1) % 3] + s) & _M32
    return x0, x1


@dataclass(frozen=True, eq=False)
class EstadisticasLane:
    """Media del generador por día de la semana y lane (entrada de las features de continuación del DRL).

    Todo sale de los días de ENTRENAMIENTO y de las mismas piezas que usa el generador (la media `m` de las
    cargas, la binomial negativa, los cuantiles de la lane y el LTR del hub), así que es lo que el
    agente "sabe" del mercado promedio de cada día de la semana: la misma media que promedia la DP de B3
    (un día de entrenamiento al azar del mismo día de la semana), sin usar el día real ni el índice.

      L  (7, N, N)  cargas publicadas esperadas de la lane j→l (media de m)
      P1 (7, N, N)  P(al menos una carga) con la distribución del generador
      G  (7, N, N)  margen en USD de la lane con una carga al precio mediano: p50 · dist − costo
      A  (7, N)     ubicación de la aceptación a media del hub de origen, sobre los LTR* sorteados (a0 y γ de la creencia)
    """
    L:  np.ndarray
    P1: np.ndarray
    G:  np.ndarray
    A:  np.ndarray

    def a(self, device) -> "EstadisticasLane":
        """Las mismas estadísticas como tensores float32 en `device` (las features se arman en el dispositivo)."""
        return EstadisticasLane(*(torch.as_tensor(getattr(self, c), dtype=torch.float32, device=device)
                                  for c in ("L", "P1", "G", "A")))


@dataclass
class Escenarios:
    """Los escenarios de B episodios, ya sorteados y en el dispositivo.

    El tablero que ve el camión al llegar al nodo i el día absoluto dia0[b] + d (d < D, recortado a dia_max) es la
    fila [b, d, i] de cada tensor. Todo lo que no depende del episodio (precios por nivel, cuantiles, a0, b, γ) lo pone el
    entorno a partir de `MarketProcess.tensores`. Como el escenario está sorteado de antemano, el tablero no depende de
    las decisiones del agente y todos los métodos evaluados sobre el mismo `Escenarios` enfrentan lo mismo.

      loads (B, D, N, N) int32    cargas publicadas de la lane i→j
      clave (B, 2) int64          clave del episodio para los uniformes de los competidores (`uniforme_competidor`)
      dia0  (B,) int64            día absoluto de salida
      dia_max                     último día absoluto con datos: los días de llegada se recortan ahí
      ltr   (B, D, N) f64         LTR* del hub: el real del día escalado por las cargas sorteadas del hub
      cuant (B, D, N, N, 6) f32   cuantiles de precio del escenario, remuestreados según las n* cargas (reales si n* = 0)

    Solo con la fuente "generador" (mercado/fuente_generador.py; con "datos" quedan en None y esas dos cosas se leen de las
    tablas por día de `MarketProcess.tensores`). Entonces el escenario trae el mercado entero de su ventana de D días y
    los días son los de la ventana: dia0 = 0 y dia_max = D − 1.
      indice (B, D, N) f64        índice de mercado de cada nodo en cada día de la ventana
      dow    (B, D) int64         día de la semana (lunes = 0) de cada día de la ventana
    """
    loads: torch.Tensor
    clave: torch.Tensor
    dia0: torch.Tensor
    dia_max: int
    ltr: torch.Tensor
    cuant: torch.Tensor
    indice: torch.Tensor = None
    dow: torch.Tensor = None

    @property
    def B(self) -> int:
        return int(self.loads.shape[0])

    def tomar(self, idx) -> "Escenarios":
        """Subconjunto (o repetición) de episodios: idx es un tensor/array de índices."""
        idx = torch.as_tensor(idx, dtype=torch.long, device=self.loads.device)
        extra = {c: getattr(self, c)[idx] for c in ("indice", "dow") if getattr(self, c) is not None}
        return replace(self, loads=self.loads[idx], clave=self.clave[idx], dia0=self.dia0[idx], ltr=self.ltr[idx],
                       cuant=self.cuant[idx], **extra)

    def uniforme_competidor(self, e, paso, origen, destino, carga) -> torch.Tensor:
        """f64 en [0, 1): el uniforme U del competidor de la carga número `carga` de la lane origen→destino en el paso
        `paso` del escenario `e` (paso: días desde la salida). Tensores int64 broadcastables, con
        paso, origen, destino y carga < 65536.

        No se guarda: es una función de la clave del escenario y de esos índices, así que todos los métodos que corren
        sobre el mismo `Escenarios` enfrentan el mismo competidor, lleguen a esa carga cuando lleguen."""
        k = self.clave[e]
        x0, _ = threefry2x32((paso << 16) | origen, (destino << 16) | carga, k[..., 0], k[..., 1])
        return x0.double() * 2.0 ** -32


class MarketProcess:
    """Generador de realizaciones diarias + índice de mercado por nodo, estimados del histórico.

    Parámetros
    ----------
    num_nodes : se usan los primeros `num_nodes` nodos (igual que load_matrices). Los parámetros se
                estiman con los 194 y se recortan aquí.
    path      : ruta del .npz del ajuste (por defecto datos/market_params.npz).
    """

    def __init__(self, num_nodes: int, path: str = None):
        path = path or params_path()
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} no existe. Corre `python -m mercado.fit_market_process` primero.")
        with np.load(path, allow_pickle=False) as z:
            falta = [k for k in _CLAVES_AJUSTE if k not in z.files]
            if falta:
                raise ValueError(f"{path} es de un ajuste anterior (faltan {falta}). "
                                 "Corre `python -m mercado.fit_market_process`.")
            if not _ajuste_vigente(z):
                raise ValueError(f"{path} se ajustó con los días {int(z['train_start'])}–{int(z['train_days']) - 1} y "
                                 f"el entrenamiento es {TRAIN_START}–{TRAIN_DAYS - 1}. "
                                 "Corre `python -m mercado.fit_market_process`.")
            n_total = z["grupo_lane"].shape[0]
            if num_nodes > n_total:
                raise ValueError(f"num_nodes={num_nodes} excede los {n_total} nodos ajustados")
            n = num_nodes
            self.f_w = z["f_w"].astype(np.float64)
            self.r = z["r"].astype(np.float64)
            grupo_full = z["grupo_lane"].astype(np.int64)                     # (194, 194) — para el total del hub
            grupo_lane = grupo_full[:n, :n]
            media_lane_full = z["media_lane"].astype(np.float64)              # (194, 194) — para el índice
            universo_indice_full = z["universo_indice"].astype(bool)          # (194, 194) — ídem
            self.media_lane = media_lane_full[:n, :n]
            self.universo_indice = universo_indice_full[:n, :n]
            self.rho = float(z["rho"])
            self._indice_std_datos = float(z["indice_std"])
            self.frac_var_lento = float(z["frac_var_lento"])
            self.fecha_inicio = str(z["fecha_inicio"])
            self._params_blob = {k: np.ascontiguousarray(z[k]) for k in _CLAVES_AJUSTE}

        self.num_nodes = n
        self.fuente = None          # None = "datos"; con la fuente "generador", ver mercado/fuente_generador.adjuntar_fuente
        self.fuente_tablas = None   # None = las tablas salen de los días reales; si no, de los días de referencia del generador
        n_grupos = len(self.r)
        self._grupo_lane = grupo_lane                                     # (N, N) int, -1 en la diagonal
        self._r_lane = self.r[np.clip(grupo_lane, 0, n_grupos - 1)]       # (N, N)

        # ── Stacks reales completos (jun-oct 2026), recortados a num_nodes ──
        dias = cargar_dias_mercado()
        self.fechas = dias["fechas"]
        self.num_dias_total = len(self.fechas)
        dow = (self.fechas.astype("datetime64[D]").astype(np.int64) + 3) % 7      # lunes = 0
        count_loads_full = dias["count_loads"]
        self._con_cargas = (count_loads_full[:, :n, :n] > 0)
        self._dia_cercano = dias["dia_con_cargas_cercano"][:, :n, :n]
        # Los 6 cuantiles se ordenan de menor a mayor: en ~0.09 % de las lane-días con carga del CSV vienen
        # desordenados (p. ej. q3 > p90), y sin ordenar un nivel de precio más alto podría salir más barato.
        q_orden = np.sort(np.stack([dias[c][:, :n, :n] for c in _COLS_Q], axis=-1), axis=-1).astype(np.float32)
        self._q = {c: np.ascontiguousarray(q_orden[..., k]) for k, c in enumerate(_COLS_Q)}
        del q_orden

        # LTR por hub de origen y día (la columna es constante en la fila; se toma la diagonal), y LTR_REF:
        # mediana en train sobre los 194 hubs, para que no dependa de num_nodes.
        ltr_full = dias["ltr"][:, np.arange(dias["ltr"].shape[1]), np.arange(dias["ltr"].shape[1])]   # (D, 194)
        ltr_train = ltr_full[TRAIN_START:TRAIN_DAYS]
        self.ltr_ref = float(np.median(ltr_train[ltr_train > 0]))
        # Dos juegos de (a0, b, γ): el MUNDO (lo que sortea ganar, el precio del competidor y el reward) y la CREENCIA (lo que
        # leen las features P_k, las tablas de B2/B3 y la regla miope). Mientras no se fije, creencia = mundo.
        self._mundo = (ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA)       # validate_pricing.py lo cambia (propiedades)
        self._creencia = None
        self.ltr_hub = ltr_full[:, :n].astype(np.float64)                     # (D, N)
        self.mean_rate = dias["mean"][:, :n, :n].astype(np.float64)    # (D, N, N) — tarifa media diaria
        self.count_loads = count_loads_full[:, :n, :n]                 # (D, N, N) — cargas publicadas

        # Media del generador de cada lane-día, calculada dentro de cada período (entrenamiento, validación, prueba):
        # la ventana de los 7 días anteriores no cruza de un período a otro.
        m_full = estimar_m(count_loads_full, dow, self.f_w, por_periodo=True)         # (D, 194, 194)
        self._m_stack = m_full[:, :n, :n].copy()

        # ── LTR*: totales por hub hacia los 194 destinos (sin la lane a sí mismo) ──
        # Cargas reales del hub y, para los destinos fuera de la red, media y dispersión equivalente de la suma de sus
        # binomiales negativas: r_eq = μ² / Σ(m² / r), que conserva la media y la varianza de la suma.
        propia = np.arange(n)
        reales = count_loads_full[:, :n, :].astype(np.float64)
        reales[:, propia, propia] = 0.0
        self._cargas_hub = reales.sum(axis=2)                                          # (D, N)
        r_full = self.r[np.clip(grupo_full[:n], 0, len(self.r) - 1)]                   # (N, 194)
        m_fuera = m_full[:, :n, n:]
        self._mu_fuera = m_fuera.sum(axis=2)                                           # (D, N); 0 con N = 194
        exceso = (m_fuera ** 2 / r_full[None, :, n:]).sum(axis=2)
        self._r_fuera = np.where(exceso > 0, self._mu_fuera ** 2 / np.maximum(exceso, 1e-300), 1.0)
        self._ltr_muestras = {}

        # ── Índice de mercado observado en TODOS los días reales (train y prueba) ──
        # Se calcula a escala completa (194 nodos): el nivel nacional que se resta es el
        # promedio sobre TODOS los nodos, no solo los `num_nodes` de esta corrida — si se calculara
        # ya recortado, el nivel nacional (y por tanto el índice de cada nodo) cambiaría con
        # `num_nodes`. Solo el resultado final se recorta.
        mean_rate_full = dias["mean"].astype(np.float64)                       # (D, 194, 194)
        self._indice_full = indice_observado(
            mean_rate_full, media_lane_full, universo_indice_full,
        )[:, :n]                                                              # (D, N)

        self._cols = np.arange(n)

        # Días de train por día de la semana (el modo sin memoria de la DP y B2).
        dias_train = np.arange(TRAIN_START, min(TRAIN_DAYS, self.num_dias_total))
        dow_train = self.dia_semana(dias_train)
        self._dias_train_por_dow = [dias_train[dow_train == k] for k in range(7)]

    # ── utilidades ───────────────────────────────────────────────────────────

    def periodo(self, nombre: str) -> tuple:
        """(día inicial, día final exclusivo) del período "train", "val" o "test" (config.periodos)."""
        ini, fin = periodos(self.num_dias_total)[nombre]
        if fin <= ini:
            raise ValueError(f"el período {nombre!r} no tiene días en el histórico ({self.num_dias_total} días)")
        return ini, fin

    def dia_semana(self, dias) -> np.ndarray:
        """Día de la semana (lunes = 0) de los índices de día `dias`."""
        return _dia_de_semana_fi(dias, self.fecha_inicio)

    def _huella(self, con_mundo: bool) -> str:
        h = hashlib.sha256()
        for k in _CLAVES_AJUSTE:
            h.update(self._params_blob[k].tobytes())
        h.update(self.count_loads.tobytes())
        h.update(self.mean_rate.tobytes())
        for c in _COLS_Q:
            h.update(self._q[c].tobytes())
        for x in (self.ltr_hub, self._cargas_hub, self._mu_fuera, self._r_fuera):     # LTR real y piezas de LTR*
            h.update(x.tobytes())
        h.update(repr((self.num_nodes, self.num_dias_total, self.fecha_inicio, tuple(U_NIVELES), self.creencia,
                       ACEPTACION_A_MIN, ACEPTACION_A_MAX, self.ltr_ref, "precios-dirichlet")).encode())
        if self.fuente is not None:            # otra fuente de escenarios: otro caché (con "datos" la huella no cambia)
            from mercado.fuente_generador import firma_fuente
            h.update(repr(firma_fuente(self)).encode())
        if self.fuente_tablas is not None:     # otras tablas de lo que se sabe del mercado: otras tablas de B2 y B3
            h.update(repr(self.tablas.firma).encode())
        if con_mundo:
            h.update(repr(self._mundo).encode())
        return h.hexdigest()

    def firma_params(self) -> str:
        """Huella de todo lo que determina el proceso: ajuste, datos reales usados para generar y los DOS juegos de
        aceptación (mundo y creencia). La usa el caché de la evaluación (B1, B2, B3 y UB-IM dependen del mundo)."""
        return self._huella(con_mundo=True)

    def firma_creencia(self) -> str:
        """Lo mismo pero solo con la creencia: lo que determina la tabla V de B3 (que no conoce el mundo). Cambiar el mundo
        con la creencia fija no invalida la tabla."""
        return self._huella(con_mundo=False)

    # ── Aceptación: el MUNDO (a0, b, γ) y la CREENCIA ──
    # El mundo manda en lo que ocurre: el sorteo de ganar, el precio del competidor y el reward (`tab["a0"]`, `"b"`, `"gamma"`). La
    # creencia es lo que sabe quien decide: las features P_k, las tablas de B2/B3 y la regla miope
    # (`tab["a0_creida"]`, `"b_creida"`, `"gamma_creida"`). Mientras no se fije (`fijar_creencia`), creencia = mundo: es el caso del
    # entrenamiento. El barrido de sensibilidad fija la creencia en el caso base y cambia solo el mundo.
    # Al cambiar cualquiera, las tablas que ya existen en un dispositivo se actualizan EN EL SITIO (fill_, copy_): un entorno
    # o un CUDA graph ya creado conserva las direcciones de memoria y ve el valor nuevo, sin quedarse con el viejo.

    @property
    def a0(self) -> float:
        return self._mundo[0]

    @a0.setter
    def a0(self, valor: float) -> None:
        self._mundo = (float(valor),) + self._mundo[1:]
        self._refrescar_aceptacion()

    @property
    def b(self) -> float:
        return self._mundo[1]

    @b.setter
    def b(self, valor: float) -> None:
        validar_aceptacion(float(valor), self._mundo[2], ACEPTACION_A_MIN, ACEPTACION_A_MAX)
        self._mundo = (self._mundo[0], float(valor), self._mundo[2])
        self._refrescar_aceptacion()

    @property
    def gamma(self) -> float:
        return self._mundo[2]

    @gamma.setter
    def gamma(self, valor: float) -> None:
        validar_aceptacion(self._mundo[1], float(valor), ACEPTACION_A_MIN, ACEPTACION_A_MAX)
        self._mundo = (self._mundo[0], self._mundo[1], float(valor))
        self._refrescar_aceptacion()

    @property
    def creencia(self) -> tuple:
        """(a0, b, γ) vigentes de la creencia: los fijados, o los del mundo si no se fijó ninguno."""
        return self._mundo if self._creencia is None else self._creencia

    @property
    def a0_creida(self) -> float:
        return self.creencia[0]

    @property
    def b_creida(self) -> float:
        return self.creencia[1]

    @property
    def gamma_creida(self) -> float:
        return self.creencia[2]

    def fijar_creencia(self, a0: float, b: float, gamma: float) -> None:
        """La creencia deja de seguir al mundo y vale (a0, b, γ)."""
        validar_aceptacion(float(b), float(gamma), ACEPTACION_A_MIN, ACEPTACION_A_MAX)
        self._creencia = (float(a0), float(b), float(gamma))
        self._refrescar_aceptacion()

    def soltar_creencia(self) -> None:
        """La creencia vuelve a ser igual al mundo."""
        self._creencia = None
        self._refrescar_aceptacion()

    def _refrescar_aceptacion(self) -> None:
        tablas = getattr(self, "_tensores", {})
        if not tablas:
            return
        for t in tablas.values():
            for clave, valor in zip(("a0", "b", "gamma"), self._mundo):
                t[clave].fill_(valor)
            for clave, valor in zip(("a0_creida", "b_creida", "gamma_creida"), self.creencia):
                t[clave].fill_(valor)

    def ubicacion(self, ltr) -> np.ndarray:
        """Ubicación a de la CREENCIA para un load-to-truck `ltr` (cualquier forma): la que usan las tablas de B2/B3
        (con la creencia fija, no cambia con el mundo)."""
        return ubicacion_aceptacion(ltr, self.ltr_ref, self.creencia[0], self.creencia[2])

    # ── Tablas del agente y las líneas base: días reales de entrenamiento o días de referencia del generador ──
    # Con `fuente_tablas` (mercado/tablas_generador.py) los "días de entrenamiento" de las funciones de abajo son los días de
    # referencia del banco de entrenamiento del generador: `dias_train_por_dow` devuelve sus índices y `cargas_dias`, `cuantiles_dia`,
    # `ltr_muestras`, `media_cargas`, `sortear_cargas`, `sortear_ltr` y `sortear_cuantiles` los leen de ahí. Sin ellas, nada cambia.

    @property
    def tablas(self):
        """TablasGenerador (se lee el banco de entrenamiento la primera vez), o None con las tablas de los días reales."""
        f = self.fuente_tablas
        if f is None:
            return None
        if f["ref"] is None:
            from mercado.tablas_generador import cargar_tablas
            f["ref"] = cargar_tablas(self.num_nodes, f["carpeta"])
        return f["ref"]

    @property
    def indice_std(self) -> float:
        """Desviación del índice con la que se normaliza su feature: la del histórico real, o la del banco de entrenamiento."""
        return self._indice_std_datos if self.fuente_tablas is None else self.tablas.indice_std

    @property
    def variantes_precio(self) -> int:
        """Juegos de precios que B3 remuestrea por día de entrenamiento (un día de referencia ya es un sorteo: 1)."""
        return UBDP_VARIANTES_PRECIO if self.fuente_tablas is None else 1

    def etiqueta_tablas(self) -> str:
        """Sufijo de los archivos que dependen solo de las tablas (la tabla V de B3): vacío con los días reales."""
        return "" if self.fuente_tablas is None else "_tablas-generador"

    def etiqueta_cache(self) -> str:
        """Sufijo de los archivos que dependen de los escenarios y de las tablas (el caché de la evaluación): vacío con "datos"."""
        return ("" if self.fuente is None else f"_esc-{self.fuente['regimen']}") + self.etiqueta_tablas()

    def tablas_del_agente(self, distance_arr, diesel_arr, avail_expected_arr, reward_global_p95) -> tuple:
        """(disponibilidad esperada (N, N) float32, P95 del reward) que entran al agente: los que se pasan (los de los días reales,
        `problem_data.load_matrices`) o, con las tablas del generador, los de sus días de referencia: la media de las cargas y el
        P95 de los rewards positivos de la lane con una carga al precio mediano de ese día."""
        if self.fuente_tablas is None:
            return avail_expected_arr, reward_global_p95
        t = self.tablas
        dist, diesel = np.asarray(distance_arr, dtype=float), np.asarray(diesel_arr, dtype=float)
        positivos = []
        for a in range(0, t.num_dias, 50):                                     # por bloques: a 194 nodos son GB
            precio = precios_niveles(t.cuant[a:a + 50], np.array([0.5]))[..., 0]
            r = lane_reward(precio, t.loads[a:a + 50], dist[None], diesel[None])
            positivos.append(r[r > 0])
        positivos = np.concatenate(positivos)
        return (t.loads.mean(axis=0).astype(np.float32),
                float(np.percentile(positivos, 95)) if len(positivos) else 1.0)

    # ── LTR* en numpy (políticas que no conocen el escenario) ─────────────────

    def sortear_ltr(self, nodos: np.ndarray, dias: np.ndarray, loads: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(B,) LTR* del hub nodos[b] el día dias[b], dadas sus cargas sorteadas `loads` (B, N) hacia la red
        (`sortear_cargas`): suma las de la red (sin la lane a sí mismo), sortea el total del resto de destinos y escala el
        LTR real por n*_hub / cargas reales del hub (sin cargas reales queda el LTR real).
        Con las tablas del generador, el LTR del día de referencia."""
        nodos, dias = np.asarray(nodos, dtype=np.int64), np.asarray(dias, dtype=np.int64)
        if self.fuente_tablas is not None:
            return self.tablas.ltr[dias, nodos]
        n_hub = loads.sum(axis=1) - loads[np.arange(len(nodos)), nodos]
        mu, r = self._mu_fuera[dias, nodos], self._r_fuera[dias, nodos]
        n_hub = n_hub + rng.negative_binomial(r, r / (r + mu))                    # mu = 0 ⇒ p = 1 ⇒ 0 cargas
        real, tot = self.ltr_hub[dias, nodos], self._cargas_hub[dias, nodos]
        return np.where(tot > 0, real * n_hub / np.maximum(tot, 1.0), real)

    def ltr_muestras(self, dia: int) -> np.ndarray:
        """(LTR_MUESTRAS, N) sorteos de LTR* de cada hub el día `dia`, con semilla fija (se cachean): con ellos promedian
        B2 y las estadísticas del agente."""
        dia = int(dia)
        if self.fuente_tablas is not None:
            return self.tablas.ltr[dia][None, :]                                       # un sorteo del generador
        if dia not in self._ltr_muestras:
            rng = np.random.default_rng((LTR_SEED, dia))
            nodos = np.repeat(np.arange(self.num_nodes), LTR_MUESTRAS)
            dias = np.full(nodos.shape, dia)
            ltr = self.sortear_ltr(nodos, dias, self.sortear_cargas(nodos, dias, rng), rng)
            self._ltr_muestras[dia] = ltr.reshape(self.num_nodes, LTR_MUESTRAS).T
        return self._ltr_muestras[dia]

    def cuantiles_dia(self, dia: int) -> np.ndarray:
        """(N, N, 6) cuantiles de precio de todas las lanes el día real `dia`, con la misma regla que los
        tableros (`_dia_precio`: el propio día si la lane tuvo cargas; si no, el día más cercano con cargas)."""
        if self.fuente_tablas is not None:
            return self.tablas.cuant[int(dia)]
        nodos = np.arange(self.num_nodes)
        dia_p = self._dia_precio(int(dia), nodos)                                     # (N, N)
        return np.stack([self._q[c][dia_p, nodos[:, None], self._cols[None, :]] for c in _COLS_Q], axis=-1)

    def estadisticas_dow(self, distance_arr, diesel_arr) -> EstadisticasLane:
        """Estadísticas por día de la semana y lane de los días de ENTRENAMIENTO (ver `EstadisticasLane`).

        Se calcula una vez por número de nodos. A usa a0 y γ de la CREENCIA: el agente no conoce el mundo de aceptación
        del escenario, así que con la creencia fija la sensibilidad no cambia lo que sabe de antemano.
        """
        N = self.num_nodes
        dist = np.asarray(distance_arr, dtype=np.float64)
        costo = lane_cost_row(dist, np.asarray(diesel_arr, dtype=np.float64))
        u50 = indice_nivel(0.5)
        L, P1, G = (np.zeros((7, N, N)) for _ in range(3))
        A = np.zeros((7, N))
        r = self._r_lane                                                          # (N, N) dispersión de la binomial negativa
        for k in range(7):
            dias = self.dias_train_por_dow(k)
            if self.fuente_tablas is not None:        # días de referencia del generador: cargas ya sorteadas, se promedian
                cargas = self.tablas.loads[dias]
                L[k], P1[k] = cargas.mean(axis=0), (cargas >= 1).mean(axis=0)
            else:
                m = self._m_stack[dias]                                           # (D_k, N, N) media del generador
                L[k] = m.mean(axis=0)
                m_pos = np.maximum(m, 1e-12)
                p0 = np.exp(-r * np.log1p(m_pos / r))                                   # P(0 cargas) de la NegBin
                P1[k] = (1.0 - p0).mean(axis=0)
            q_medio = np.mean([self.cuantiles_dia(int(d)) for d in dias], axis=0)       # (N, N, 6)
            G[k] = precios_niveles(q_medio)[..., u50] * dist - costo
            A[k] = np.mean([self.ubicacion(self.ltr_muestras(d)).mean(axis=0) for d in dias], axis=0)
        return EstadisticasLane(L=L, P1=P1, G=G, A=A)

    # ── En el dispositivo: tablas por día y escenarios sorteados (entorno de entrenamiento y evaluación) ──

    def tensores(self, device) -> dict:
        """Tablas por día absoluto que el entorno lee en cada llegada, en `device` (se calculan una vez por dispositivo;
        cambiar el mundo o la creencia del mercado actualiza a0, b, γ y sus versiones creídas en el sitio, no crea
        tablas nuevas):
          cuant   (D, N, N, 6) f64  cuantiles reales del propio día o del más cercano con cargas (`_dia_precio`); de
                                    ellos se remuestrean los de cada escenario
          a0, b, gamma () f64       aceptación del MUNDO (tensores 0-d del dispositivo; sorteo de ganar)
          a0_creida, b_creida, gamma_creida () f64   lo mismo con la CREENCIA (features, miope, tablas de las políticas)
          ltr_ref  float            LTR del mercado de referencia
          ltr (D, N) f64            LTR real del hub; cargas_hub (D, N) f64 sus cargas reales
          mu_fuera, r_fuera (D, N) f32   media y dispersión de las cargas del hub hacia destinos fuera de la red
          m_carg  (D, N, N) f32     media del generador de cargas; r (N, N) f32 su dispersión
          indice (D, N) f64; dow (D,)
        """
        clave = str(torch.device(device))
        cache = getattr(self, "_tensores", {})
        if clave in cache:
            return cache[clave]
        D, N = self.num_dias_total, self.num_nodes
        dd = np.arange(D)[:, None, None]
        dia_p = np.where(self._con_cargas, dd, np.where(self._dia_cercano >= 0, self._dia_cercano, dd))   # (D, N, N)
        ii, jj = np.arange(N)[None, :, None], np.arange(N)[None, None, :]
        cuant = np.stack([self._q[c][dia_p, ii, jj] for c in _COLS_Q], axis=-1)                         # (D, N, N, 6)
        dev = torch.device(device)
        t = dict(
            cuant=torch.as_tensor(cuant, dtype=torch.float64, device=dev),
            **{clave: torch.tensor(valor, dtype=torch.float64, device=dev) for clave, valor in
               zip(("a0", "b", "gamma", "a0_creida", "b_creida", "gamma_creida"), (*self._mundo, *self.creencia))},
            ltr_ref=self.ltr_ref,
            pct=torch.as_tensor(PCT_CUANTILES, dtype=torch.float64, device=dev),
            cargas_hub=torch.as_tensor(self._cargas_hub, dtype=torch.float64, device=dev),
            mu_fuera=torch.as_tensor(self._mu_fuera, dtype=torch.float32, device=dev),
            r_fuera=torch.as_tensor(self._r_fuera, dtype=torch.float32, device=dev),
            m_carg=torch.as_tensor(self._m_stack, dtype=torch.float32, device=dev),
            r=torch.as_tensor(self._r_lane, dtype=torch.float32, device=dev),
            indice=torch.as_tensor(self._indice_full, dtype=torch.float64, device=dev),
            ltr=torch.as_tensor(self.ltr_hub, dtype=torch.float64, device=dev),
            dow=torch.as_tensor(self.dia_semana(np.arange(D)), dtype=torch.long, device=dev),
        )
        cache[clave] = t
        self._tensores = cache
        return t

    def sortear_escenarios(self, dia0, num_dias: int, dia_max: int, generator: torch.Generator,
                           salida: Escenarios = None) -> Escenarios:
        """B escenarios simulados en el dispositivo de `generator` (Paso 4 de la metodología): para cada día d < num_dias
        y cada lane, cargas ~ NegBin(m, r) (como `sortear_cargas`), sus precios y el LTR* de cada hub con esas cargas;
        y por episodio la clave de sus competidores (`Escenarios.uniforme_competidor`). dia0 (B,) días absolutos de
        salida.

        salida: un Escenarios de las mismas formas cuyos tensores se sobrescriben (y se devuelve él mismo), sin reservar
        otros: el entrenamiento sortea cada update en la misma memoria. El sorteo es el mismo con y sin `salida`."""
        dev = generator.device
        dia0 = torch.as_tensor(np.asarray(dia0), dtype=torch.long, device=dev)
        B, N = len(dia0), self.num_nodes
        t = self.tensores(dev)
        if salida is None:
            loads = torch.empty((B, num_dias, N, N), dtype=torch.int32, device=dev)
            ltr = torch.empty((B, num_dias, N), dtype=torch.float64, device=dev)
            cuant = torch.empty((B, num_dias, N, N, 6), dtype=torch.float32, device=dev)
        else:
            if salida.loads.shape != (B, num_dias, N, N) or salida.dia_max != int(dia_max):
                raise ValueError(f"sortear_escenarios: `salida` es de {tuple(salida.loads.shape)} hasta el día "
                                 f"{salida.dia_max}, no de {(B, num_dias, N, N)} hasta el día {int(dia_max)}")
            loads, ltr, cuant = salida.loads, salida.ltr, salida.cuant
        for d in range(num_dias):
            dia = (dia0 + d).clamp(max=dia_max)
            m = t["m_carg"][dia].clamp_min(1e-12)                                          # (B, N, N)
            r = t["r"].expand(B, N, N).contiguous()
            gamma = torch._standard_gamma(r, generator=generator) * (m / r)               # mezcla Gamma-Poisson = NegBin
            loads[:, d] = torch.poisson(gamma, generator=generator).to(torch.int32)
            # LTR*: cargas del hub = las de la red sin la lane a sí mismo + el total del resto de destinos.
            r_f = t["r_fuera"][dia]                                                        # (B, N)
            fuera = torch._standard_gamma(r_f, generator=generator) * (t["mu_fuera"][dia].clamp_min(1e-12) / r_f)
            n_hub = (loads[:, d].sum(dim=-1) - loads[:, d].diagonal(dim1=-2, dim2=-1)
                     + torch.poisson(fuera, generator=generator))
            real, tot = t["ltr"][dia], t["cargas_hub"][dia]
            ltr[:, d] = torch.where(tot > 0, real * n_hub.double() / tot.clamp_min(1.0), real)
            # Precios: q1, q2, q3 y p90 remuestreados (Dirichlet según las n* cargas); mínimo y máximo, los reales.
            formas = torch.stack(formas_remuestreo(loads[:, d].clamp_min(1).float()), dim=-1)
            g = torch._standard_gamma(formas, generator=generator)                          # (B, N, N, 5)
            u4 = g[..., :4].cumsum(dim=-1) / g.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            reales = t["cuant"][dia]                                                        # (B, N, N, 6)
            medio = interp_cuantiles_t(u4, reales.unsqueeze(-2).expand(B, N, N, 4, 6), t["pct"])
            muestra = torch.cat([reales[..., :1], medio, reales[..., 5:]], dim=-1)
            cuant[:, d] = torch.where((loads[:, d] > 0)[..., None], muestra, reales)
        if salida is None:
            clave = torch.randint(0, 2 ** 32, (B, 2), generator=generator, device=dev, dtype=torch.long)
            return Escenarios(loads=loads, clave=clave, dia0=dia0, dia_max=int(dia_max), ltr=ltr, cuant=cuant)
        torch.randint(0, 2 ** 32, (B, 2), generator=generator, out=salida.clave)
        salida.dia0.copy_(dia0)
        return salida

    def episodios(self, periodo: str, dia0, num_dias: int, dia_max: int, generator: torch.Generator, **kw) -> Escenarios:
        """Los escenarios de B = len(dia0) episodios del `periodo` ("train", "val" o "test"), de la fuente del mercado.

        Con "datos" (sin fuente adjunta) es `sortear_escenarios(dia0, num_dias, dia_max, generator, **kw)`, sin ningún
        cambio. Con "generador" cada episodio toma una ventana de `num_dias` días de un escenario del banco del período
        (`BancoEscenarios.escenarios`): dia0 y dia_max no se usan (el día absoluto deja de existir; lo que cuenta es el
        día dentro del escenario). Entrenamiento: escenario y día de salida al azar (con `generator`); validación y prueba:
        el escenario b para el episodio b y el día de salida que trae el banco. `salida=` se admite en los dos modos."""
        banco = self.banco(periodo)
        if banco is None:
            return self.sortear_escenarios(dia0, num_dias, dia_max, generator, **kw)
        return banco.escenarios(len(dia0), num_dias, generator, salida=kw.get("salida"), orden=periodo != "train")

    def banco(self, periodo: str):
        """BancoEscenarios del período con la fuente "generador" (se lee del disco la primera vez), o None con "datos"."""
        if self.fuente is None:
            return None
        from mercado.fuente_generador import banco_del_periodo
        return banco_del_periodo(self, periodo)

    def media_cargas(self, dia: int) -> np.ndarray:
        """(N, N) media m del generador de cargas el día `dia` (con las tablas del generador, las cargas del día de referencia)."""
        if self.fuente_tablas is not None:
            return self.tablas.loads[int(dia)].astype(np.float64)
        return self._m_stack[dia]

    def sortear_cuantiles(self, dia: int, n: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(V, N, N, 6) V juegos de cuantiles remuestreados el día `dia`, con n (V, N, N) cargas por lane (menos de 1 se
        toma como 1): el mismo remuestreo que `sortear_escenarios`, en numpy (DP de B3). Con las tablas del generador, los
        cuantiles del día de referencia, sin remuestrear (ya son un sorteo del generador)."""
        if self.fuente_tablas is not None:
            return np.broadcast_to(self.tablas.cuant[int(dia)], (*n.shape, 6)).copy()
        formas = np.stack(formas_remuestreo(np.maximum(n, 1).astype(np.float64)), axis=-1)
        g = rng.standard_gamma(formas)
        u4 = np.cumsum(g[..., :4], axis=-1) / np.maximum(g.sum(axis=-1, keepdims=True), 1e-300)
        reales = np.broadcast_to(self.cuantiles_dia(dia), (*n.shape, 6))
        medio = _interp_cuantiles(u4, np.broadcast_to(reales[..., None, :], (*u4.shape, 6)))
        return np.concatenate([reales[..., :1], medio, reales[..., 5:]], axis=-1)

    def dias_train_por_dow(self, dow: int) -> np.ndarray:
        """Días de entrenamiento con ese día de la semana (de entre ellos sortean la DP de B3 y B2): los reales o, con las tablas del
        generador, los índices de sus días de referencia."""
        if self.fuente_tablas is not None:
            return self.tablas.dias_por_dow[int(dow)]
        return self._dias_train_por_dow[int(dow)]

    def cargas_dias(self, dias) -> np.ndarray:
        """(len(dias), N, N) cargas publicadas de esos días de entrenamiento (los de `dias_train_por_dow`)."""
        if self.fuente_tablas is not None:
            return self.tablas.loads[np.asarray(dias)]
        return self.count_loads[np.asarray(dias)]

    # ── Índice de mercado (lookup directo del día real) ───────────────────────

    def indice_historico(self, dia_ini: int = 0, dia_fin: int = None) -> np.ndarray:
        """(D, N) índice observado de los días reales [dia_ini, dia_fin)."""
        return self._indice_full[dia_ini:dia_fin]

    def _dia_precio(self, dia: int, nodos) -> np.ndarray:
        """(len(nodos), N) día del que se toman los cuantiles para cada lane saliente de `nodos` el
        día `dia`: el propio día si tuvo cargas, si no el día más cercano con cargas de esa lane (o
        el propio día si nunca tuvo cargas en toda la ventana)."""
        valido = self._con_cargas[dia, nodos]                   # (B, N)
        cercano = self._dia_cercano[dia, nodos]                  # (B, N)
        return np.where(valido, dia, np.where(cercano >= 0, cercano, dia))

    def sortear_cargas(self, nodos: np.ndarray, dias: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Cargas (B, N) de las lanes que salen de nodos[b] el día dias[b] (binomial negativa).
        Las usa la DP de B3. Con las tablas del generador, las cargas del día de referencia (ya sorteadas: `rng` no se usa)."""
        nodos = np.asarray(nodos, dtype=np.int64)
        dias = np.asarray(dias, dtype=np.int64)
        if self.fuente_tablas is not None:
            return self.tablas.loads[dias, nodos].astype(np.int64)
        m = self._m_stack[dias, nodos]                            # (B, N)
        r = self._r_lane[nodos]                                   # (B, N)
        m_pos = np.maximum(m, 1e-12)
        return rng.negative_binomial(r, r / (r + m_pos)).astype(np.int64)


def asegurar_parametros() -> None:
    """Corre el ajuste (fit_market_process) si datos/market_params.npz no existe o es de un ajuste
    anterior (sin alguno de los parámetros que necesita el generador)."""
    if os.path.exists(params_path()):
        with np.load(params_path()) as z:
            if _ajuste_vigente(z):
                return
        print("market_params.npz no corresponde al ajuste actual (claves o TRAIN_DAYS): reajustando...")
    else:
        print("market_params.npz no existe: corriendo el ajuste del proceso exógeno...")
    _ajustar()
