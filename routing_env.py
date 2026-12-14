"""
routing_env.py
==============
VectorRoutingEnv: entorno del ruteo estocástico con cotización,
B episodios en paralelo. Todo el estado son tensores de torch en el dispositivo del entorno (la GPU en el
servidor): no hay numpy ni loops sobre B en un paso, y nada vuelve a la CPU.

MDP
---
En cada nodo la política elige (j, o): destino j y opción o ∈ {nivel 0 … nivel K−1, VACÍO}, con
VACÍO = OPCION_VACIO = K. step(actions, opciones). El objetivo es el margen total del ciclo: en cada nodo
(casa incluida, antes de salir) hay tres clases de jugada.
  · Cotizar (nivel k, percentiles p10 … p90): válido si j ≠ i, la lane i→j tiene alguna carga que
    no se haya perdido en esta visita y queda tiempo de cotización en ella (MAX_COTIZANDO_NODO_HORAS = 5 h, es decir
    COTIZACIONES_MAX_POR_NODO = 20 rechazos de COTIZACION_HORAS). Se gana si u_k < u_comp
    (pricing.gana); ningún nivel gana con seguridad. Si se gana, el camión viaja a j y cobra:
    reward = round(p_k·d − c).
    Si se pierde: el camión se queda en i, el tiempo avanza COTIZACION_HORAS, reward 0, esa carga
    se pierde (la lane se puede volver a cotizar con OTRA carga, otro competidor independiente, hasta agotar las
    suyas) y el resto del tablero no cambia.
  · VACÍO a j ≠ i (reward round(−c)): reposicionarse a un nodo a ≤ REPOSICION_MAX_MILLAS, o volver a casa
    desde un nodo intermedio a cualquier distancia. Vale aunque la lane tenga carga.
No hay acción de esperar: el camión no se queda en un nodo sin hacer nada. Si agota las horas de cotización de la
visita, solo le queda reposicionarse (VACÍO). El paso al día siguiente es indirecto: las horas perdidas cotizando
adelantan el reloj, y el tablero del próximo nodo es el del día en que llega.
Todo movimiento (y perder una cotización lejos de casa) exige poder volver a casa dentro de max_duration. Si un paso se pasa de
max_duration, termina con TIME_VIOLATION_PENALTY.
`opciones_validas` (B, N, K+1) es la máscara de opciones y la máscara de destinos es su `any(-1)`.

Tableros
--------
Los escenarios vienen sorteados de antemano (`market_process.Escenarios`: cargas y precios por episodio, día, nodo y
lane, y la clave de los competidores; `MarketProcess.sortear_escenarios`). El uniforme del competidor de una carga se
calcula de esa clave solo cuando se cotiza (`Escenarios.uniforme_competidor`). Al llegar a i el día absoluto dia = min(dia0 + ⌊t / 14⌋, dia_max) se lee la fila [b, dia − dia0, i] y se
completa con los precios por nivel de los cuantiles remuestreados del escenario y la ubicación a de la aceptación,
que sale del LTR* sorteado del escenario con a0 y γ del mercado. Como el escenario
(competidores incluidos) no depende de las decisiones, dos políticas sobre el mismo `Escenarios` enfrentan exactamente lo mismo.
El día de la VISITA (el de su tablero) manda durante toda la visita: aunque las cotizaciones perdidas (15 min cada
una) lleven el reloj al día siguiente, el tablero no cambia hasta viajar, y todo lo que describe "hoy"
(`current_day`, `current_dow`, `market_index`, `ltr_actual`, `cargas_hoy`, `margen_hoy`) es de ese mismo día. El
reloj (`time_elapsed`) sí sigue corriendo para el tiempo restante y la factibilidad.
El agente observa los precios por nivel (`precios_row`), las cargas y la aceptación (`ubicacion` a y `pendiente` b), nunca el
competidor (`u_comp_row` existe solo para los tests).
`reward_rows` y `rate_row_obs` son el margen y el precio en la mediana de cada lane: lo observable.

Terminación:
  A) el camión viaja de vuelta al start_node, o el tiempo pasa de max_duration;
  B) no queda ninguna acción factible. Fuera de casa no pasa (volver a casa siempre vale). En casa:
     · si ya en reset() no hay ninguna jugada (sin carga cotizable ni reposicionamiento posible), el camión NO SALE: el ciclo termina con margen 0, no es violación (`sin_salida`) y la fila
       arranca inactiva (`active`). Es exógeno: le pasa igual a todos los métodos.
     · si la política tenía jugadas y se quedó sin ellas (perdió todas las cotizaciones de la visita y no
       hay a dónde reposicionarse), el ciclo FALLA: violación con TIME_VIOLATION_PENALTY, como pasarse del tiempo. El ciclo hay que
       hacerlo; cotizar alto a propósito no sirve para saltarse un ciclo malo.
"""

import numpy as np
import torch

from config import (
    MAX_DURATION,
    REWARD_SCALE_FACTOR,
    RETURN_SUCCESS_BONUS,
    TIME_VIOLATION_PENALTY,
    USE_REWARD_SHAPING,
    COTIZACION_HORAS,
    COTIZACIONES_MAX_POR_NODO,
    HORAS_DIA_MERCADO,
    REPOSICION_MAX_MILLAS,
    CHECK_TENSORS,
)
from pricing import (
    N_NIVELES, U_NIVELES_ARR, PCT_CUANTILES, indice_nivel, interp_cuantiles_t, lane_cost_t, lane_reward_t,
    percentil_competidor_t, ubicacion_aceptacion_t, precios_niveles_t,
)

OPCION_VACIO = N_NIVELES                 # índice de la opción "ir sin cotizar" (tras los K niveles)
_NIVEL_MEDIANA = indice_nivel(0.5)
_CUANTIL_MEDIANA = 2                     # columna q2 en [min, q1, q2, q3, p90, max]


def vacio_permitido(distance_arr, max_millas: float = REPOSICION_MAX_MILLAS) -> np.ndarray:
    """(N, N) bool: lanes i→j (i ≠ j) que se pueden recorrer VACÍAS para reposicionarse (≤ max_millas).
    Volver a casa vacío desde un nodo intermedio vale a cualquier distancia y va aparte."""
    ok = np.asarray(distance_arr, dtype=float) <= max_millas
    np.fill_diagonal(ok, False)
    return ok


def max_pasos(time_matrix, max_duration: float = MAX_DURATION) -> int:
    """Cota del número de arcos de un episodio.

    Sin self-loop, cada arco consume al menos el menor tiempo de viaje fuera de la diagonal;
    el arco que excede `max_duration` termina el episodio, así que como mucho caben
    floor(max_duration / T_min) arcos más ese último.
    """
    T = np.asarray(time_matrix, dtype=float)
    t_min = T[~np.eye(T.shape[0], dtype=bool)].min()
    return int(max_duration // t_min) + 1


def max_pasos_cotizacion(time_matrix, max_duration: float = MAX_DURATION) -> int:
    """Cota de pasos con cotización: en cada visita (una llegada), hasta COTIZACIONES_MAX_POR_NODO rechazos más el
    paso que viaja."""
    return max_pasos(time_matrix, max_duration) * (COTIZACIONES_MAX_POR_NODO + 1)


class VectorRoutingEnv:
    """
    B episodios en paralelo; el estado son tensores (B, ...) en `device`. Interfaz propia (no Gymnasium).

    Parámetros
    ----------
    time_matrix    : (N, N) horas de viaje.
    distance_arr, diesel_arr : (N, N) para el reward y el costo de cada lane.
    market         : MarketProcess (tablas por día: precios por nivel, cuantiles, a, b, índice, LTR).
    device         : dispositivo del estado (por defecto config.DEVICE).
    """

    def __init__(self, time_matrix, distance_arr, diesel_arr, market, device=None, max_duration: float = MAX_DURATION):
        from config import DEVICE
        self.device = torch.device(device) if device is not None else DEVICE
        dev = self.device
        T = (time_matrix.to_numpy(dtype=float) if hasattr(time_matrix, "to_numpy")
             else np.asarray(time_matrix, dtype=float))
        self.num_nodes = N = T.shape[0]
        self.max_duration = float(max_duration)
        self._market = market
        self._max_steps = max_pasos_cotizacion(T, max_duration)
        self.T = torch.as_tensor(T, dtype=torch.float64, device=dev)              # (N, N) horas
        self.T32 = self.T.float()
        # Se conservan los dtypes de los datos (el diésel viene en float32): así el costo y su redondeo salen
        # idénticos a los de los baselines, UB-IM y la DP, que usan las mismas matrices en numpy.
        self.dist = torch.as_tensor(np.asarray(distance_arr), device=dev)
        self.diesel = torch.as_tensor(np.asarray(diesel_arr), device=dev)
        self.costo = lane_cost_t(self.dist, self.diesel)                            # (N, N) USD
        self._reposicion = torch.as_tensor(vacio_permitido(distance_arr), device=dev)   # (N, N) vacío permitido
        self._jj = torch.arange(N, device=dev)
        self._u_niveles = torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64, device=dev)
        # Constantes ya en el dispositivo: los pasos no copian nada desde la CPU (necesario para grabar el paso en CUDA
        # graphs, rollout_grafo, y una copia sincrónica menos por paso).
        self._pct_cuantiles = torch.as_tensor(PCT_CUANTILES, dtype=torch.float64, device=dev)
        self._indice_std = float(market.indice_std)

    # ─────────────────────────────────────────────────────────────────────────
    # Ciclo de vida
    # ─────────────────────────────────────────────────────────────────────────

    def reset(self, escenarios, start_nodes, copias: int = 1) -> torch.Tensor:
        """Empieza B = escenarios.B · copias episodios: escenarios (market_process.Escenarios) y start_nodes (B,). La
        fila r usa el escenario r mod escenarios.B: con copias = 2 (rollout muestreado + greedy del self-critical) las
        dos mitades comparten los tensores del sorteo sin duplicarlos. Devuelve la máscara de destinos (B, N) bool."""
        dev = self.device
        self._tab = self._market.tensores(dev)                       # tablas por día (a y b se actualizan en el sitio)
        self._escenarios = escenarios
        B, N, K = escenarios.B * int(copias), self.num_nodes, N_NIVELES
        self._B = B
        self._filas = torch.arange(B, device=dev)
        self._esc = self._filas % escenarios.B                                    # fila → escenario
        self._dia0 = escenarios.dia0.to(device=dev, dtype=torch.long)[self._esc]  # día absoluto de salida de cada fila
        self._start_node = torch.as_tensor(np.asarray(start_nodes) if not isinstance(start_nodes, torch.Tensor)
                                           else start_nodes, dtype=torch.long, device=dev)
        self._current_node = self._start_node.clone()
        self._time_elapsed = torch.zeros(B, dtype=torch.float32, device=dev)
        self._step_count = torch.zeros(B, dtype=torch.long, device=dev)
        self._active = torch.ones(B, dtype=torch.bool, device=dev)
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, dtype=dtype, device=dev)
        self._last_time_violation = z(B, dtype=torch.bool)
        self._last_raw_reward = z(B)
        self._reward_row = z(B, N)
        self._current_loads_row = z(B, N, dtype=torch.int32)
        self._current_rate_row = z(B, N)
        self._precios = z(B, N, K, dtype=torch.float64)
        self._cuant = z(B, N, 6, dtype=torch.float64)                      # cuantiles de las lanes del tablero
        self._ltr = torch.zeros(B, dtype=torch.float64, device=dev)        # LTR* del hub actual el día de la visita
        self._a = torch.zeros(B, dtype=torch.float64, device=dev)          # ubicación de la CREENCIA en el nodo actual
        self._a_real = torch.zeros(B, dtype=torch.float64, device=dev)     # ubicación del MUNDO (solo logs y tests)
        self._avance_visita = z(B, dtype=torch.long)     # días desde la salida al revelar el tablero de la visita
        self._dia_visita = self._dia0.clone()            # su día absoluto (recortado)
        self._perdidas = z(B, N, dtype=torch.long)
        self._n_rechazos = z(B, dtype=torch.long)
        self._last_cotizo = z(B, dtype=torch.bool)
        self._last_gano = z(B, dtype=torch.bool)
        nan = torch.full((B,), float("nan"), dtype=torch.float64, device=dev)
        self._last_precio, self._last_precio_comp = nan, nan.clone()
        self._revelar_tablero(torch.ones(B, dtype=torch.bool, device=dev))
        masks = self._compute_masks()
        self._sin_salida = ~masks.any(dim=1)                            # no hay ninguna jugada desde casa: no sale
        self._active &= ~self._sin_salida
        masks[:, 0] |= self._sin_salida                                 # filas inactivas: una opción ficticia válida
        self._opciones[:, 0, OPCION_VACIO] |= self._sin_salida
        return masks

    def step(self, actions: torch.Tensor, opciones: torch.Tensor) -> tuple:
        """Un paso de los B episodios: actions (B,) destino, opciones (B,) nivel 0 … K−1 o VACÍO = K.

        Solo se procesan las filas activas; las inactivas reciben reward 0 y terminated False.
        Devuelve (rewards (B,) f32, terminated (B,) bool, next_masks (B, N) bool), con terminated True solo en las
        filas que terminan en ESTE paso.
        """
        dev, B, K = self.device, self._B, N_NIVELES
        actions = actions.to(device=dev, dtype=torch.long)
        opciones = opciones.to(device=dev, dtype=torch.long)
        filas, act = self._filas, self._active
        if CHECK_TENSORS:
            malas = act & ~self._opciones[filas, actions, opciones]
            if malas.any():
                raise ValueError(f"(destino, opción) fuera de la máscara en las filas {malas.nonzero().flatten().tolist()}")

        cotiza = act & (opciones < K)
        nivel = opciones.clamp(max=K - 1)
        intento = self._perdidas[filas, actions].clamp(max=COTIZACIONES_MAX_POR_NODO - 1)     # la carga que se cotiza
        u_comp = percentil_competidor_t(self._uniforme_competidor(self._esc, self._current_node, actions, intento),
                                        self._a_real, self._tab["b"])
        gano = cotiza & (self._u_niveles[nivel] < u_comp)                                      # pricing.gana
        pierde = cotiza & ~gano
        viaja = act & ~pierde                                    # ganó, o VACÍO a otro nodo

        # ── Tiempo ────────────────────────────────────────────────────────────
        t = self._time_elapsed
        t_viaje = self.T32[self._current_node, actions]
        next_time = torch.where(viaja, t + t_viaje, t + COTIZACION_HORAS).float()

        # ── Reward de la lane (unidades originales) ───────────────────────────
        nodos = self._current_node
        precio = torch.where(gano, self._precios[filas, actions, nivel], torch.zeros_like(u_comp))
        raw = lane_reward_t(precio, gano.long(), self.dist[nodos, actions], self.diesel[nodos, actions]).float()
        raw = torch.where(viaja, raw, torch.zeros_like(raw))
        self._last_raw_reward = raw
        self._last_cotizo, self._last_gano = cotiza, gano
        nan = torch.full_like(precio, float("nan"))
        self._last_precio = torch.where(gano, precio, nan)
        precio_comp = interp_cuantiles_t(u_comp, self._cuant[filas, actions], self._pct_cuantiles)
        self._last_precio_comp = torch.where(cotiza, precio_comp, nan)

        # ── Terminación (condición A) ─────────────────────────────────────────
        vuelve = viaja & (actions == self._start_node)
        excede = act & (next_time > self.max_duration)
        cond_a = vuelve | excede
        success = vuelve & (next_time <= self.max_duration)
        time_fail = act & cond_a & ~success
        self._last_time_violation = time_fail

        terminal = torch.zeros(B, dtype=torch.float32, device=dev)
        if USE_REWARD_SHAPING:
            denom = max(self.num_nodes - 1, 1)
            bono = (RETURN_SUCCESS_BONUS + (RETURN_SUCCESS_BONUS * 0.5) * (self._step_count.float() / denom)
                    + (RETURN_SUCCESS_BONUS * 0.3) * (next_time / self.max_duration))
            terminal = torch.where(success, bono, terminal)
        terminal = torch.where(time_fail, torch.full_like(terminal, TIME_VIOLATION_PENALTY), terminal)
        rewards = torch.where(act, raw / REWARD_SCALE_FACTOR + terminal, torch.zeros_like(raw))

        # ── Estado ────────────────────────────────────────────────────────────
        self._current_node = torch.where(viaja, actions, self._current_node)
        self._time_elapsed = torch.where(act, next_time, self._time_elapsed)
        self._step_count = self._step_count + viaja.long()                       # arcos recorridos
        self._perdidas[filas, actions] += pierde.long()
        self._n_rechazos = self._n_rechazos + pierde.long()

        # ── Tablero del nodo de llegada (nueva visita) ──
        llega = viaja & ~cond_a
        self._perdidas = torch.where(llega[:, None], torch.zeros_like(self._perdidas), self._perdidas)
        self._n_rechazos = torch.where(llega, torch.zeros_like(self._n_rechazos), self._n_rechazos)
        self._revelar_tablero(llega)

        self._active = act & ~cond_a
        next_masks = self._compute_masks()
        cond_b = ~next_masks.any(dim=1) & self._active          # se quedó sin jugadas en casa: el ciclo falla
        rewards = torch.where(cond_b, rewards + TIME_VIOLATION_PENALTY, rewards)
        self._last_time_violation = self._last_time_violation | cond_b
        self._active = self._active & ~cond_b
        terminated = (act & cond_a) | cond_b

        vacias = ~next_masks.any(dim=1)                          # filas inactivas: una opción ficticia válida
        next_masks[:, 0] |= vacias
        self._opciones[:, 0, OPCION_VACIO] |= vacias
        return rewards, terminated, next_masks

    # ─────────────────────────────────────────────────────────────────────────
    # Internos
    # ─────────────────────────────────────────────────────────────────────────

    def _dia(self) -> torch.Tensor:
        """(B,) día absoluto de la visita actual (el de su tablero), recortado al último día con datos del escenario."""
        return self._dia_visita

    def _revelar_tablero(self, filas: torch.Tensor) -> None:
        """Tablero del nodo actual en las filas `filas` (B,) bool: la fila del escenario del día del reloj y ese nodo. Ese
        día queda como el de la visita (`_dia_visita`) hasta el próximo tablero."""
        tab, mun, b, i = self._tab, self._escenarios, self._filas, self._current_node
        avance = torch.div(self._time_elapsed, HORAS_DIA_MERCADO, rounding_mode="floor").long()
        self._avance_visita = torch.where(filas, avance, self._avance_visita)
        self._dia_visita = torch.where(filas, (self._dia0 + avance).clamp(max=mun.dia_max), self._dia_visita)
        loads, cuant, ltr = self._leer_tablero()
        precios = precios_niveles_t(cuant, self._u_niveles, self._pct_cuantiles)  # (B, N, K)
        a_real = ubicacion_aceptacion_t(ltr, tab["ltr_ref"], tab["a0"], tab["gamma"])              # el mundo: manda en ganar
        a = ubicacion_aceptacion_t(ltr, tab["ltr_ref"], tab["a0_creida"], tab["gamma_creida"])     # la creencia: lo observado
        mediana = precios[..., _NIVEL_MEDIANA]
        reward = lane_reward_t(mediana, loads, self.dist[i], self.diesel[i]).float()
        reward[b, i] = reward.new_zeros(())     # self-loop: no es una jugada, margen 0 (tensor del dispositivo: CUDA graphs)
        f1, f2, f3 = filas[:, None], filas[:, None, None], filas
        self._current_loads_row = torch.where(f1, loads, self._current_loads_row)
        self._precios = torch.where(f2, precios, self._precios)
        self._cuant = torch.where(f2, cuant, self._cuant)
        self._ltr = torch.where(f3, ltr, self._ltr)
        self._a = torch.where(f3, a, self._a)
        self._a_real = torch.where(f3, a_real, self._a_real)
        self._current_rate_row = torch.where(f1, mediana.float(), self._current_rate_row)
        self._reward_row = torch.where(f1, reward, self._reward_row)

    def _leer_tablero(self) -> tuple:
        """Tablero crudo del nodo actual de cada fila, del día de la visita: (loads (B, N), cuant (B, N, 6) f64 cuantiles
        del escenario, ltr (B,) LTR* del escenario)."""
        mun, e, i = self._escenarios, self._esc, self._current_node
        slot = self._paso_competidor()
        return mun.loads[e, slot, i], mun.cuant[e, slot, i].double(), mun.ltr[e, slot, i]

    def _paso_competidor(self) -> torch.Tensor:
        """(B,) el `paso` del tablero de la visita actual: los días entre la salida y ese tablero. Los competidores de
        una carga dependen de él (volver a un nodo el mismo día los encuentra iguales)."""
        return self._dia_visita - self._dia0

    def _uniforme_competidor(self, e, origen, destino, carga) -> torch.Tensor:
        """`Escenarios.uniforme_competidor` en el paso de la visita actual; origen, destino y carga broadcastables a
        e (que da la forma de la fila)."""
        paso = self._paso_competidor().reshape(e.shape)
        return self._escenarios.uniforme_competidor(e, paso, origen, destino, carga)

    def _compute_masks(self) -> torch.Tensor:
        """Máscara de destinos (B, N) bool; deja en self._opciones (B, N, K+1) las opciones válidas.

        Por destino j desde el nodo actual i (ver el docstring del módulo):
          · niveles: j ≠ i y a la lane le queda alguna carga cotizable (`intentos` > 0);
          · VACÍO a j ≠ i: reposicionamiento (≤ REPOSICION_MAX_MILLAS) o, desde un intermedio, volver a casa;
          · j = i no es ninguna jugada (no se puede esperar).
        Factibilidad de tiempo: después del movimiento hay que poder volver a casa dentro de max_duration.
        """
        K = N_NIVELES
        i, h, t = self._current_node, self._start_node, self._time_elapsed.double()
        jj = self._jj[None, :]
        es_i, es_h = jj == i[:, None], jj == h[:, None]
        en_casa = i == h                                                           # (B,) aún no sale
        T = self.T
        MAX = self.max_duration

        # Tiempo: llegar a j y volver a casa (casa misma: solo llegar).
        t_vuelta = torch.where(es_h, torch.zeros_like(T[0]), T[:, h].T)            # (B, N) T[j, h]
        # Volver a casa desde un intermedio vale siempre: si ya no alcanza, el paso termina con la penalización.
        a_tiempo = ((t[:, None] + T[i, :] + t_vuelta) <= MAX) | (es_h & ~en_casa[:, None])

        # Lejos de casa, cotizar exige que, si se pierde (COTIZACION_HORAS), todavía se pueda volver a casa.
        pierde_ok = en_casa | (t + COTIZACION_HORAS + T[i, h] <= MAX)
        cotizable = (self.intentos > 0) & ~es_i & a_tiempo & pierde_ok[:, None]
        vacio = (self._reposicion[i] | (es_h & ~en_casa[:, None])) & a_tiempo & ~es_i

        op = torch.cat([cotizable[:, :, None].expand(-1, -1, K), vacio[:, :, None]], dim=-1)
        op = op & self._active[:, None, None]
        self._opciones = op
        return op.any(dim=-1)

    # ─────────────────────────────────────────────────────────────────────────
    # Propiedades de solo lectura (tensores en el dispositivo)
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def u_niveles(self) -> torch.Tensor:
        """(K,) f64 percentiles de los niveles de precio (U_NIVELES_ARR), en el dispositivo."""
        return self._u_niveles

    @property
    def B(self) -> int:
        return self._B

    @property
    def start_node(self) -> torch.Tensor:
        return self._start_node

    @property
    def current_node(self) -> torch.Tensor:
        return self._current_node

    @property
    def time_elapsed(self) -> torch.Tensor:
        return self._time_elapsed

    @property
    def step_count(self) -> torch.Tensor:
        """(B,) arcos recorridos (un rechazo no cuenta)."""
        return self._step_count

    @property
    def max_steps(self) -> int:
        """Cota del número de pasos de un episodio, rechazos incluidos (max_pasos_cotizacion)."""
        return self._max_steps

    @property
    def current_day(self) -> torch.Tensor:
        """(B,) día absoluto de la visita actual (el de su tablero; recortado al último día con datos del escenario)."""
        return self._dia()

    @property
    def dias_desde_salida(self) -> torch.Tensor:
        """(B,) días de mercado entre la salida y la visita actual (sin recortar)."""
        return self._avance_visita

    @property
    def current_dow(self) -> torch.Tensor:
        """(B,) día de la semana (lunes = 0) de la visita actual, sin recortar."""
        return (self.start_dow + self._avance_visita) % 7

    @property
    def start_dow(self) -> torch.Tensor:
        """(B,) día de la semana (lunes = 0) del día de salida de cada episodio. Con la fuente "generador" es el del
        escenario (su primer día es el de salida); con "datos", el del día real de salida."""
        mun = self._escenarios
        if mun.dow is not None:
            return mun.dow[self._esc, 0]
        return self._tab["dow"][self._dia0]

    @property
    def reward_rows(self) -> torch.Tensor:
        """(B, N) float32 — margen de las lanes salientes si se cobrara la mediana del mercado
        (f0 de las features del agente; el ingreso real depende de la cotización)."""
        return self._reward_row

    @property
    def escenarios(self):
        return self._escenarios

    @property
    def cargas_hoy(self) -> torch.Tensor:
        """(B, N, N) cargas publicadas HOY (el día de la visita actual) en todas las lanes de la red: el load
        board público. La fila del nodo actual es su tablero; al llegar a j el mismo día, el de j es su fila."""
        return self._escenarios.loads[self._esc, self._dia() - self._dia0]

    @property
    def margen_hoy(self) -> torch.Tensor:
        """(B, N, N) USD: margen de cada lane de la red si se cobrara la mediana de HOY (p50 · dist − costo)."""
        slot = self._dia() - self._dia0
        mediana = self._escenarios.cuant[self._esc, slot, :, :, _CUANTIL_MEDIANA].double()
        return mediana * self.dist[None] - self.costo[None]

    @property
    def current_loads_row(self) -> torch.Tensor:
        """(B, N) cargas del tablero del nodo actual."""
        return self._current_loads_row

    @property
    def rate_row_obs(self) -> torch.Tensor:
        """(B, N) precio en la mediana del mercado de cada lane saliente (USD/milla)."""
        return self._current_rate_row

    @property
    def index_std(self) -> float:
        """Desviación del índice histórico (normaliza la feature de índice del agente)."""
        return self._indice_std

    @property
    def market_index(self) -> torch.Tensor:
        """(B, N) índice de mercado de todos los nodos el día de la visita actual: el observado ese día real con "datos"; con
        "generador", el del escenario en ese día de su ventana."""
        mun = self._escenarios
        if mun.indice is not None:
            return mun.indice[self._esc, self._dia() - self._dia0]
        return self._tab["indice"][self._dia()]

    @property
    def ltr_actual(self) -> torch.Tensor:
        """(B,) load-to-truck del hub actual el día de la visita, recalculado con las cargas del escenario (LTR*)."""
        return self._ltr.float()

    @property
    def last_raw_reward(self) -> torch.Tensor:
        """(B,) float32 — reward de la lane del último step() en USD, sin REWARD_SCALE_FACTOR ni bonos ni
        penalizaciones (0 en un rechazo y en filas inactivas). Es la unidad en que se reporta el margen."""
        return self._last_raw_reward

    @property
    def last_time_violation(self) -> torch.Tensor:
        """(B,) bool — el step() actual terminó por pasarse de max_duration o por quedarse sin jugadas."""
        return self._last_time_violation

    @property
    def opciones_validas(self) -> torch.Tensor:
        """(B, N, K+1) bool — opciones válidas por destino: niveles 0 … K−1 y VACÍO (índice OPCION_VACIO)."""
        return self._opciones

    @property
    def precios_row(self) -> torch.Tensor:
        """(B, N, K) USD/milla de cada nivel en las lanes salientes del nodo actual."""
        return self._precios

    @property
    def dist_rows(self) -> torch.Tensor:
        """(B, N) distancia de las lanes salientes del nodo actual."""
        return self.dist[self._current_node]

    @property
    def cost_rows(self) -> torch.Tensor:
        """(B, N) costo USD de las lanes salientes del nodo actual (misma fórmula que lane_reward)."""
        return self.costo[self._current_node]

    @property
    def ubicacion(self) -> torch.Tensor:
        """(B,) ubicación a de la CREENCIA sobre la aceptación en el nodo actual (LTR* del día de llegada): lo que leen las
        features del agente y las políticas. Es la de la creencia de la corrida (config.CREENCIA), no la verdadera: esa es `ubicacion_real`."""
        return self._a

    @property
    def pendiente(self) -> torch.Tensor:
        """() pendiente b de la CREENCIA: el tensor 0-d del dispositivo que guarda el mercado (se actualiza en el sitio)."""
        return self._tab["b_creida"]

    @property
    def ubicacion_real(self) -> torch.Tensor:
        """(B,) ubicación a del MUNDO en el nodo actual (la que sortea ganar). Solo para logs y tests: ninguna política
        la puede leer."""
        return self._a_real

    @property
    def pendiente_real(self) -> torch.Tensor:
        """() pendiente b del MUNDO (idem: solo logs y tests)."""
        return self._tab["b"]

    @property
    def perdidas(self) -> torch.Tensor:
        """(B, N) cargas perdidas por lane en la visita actual al nodo."""
        return self._perdidas

    @property
    def intentos(self) -> torch.Tensor:
        """(B, N) cuántas cargas de cada lane se pueden cotizar todavía en esta visita:
        min(cargas − perdidas, COTIZACIONES_MAX_POR_NODO − rechazos) (las horas de cotización de la visita)."""
        return torch.minimum(self._current_loads_row.long() - self._perdidas,
                             (COTIZACIONES_MAX_POR_NODO - self._n_rechazos)[:, None])

    @property
    def n_rechazos(self) -> torch.Tensor:
        """(B,) rechazos en la visita actual al nodo."""
        return self._n_rechazos

    @property
    def u_comp_row(self) -> torch.Tensor:
        """(B, N) percentil del competidor de la carga que se cotizaría ahora en cada lane. Se calcula al pedirlo; solo
        para los tests: ninguna política lo puede leer."""
        c = self._perdidas.clamp(max=COTIZACIONES_MAX_POR_NODO - 1)
        return torch.gather(self.u_comp_cargas, -1, c[..., None])[..., 0]

    @property
    def u_comp_cargas(self) -> torch.Tensor:
        """(B, N, C) percentil del competidor de cada carga del tablero actual (idem: solo tests)."""
        u1 = lambda x: x[:, None, None]
        cargas = torch.arange(COTIZACIONES_MAX_POR_NODO, device=self.device)[None, None, :]
        u = self._uniforme_competidor(u1(self._esc), u1(self._current_node), self._jj[None, :, None], cargas)
        return percentil_competidor_t(u, u1(self._a_real), self._tab["b"])

    @property
    def active(self) -> torch.Tensor:
        """(B,) bool — episodios aún en curso (tras reset(), False en las filas que no tienen ninguna jugada)."""
        return self._active

    @property
    def sin_salida(self) -> torch.Tensor:
        """(B,) bool — el ciclo terminó en casa sin salir (ninguna jugada posible): margen 0, no es violación."""
        return self._sin_salida

    @property
    def last_cotizo(self) -> torch.Tensor:
        """(B,) bool — el último step() fue una cotización (nivel, no VACÍO)."""
        return self._last_cotizo

    @property
    def last_gano(self) -> torch.Tensor:
        """(B,) bool — el último step() cotizó y ganó la carga."""
        return self._last_gano

    @property
    def last_precio(self) -> torch.Tensor:
        """(B,) USD/milla cobrado en el último step() (NaN si no se ganó una carga)."""
        return self._last_precio

    @property
    def last_precio_competidor(self) -> torch.Tensor:
        """(B,) USD/milla del mejor competidor en la lane cotizada en el último step() (NaN si no cotizó)."""
        return self._last_precio_comp
