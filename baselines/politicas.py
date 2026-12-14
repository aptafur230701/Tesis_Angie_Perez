"""
baselines/politicas.py
========================
Políticas baseline no anticipativas: B1, B2 y B3
(política de un paso sobre la tabla V de la DP, baselines/dp_relajada.py), en tensores de torch.

Todas deciden para un LOTE de episodios a la vez en el dispositivo del entorno (la GPU en el servidor): en cada
paso reciben una `ObsLote` (máscara, tablero observado: cargas, precios por nivel y aceptación (a, b), nodo actual y hora
de cada fila) y `decidir` devuelve el DESTINO y la OPCIÓN de precio de cada fila. B1 y B2 cotizan
con una regla fija (`cotizar_regla`, por defecto REGLA_PRECIO_BASELINES = miope). Si la carga se pierde, la política vuelve a decidir en el mismo nodo con la lane enmascarada. Si no
hay carga que cotizar, la jugada es reposicionarse vacío a un nodo a ≤ REPOSICION_MAX_MILLAS (routing_env.py); no hay
acción de esperar.

Cada lane tiene varias cargas: si se pierde una, se puede cotizar otra (pricing.valor_reintentos). El precio cuenta
lo que cuesta perderlas todas (`cotizar_regla`): en la vuelta a casa es volver vacío (−c), no 0. B3 cotiza con el
óptimo de su propia tabla (decide destino y precio a la vez).

El valor inmediato de un arco es el esperado con la cotización miope, max_k P_k·(p_k·d − c) con
P_k = σ(a − b·logit(u_k)) (`valor_inmediato`); en la vuelta a casa, max_k P_k·p_k·d − c (perder es volver vacío); −c si la
lane solo se puede recorrer VACÍA. Ninguna política recibe el escenario evaluado ni ve el competidor.

B2 resuelve su recursión de una vez como una tabla hacia atrás (no depende del escenario). Los valores son los mismos
que los de la recursión memoizada (y los empates se rompen igual: el destino de índice menor).
"""

from dataclasses import dataclass

import numpy as np
import torch

from config import (
    MAX_DURATION, UBDP_DT_HORAS,
    REGLA_PRECIO_BASELINES, COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO,
)
from pricing import (
    N_NIVELES, U_NIVELES_ARR, indice_nivel, prob_ganar, lane_cost_row, lane_cost_t, lane_reward_t, precios_niveles,
    prob_ganar_t, valor_reintentos, valor_reintentos_t,
)
from baselines.dp_relajada import TablaDP, PENALIZACION_USD
from baselines.estado_mercado import EstadoMercado

_DIA_HORAS = 14.0   # un día de mercado = 14 h (igual que el entorno)
_VACIO = N_NIVELES  # índice de la opción VACÍO (= routing_env.OPCION_VACIO)
_C = COTIZACIONES_MAX_POR_NODO
_INF = float("inf")


# ═════════════════════════════════════════════════════════════════════════════
# Observación del lote y piezas comunes
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class ObsLote:
    """Lo único que una política puede leer, para B filas (tensores en el dispositivo del entorno).

    nodo, casa (B,)      : nodo actual y nodo de inicio (donde se cierra el ciclo).
    tiempo (B,) f64      : horas transcurridas desde la salida.
    mascara (B, N) bool  : destinos válidos del entorno.
    precios (B, N, K) f64: USD/milla de cada nivel de precio.
    a (B,) f64           : ubicación de la aceptación del nodo.
    b () f64             : pendiente de la aceptación, tensor 0-d del dispositivo (la entrega el mercado).
    opciones (B, N, K+1) : opciones válidas por destino (niveles y VACÍO).
    dow0 (B,)            : día de la semana (lunes = 0) del día de salida.
    n_rech (B,)          : cotizaciones ya perdidas en esta visita al nodo.
    intentos (B, N)      : cargas de cada lane que se pueden cotizar todavía en esta visita.
    mercado              : `EstadoMercado` de hoy (cargas, mediana de precio e índice de toda la red) o None; lo piden
                           las políticas con `usa_mercado` (B3 con memoria), las demás no lo necesitan.
    """
    nodo: torch.Tensor
    casa: torch.Tensor
    tiempo: torch.Tensor
    mascara: torch.Tensor
    precios: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    opciones: torch.Tensor
    dow0: torch.Tensor
    n_rech: torch.Tensor
    intentos: torch.Tensor
    mercado: "EstadoMercado | None" = None

    @staticmethod
    def del_entorno(env, masks, con_mercado: bool = False) -> "ObsLote":
        return ObsLote(
            nodo=env.current_node, casa=env.start_node, tiempo=env.time_elapsed.double(),
            mascara=masks.bool(), precios=env.precios_row,
            a=env.ubicacion, b=env.pendiente, opciones=env.opciones_validas, dow0=env.start_dow,
            n_rech=env.n_rechazos, intentos=env.intentos.clamp_min(0),
            mercado=EstadoMercado.del_entorno(env) if con_mercado else None,
        )

    @property
    def B(self) -> int:
        return int(self.nodo.shape[0])

    @property
    def filas(self) -> torch.Tensor:
        return torch.arange(self.B, device=self.nodo.device)


class _Estatico:
    """Matrices fijas en el dispositivo. Dos costos: `costo` (la fila de la matriz,
    con el diésel en su float32: valor inmediato, B3 y el entorno) y `costo64` (el diésel pasado a float64 antes de
    dividir: la regla de precio)."""

    def __init__(self, time_matrix, distance_arr, diesel_arr, device, dt=UBDP_DT_HORAS):
        dev = torch.device(device)
        self.device = dev
        self.T = torch.as_tensor(np.asarray(time_matrix, dtype=float), device=dev)
        self.dist = torch.as_tensor(np.asarray(distance_arr), device=dev)
        self.diesel = torch.as_tensor(np.asarray(diesel_arr), device=dev)
        self.costo = lane_cost_t(self.dist, self.diesel).double()
        self.costo64 = lane_cost_t(self.dist.double(), self.diesel.double())
        self.U = torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64, device=dev)
        self.dt = float(dt)
        self.smax = int(np.floor(MAX_DURATION / self.dt + 1e-9))
        self.por_dia = int(round(_DIA_HORAS / self.dt))                       # franjas de un día de mercado
        f = np.floor(np.asarray(time_matrix, dtype=float) / self.dt + 1e-9).astype(np.int64)
        if f[~np.eye(f.shape[0], dtype=bool)].min() < 1:
            raise ValueError("Hay tiempos de viaje menores a una franja: la recursión no estaría bien "
                             "fundada. Reduce dt.")
        self.f = torch.as_tensor(f, device=dev)                               # franjas de viaje, redondeo hacia abajo
        self.N = f.shape[0]
        self.jj = torch.arange(self.N, device=dev)

    def franja(self, t: torch.Tensor) -> torch.Tensor:
        return torch.floor(t / self.dt + 1e-9).long().clamp(max=self.smax)

    def dia(self, s: int) -> int:
        return int(s * self.dt / _DIA_HORAS + 1e-9)


class _ConEstatico:
    """Mezcla: crea las matrices fijas en el dispositivo de la primera observación."""

    def _est(self, device) -> _Estatico:
        e = getattr(self, "_estatico", None)
        if e is None or e.device != torch.device(device):
            e = _Estatico(self._T_np, self._dist_np, self._diesel_np, device)
            self._estatico = e
        return e


def _P(obs: ObsLote, est: _Estatico) -> torch.Tensor:
    """(B, K) P(ganar) de cada nivel con la a del nodo actual y la b del mercado."""
    return prob_ganar_t(est.U[None, :], obs.a.double()[:, None], obs.b)


def _argmax_primero(score: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
    """(B,) el destino válido de mayor score; empates por el índice menor (como np.argmax sobre los válidos)."""
    s = torch.where(mascara, score, torch.full_like(score, -_INF))
    idx = s.argmax(dim=1)
    sin = torch.isinf(s.amax(dim=1))
    return torch.where(sin, mascara.float().argmax(dim=1), idx)


def valor_inmediato(obs: ObsLote, est: _Estatico, cierre: bool = False) -> torch.Tensor:
    """(B, N) valor esperado de salir por cada lane: max_k P_k·(p_k·d − c) sobre los niveles válidos (con los intentos
    que le quedan a la lane), y −c si la lane se puede recorrer VACÍA; con cierre=True (B2, que suma el valor
    de toda la ruta) la vuelta a casa vale max_k P_k·p_k·d − c: si se pierde la carga, se vuelve vacío. −inf donde no hay ninguna opción válida (la diagonal j = i nunca es válida)."""
    b, i, h = obs.filas, obs.nodo, obs.casa
    d, c = est.dist[i].double().clone(), est.costo[i].clone()
    d[b, i], c[b, i] = 0.0, 0.0
    base = torch.zeros_like(c)
    if cierre:
        base[b, h] = torch.where(i != h, -c[b, h], torch.zeros_like(c[b, h]))
    P = _P(obs, est)[:, None, :]                                                         # (B, 1, K)
    V = valor_reintentos_t(P, obs.precios * d[..., None] - c[..., None], base, _C)     # (C+1, B, N)
    v = torch.gather(V, 0, obs.intentos.long().clamp(max=_C)[None]).squeeze(0)
    v = torch.where(obs.opciones[..., :N_NIVELES].any(dim=-1), v, torch.full_like(v, -_INF))
    return torch.where(obs.opciones[..., _VACIO], torch.maximum(v, -c), v)


def cotizar_regla(obs: ObsLote, j: torch.Tensor, est: _Estatico, regla: str = REGLA_PRECIO_BASELINES) -> torch.Tensor:
    """Opción para el destino j de cada fila: el nivel de la regla fija si la lane se puede cotizar; si no, VACÍO.
    j (B,) o (B, M) (M destinos por fila: reglas_precio.py los pide todos); devuelve la forma de j.

    La regla miope planea los intentos que le quedan en la lane (pricing.valor_reintentos): empieza más arriba si
    después puede cotizar otra carga, y baja a medida que se agotan, con F = lo que vale perderlas todas: la falla
    del ciclo si el camión está en casa y no puede reposicionarse, volver vacío (−c) si j es casa, 0
    en los demás tramos. Cuando F < 0 toda regla fija cotiza así, en vez de volver vacío o fallar el ciclo con su
    nivel de siempre; en los demás tramos la mediana cotiza el p50."""
    una = j.dim() == 1
    j = (j[:, None] if una else j).long()                                                # (B, M)
    b, i, h = obs.filas[:, None], obs.nodo[:, None], obs.casa[:, None]                   # (B, 1)
    niveles_ok = obs.opciones[..., :N_NIVELES].any(dim=-1)                               # (B, N)
    cot_j = niveles_ok.gather(1, j)
    d, c = est.dist[i, j].double(), est.costo64[i, j]                                    # (B, M)
    sin_respaldo = (i == h) & ~obs.opciones[..., _VACIO].any(dim=-1, keepdim=True)
    F = torch.where(sin_respaldo, torch.full_like(c, PENALIZACION_USD),
                    torch.where((j == h) & (i != h), -c, torch.zeros_like(c)))
    hay_otras = niveles_ok.sum(dim=-1, keepdim=True) > cot_j.long()                      # otra lane cotizable además de j
    n_hasta_perder = torch.where((i == h) & hay_otras, (_C - obs.n_rech[:, None]).clamp_min(1),
                                 obs.intentos.long().gather(1, j).clamp_min(1)).clamp(max=_C)
    P = _P(obs, est)[:, None, :]                                                         # (B, 1, K)
    precios = obs.precios[b, j]                                                          # (B, M, K)
    margen = precios * d[..., None] - c[..., None]
    V, ks = F, []
    for _ in range(_C):
        q = P * margen + (1.0 - P) * V[..., None]
        ks.append(q.argmax(dim=-1))
        V = q.amax(dim=-1)
    nivel = torch.stack(ks).gather(0, (n_hasta_perder - 1)[None]).squeeze(0)             # miope con los intentos
    if regla == "mediana":
        nivel = torch.where(F < 0, nivel, torch.full_like(nivel, indice_nivel(0.5)))
    elif regla != "miope":
        raise ValueError(f"regla de precio desconocida: {regla!r}")
    opcion = torch.where(cot_j, nivel, torch.full_like(nivel, _VACIO))
    return opcion[:, 0] if una else opcion


# ═════════════════════════════════════════════════════════════════════════════
# Valores esperados por lane (tablas de B2, numpy, una vez por nº de nodos)
# ═════════════════════════════════════════════════════════════════════════════

def calcular_ev_esperado(market, distance_arr, diesel_arr, a_casa: bool = False) -> np.ndarray:
    """(7, N, N): valor esperado de un arco futuro por lane y día de la semana, cotizando con la regla miope sobre
    los cuantiles medios. Es el valor que usa B2 para los arcos futuros; se calcula una vez por número de nodos.

    Con los días de ENTRENAMIENTO reales de ese día de la semana:
        f_a[dow, j, l]   = fracción de días en que la lane tuvo a = min(cargas, COTIZACIONES_MAX_POR_NODO) cotizables
        p̄_k[dow, j, l]  = precio del nivel k con los cuantiles medios de la lane (media de los días)
        P̄_k[dow, j]     = media de σ(a_j − b·logit(u_k)) sobre los días y sus sorteos de LTR* (market.ltr_muestras)
        V_a              = valor de la lane con a intentos (pricing.valor_reintentos; perderlos todos vale 0)
        ev               = Σ_{a ≥ 1} f_a · V_a − f_0 · c            (sin carga el arco se recorre vacío)
    a_casa=True: el arco cierra el ciclo, así que perder todas las cargas es volver vacío (base −c).
    """
    N = market.num_nodes
    dist = np.asarray(distance_arr, dtype=float)
    costo = lane_cost_row(dist, np.asarray(diesel_arr, dtype=float))
    ev = np.zeros((7, N, N))
    for k in range(7):
        dias = market.dias_train_por_dow(k)
        n = np.minimum(market.cargas_dias(dias), COTIZACIONES_MAX_POR_NODO)              # (días, N, N)
        q_medio = np.mean([market.cuantiles_dia(int(d)) for d in dias], axis=0)         # (N, N, 6)
        p = precios_niveles(q_medio)                                                     # (N, N, K)
        P = np.mean([prob_ganar(U_NIVELES_ARR[None, None, :], market.ubicacion(market.ltr_muestras(d))[..., None],
                                market.b_creida).mean(axis=0) for d in dias], axis=0)    # (N, K)
        base = -costo if a_casa else np.zeros((N, N))
        V, _ = valor_reintentos(P[:, None, :], p * dist[..., None] - costo[..., None], base, COTIZACIONES_MAX_POR_NODO)
        ev[k] = -(n <= 0).mean(axis=0) * costo
        for a in range(1, COTIZACIONES_MAX_POR_NODO + 1):
            ev[k] += (n == a).mean(axis=0) * V[a]
    return ev


# ═════════════════════════════════════════════════════════════════════════════
# B1
# ═════════════════════════════════════════════════════════════════════════════

class PoliticaB1(_ConEstatico):
    """B1, greedy miope (PFA): jugada válida de mayor valor inmediato esperado (`valor_inmediato`).
    Precio con la regla fija. Empates por el índice menor."""
    nombre = "B1"
    regla = REGLA_PRECIO_BASELINES

    def __init__(self, time_matrix, distance_arr, diesel_arr):
        self._T_np, self._dist_np, self._diesel_np = time_matrix, distance_arr, diesel_arr

    def decidir(self, obs: ObsLote, activo=None) -> tuple:
        est = self._est(obs.nodo.device)
        a = _argmax_primero(valor_inmediato(obs, est), obs.mascara)
        return a, cotizar_regla(obs, a, est, self.regla)


# ═════════════════════════════════════════════════════════════════════════════
# B2
# ═════════════════════════════════════════════════════════════════════════════

class PoliticaB2(_ConEstatico):
    """B2, reoptimización determinista con valores esperados (CFA).

    En cada nodo elige la jugada que maximiza el valor inmediato real de la fila observada más la mejor continuación
    con los valores esperados de los arcos futuros (ev[dow, j, l], `calcular_ev_esperado`; el que cierra el ciclo,
    ev_casa), y ejecuta solo el primer arco. El camión puede volver a pasar por un nodo, así que el futuro es
    V[casa, día de salida, j, franja]: en cada nodo futuro se puede cerrar el ciclo o seguir a otro nodo l con tiempo
    de volver a casa. Las franjas son de UBDP_DT_HORAS y los tiempos de viaje se redondean hacia abajo, como en
    baselines/dp_relajada.py. La profundidad solo la acota MAX_DURATION.

    Como ev no depende del escenario, V se calcula UNA vez, hacia atrás en las franjas, en el dispositivo (para todas las
    casas y días de salida), y cada decisión es una lectura de la tabla.
    """
    nombre = "B2"
    regla = REGLA_PRECIO_BASELINES

    def __init__(self, market, time_matrix, distance_arr, diesel_arr, max_duration=MAX_DURATION, dt=UBDP_DT_HORAS):
        if max_duration != MAX_DURATION or dt != UBDP_DT_HORAS:
            raise ValueError("B2 usa MAX_DURATION y UBDP_DT_HORAS")
        self._T_np, self._dist_np, self._diesel_np = time_matrix, distance_arr, diesel_arr
        self._ev_np = calcular_ev_esperado(market, distance_arr, diesel_arr)                           # (7, N, N)
        self._ev_casa_np = calcular_ev_esperado(market, distance_arr, diesel_arr, a_casa=True)         # arco de cierre
        self._V = None

    # ── Tabla ────────────────────────────────────────────────────────────────

    def preparar(self, device) -> None:
        """Arma la tabla V en `device` ahora (si no, se arma en la primera decisión)."""
        self._tabla(self._est(device))

    def _tabla(self, est: _Estatico) -> torch.Tensor:
        """V (H, 7, N, S+1): V[h, d0, j, s] es el mejor valor de seguir desde j (llegada en la franja s)."""
        if self._V is not None:
            return self._V
        dev, N, smax, F = est.device, est.N, est.smax, est.f
        ev = torch.as_tensor(self._ev_np, device=dev)
        ev_casa = torch.as_tensor(self._ev_casa_np, device=dev)
        # (preparar() la arma antes de la primera decisión, para medir su tiempo aparte)
        V = torch.zeros((N, 7, N, smax + 1), dtype=torch.float64, device=dev)
        jj = est.jj
        # factible[h, j, l]: l ∉ {j, h} y desde l todavía se puede volver (l → h) al llegar en s + f[j, l]
        ida_vuelta = F[None, :, :] + F.T[:, None, :]                            # (H, j, l): f[j, l] + f[l, h]
        distinto = (jj[None, None, :] != jj[None, :, None]) & (jj[None, None, :] != jj[:, None, None])
        for s in range(smax, -1, -1):
            dows = (torch.arange(7, device=dev) + est.dia(s)) % 7
            mejor = ev_casa[dows].permute(2, 0, 1).clone()                      # (H, d0, j): cerrar el ciclo desde j
            s_n = (s + F).clamp(max=smax)                                       # (j, l)
            cont = V[:, :, jj[None, :].expand(N, N), s_n]                       # (H, d0, j, l) = V[h, d0, l, s + f_jl]
            cand = ev[dows][None] + cont                                        # ev[dow, j, l] + V(l)
            fact = distinto & (s + ida_vuelta <= smax)                          # (H, j, l)
            cand = torch.where(fact[:, None], cand, torch.full_like(cand, -_INF))
            V[:, :, :, s] = torch.maximum(mejor, cand.amax(dim=-1))
        self._V = V
        return V

    # ── Decisión ─────────────────────────────────────────────────────────────

    def decidir(self, obs: ObsLote, activo=None) -> tuple:
        est = self._est(obs.nodo.device)
        b, i, h, d0, t = obs.filas, obs.nodo, obs.casa, obs.dow0, obs.tiempo
        r = valor_inmediato(obs, est, cierre=True)                              # (B, N)
        # Ir a j ∉ {i, h}: r_j + V(j, franja de llegada). Cerrar en casa: r_h.
        s_a = torch.floor((t[:, None] + est.T[i]) / est.dt + 1e-9).long().clamp(max=est.smax)   # (B, N)
        cont = self._tabla(est)[h[:, None], d0[:, None], est.jj[None, :], s_a]                  # (B, N)
        v = torch.where(est.jj[None, :] == h[:, None], r, r + cont)
        v[b, i] = -_INF                                                        # j = i nunca es una jugada
        a = _argmax_primero(v, obs.mascara)
        return a, cotizar_regla(obs, a, est, self.regla)


# ═════════════════════════════════════════════════════════════════════════════
# B3
# ═════════════════════════════════════════════════════════════════════════════

class PoliticaB3(_ConEstatico):
    """B3: un paso sobre la tabla V de la DP (baselines/dp_relajada.py) con los intentos de cotización.

    Con el tablero observado del nodo i (precios por nivel, aceptación creída (a, b), cargas) y
    G_jk(t) = r_jk + V(j, t + τ_ij) (V(casa) = 0), P_k = σ(a − b·logit(u_k)) y t_r = t + r · COTIZACION_HORAS:

        B_r = max( E(t_r), max_j max_k [ P_k G_jk(t_r) + (1 − P_k) B_{r+1} ] )    (lanes con más de r cargas)
        E(t) = max_j e_j(t): la mejor jugada sin carga
        e_j(t) = R0_ij + V(j, t + τ_ij)                       (vacío a j: casa o reposicionamiento)

    r cuenta los rechazos futuros, hasta los que quedan en la visita. Elige la jugada (j, k) que alcanza B_0: destino
    y precio salen del mismo máximo (VACÍO si gana e_j). Empates por el índice menor.
    """
    nombre = "B3"

    def __init__(self, tabla: TablaDP, time_matrix, distance_arr, diesel_arr):
        self.tabla = tabla
        self._T_np, self._dist_np, self._diesel_np = time_matrix, distance_arr, diesel_arr
        self._t = None

    def _tablas(self, dev):
        """V (7, H, N, Ns) en el dispositivo (float32, como la tabla)."""
        if self._t is None or self._t.device != dev:
            self._t = torch.as_tensor(self.tabla.V).to(dev)
        return self._t

    def _s(self, tiempos):
        return torch.floor(tiempos / self.tabla.dt + 1e-9).long().clamp(max=self.tabla.Ns - 1)

    def _V(self, obs: ObsLote, est: _Estatico, s: torch.Tensor) -> torch.Tensor:
        """(B, N) float64: el valor V(j, s) de seguir desde cada destino j llegando en la franja s (B, N) para la casa y el día de
        salida de cada fila. Aquí, la tabla global; B3 con memoria lo sustituye por el plan del episodio."""
        Vt = self._tablas(est.device)
        return Vt[obs.dow0[:, None], obs.casa[:, None], est.jj[None, :], s].double()

    def _resolver(self, obs: ObsLote, est: _Estatico) -> tuple:
        """(v_cot, e1, Q) de la decisión AHORA (r = 0) para cada destino: el valor de la mejor cotización v_cot (B, N)
        (la opción de precio que la alcanza es argmax Q (B, N, K)) y el de la mejor jugada sin carga e1 (B, N)."""
        i, h, t = obs.nodo, obs.casa, obs.tiempo
        r_k = lane_reward_t(obs.precios, torch.ones_like(obs.precios), est.dist[i][..., None], est.diesel[i][..., None])
        r0 = lane_reward_t(torch.zeros_like(obs.precios[..., 0]), torch.zeros_like(obs.precios[..., 0]),
                           est.dist[i], est.diesel[i])
        P = _P(obs, est)[:, None, :]                                           # (B, 1, K)
        cotiza = obs.opciones[..., :N_NIVELES].any(dim=-1)
        vacia = obs.opciones[..., _VACIO]
        es_i = est.jj[None, :] == i[:, None]
        es_h = est.jj[None, :] == h[:, None]
        T_i = est.T[i]                                                         # (B, N)

        def cont(t_r):
            """(B, N) V(j, t_r + τ_ij); 0 para casa."""
            s = self._s(t_r[:, None] + T_i)
            c = self._V(obs, est, s)
            return torch.where(es_h, torch.zeros_like(c), c)

        quedan = _C - obs.n_rech
        B_ = torch.full((obs.B,), -_INF, dtype=torch.float64, device=est.device)
        for r in range(_C, -1, -1):
            t_r = t + r * COTIZACION_HORAS
            c_r = cont(t_r)
            e1 = torch.where(vacia, r0 + c_r, torch.full_like(c_r, -_INF))
            # Como la máscara del entorno: lejos de casa se cotiza solo si, al perder, todavía se puede volver.
            a_tiempo = (i == h) | (t_r + COTIZACION_HORAS + est.T[i, h] <= MAX_DURATION)
            permitido = cotiza & a_tiempo[:, None] & (obs.intentos > r) & (r < quedan)[:, None] & ~es_i
            Q = torch.where(permitido[..., None], P * (r_k + c_r[..., None]) + (1.0 - P) * B_[:, None, None],
                            torch.full_like(r_k, -_INF))
            v_cot = Q.amax(dim=-1)
            Bn = torch.where(obs.mascara, torch.maximum(v_cot, e1), torch.full_like(e1, -_INF)).amax(dim=1)
            Bn = torch.where(torch.isfinite(Bn), Bn, torch.full_like(Bn, PENALIZACION_USD))   # sin respaldo: falla
            B_ = torch.where(r <= quedan, Bn, B_)
        return v_cot, e1, Q

    def decidir(self, obs: ObsLote, activo=None) -> tuple:
        est = self._est(obs.nodo.device)
        v_cot, e1, Q = self._resolver(obs, est)
        a = _argmax_primero(torch.maximum(v_cot, e1), obs.mascara)
        b = obs.filas
        o = torch.where(v_cot[b, a] >= e1[b, a], Q[b, a].argmax(dim=-1), torch.full_like(a, _VACIO))
        return a, o

    def precio_en(self, obs: ObsLote, j: torch.Tensor, activo=None) -> torch.Tensor:
        """Opción de B3 para un destino FIJADO desde afuera (comparación "rutas del DRL + precio de la tabla"; `activo` solo
        lo usa B3 con memoria, para planificar únicamente las filas que siguen en curso): con el
        mismo máximo de `decidir` pero restringido a j. El valor de lo que pasa después de un rechazo (B_1) sigue
        siendo libre: se puede cambiar de destino. El nivel de precio que maximiza el valor, o VACÍO si gana la
        jugada sin carga (la regla miope si la tabla no ve ninguna jugada en j)."""
        est = self._est(obs.nodo.device)
        v_cot, e1, Q = self._resolver(obs, est)
        b, j = obs.filas, j.long()
        vc, ve = v_cot[b, j], e1[b, j]
        o = torch.where(vc >= ve, Q[b, j].argmax(dim=-1), torch.full_like(j, _VACIO))
        sin_jugada = ~torch.isfinite(torch.maximum(vc, ve))
        return torch.where(sin_jugada, cotizar_regla(obs, j, est, "miope"), o)
