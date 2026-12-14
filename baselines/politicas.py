"""
baselines/politicas.py
========================
B1 (greedy miope) y lo que comparte con B2 y B3 (baselines/b2_b3_memoria.py): la observación del lote, el valor inmediato de un arco y
la regla de precio, en tensores de torch.

Las políticas deciden para un LOTE de episodios a la vez en el dispositivo del entorno (la GPU en el servidor): en cada
paso reciben una `ObsLote` (máscara, tablero observado: cargas, precios por nivel y aceptación (a, b), nodo actual y hora
de cada fila) y `decidir` devuelve el DESTINO y la OPCIÓN de precio de cada fila. B1 y B2 cotizan
con una regla fija (`cotizar_regla`, por defecto REGLA_PRECIO_BASELINES = miope). Si la carga se pierde, la política vuelve a decidir en el mismo nodo con la lane enmascarada. Si no
hay carga que cotizar, la jugada es reposicionarse vacío a un nodo a ≤ REPOSICION_MAX_MILLAS (routing_env.py); no hay
acción de esperar.

Cada lane tiene varias cargas: si se pierde una, se puede cotizar otra (pricing.valor_reintentos). El precio cuenta
lo que cuesta perderlas todas (`cotizar_regla`): en la vuelta a casa es volver vacío (−c), no 0. B3 cotiza con el
óptimo de su propio plan (decide destino y precio a la vez).

El valor inmediato de un arco es el esperado con la cotización miope, max_k P_k·(p_k·d − c) con
P_k = σ(a − b·logit(u_k)) (`valor_inmediato`); en la vuelta a casa, max_k P_k·p_k·d − c (perder es volver vacío); −c si la
lane solo se puede recorrer VACÍA. Ninguna política recibe el escenario evaluado, ve el competidor ni ve los tableros de días que
todavía no han llegado. Los empates se rompen por el destino de índice menor.
"""

from dataclasses import dataclass

import numpy as np
import torch

from config import (
    HORAS_DIA_MERCADO, MAX_DURATION, PENALIZACION_USD, UBDP_DT_HORAS,
    REGLA_PRECIO_BASELINES, COTIZACIONES_MAX_POR_NODO,
)
from pricing import (
    N_NIVELES, U_NIVELES_ARR, indice_nivel, lane_cost_t, prob_ganar_t, valor_reintentos_t,
)
from baselines.estado_mercado import EstadoMercado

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
                           las políticas con `usa_mercado` (B2 y B3), B1 no lo necesita.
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
    con el diésel en su float32: valor inmediato, B2, B3 y el entorno) y `costo64` (el diésel pasado a float64 antes de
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
        self.por_dia = int(round(HORAS_DIA_MERCADO / self.dt))                       # franjas de un día de mercado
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
        return int(s * self.dt / HORAS_DIA_MERCADO + 1e-9)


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
