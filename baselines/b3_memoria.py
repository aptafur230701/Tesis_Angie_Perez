"""
baselines/b3_memoria.py
=======================
B3 con memoria del mercado: la misma decisión de un paso de `PoliticaB3` (baselines/politicas.py), pero el valor de seguir desde
cada nodo, V(j, franja), sale de un PLAN del episodio y no de la tabla global.

El plan (`baselines/plan_episodio.py`) es la DP de la casa del camión sobre los tableros que el pronóstico espera a partir del mercado
publicado HOY (`ObsLote.mercado`: las cargas, la mediana de precio y el índice de toda la red; lo mismo que lee el DRL). Se calcula
al salir y se recalcula cada vez que el camión llega a un nodo en un día de mercado nuevo, con el mercado que ya se ve ese día; dentro
de un día (los rechazos de una visita, los viajes que no cruzan la medianoche) el plan no cambia.

B3 no ve nada que el DRL no vea: ni el competidor, ni los tableros de días que todavía no han llegado. De los días siguientes solo
sabe lo que el pronóstico (estimado del banco de entrenamiento) dice a partir del tablero de hoy.
"""

import hashlib

import torch

from config import MARKET_DIAS_EPISODIO, MAX_DURATION, UBDP_DT_HORAS, UBDP_S, UBDP_SEED
from baselines.plan_episodio import PlanEstatico, plan_de_episodio
from baselines.politicas import ObsLote, PoliticaB3, _Estatico

_VERSION = "b3-memoria-v1"       # cambia si cambia lo que calcula el plan: invalida los cachés de evaluación


class PoliticaB3Memoria(PoliticaB3):
    """B3 que lee el plan del episodio (una fila de `planes` por episodio del lote) en vez de la tabla V global.

    `tabla` solo se usa para la rejilla de franjas (`dt`, `Ns`), que debe ser la del plan; sus valores no se leen. `modelo` es el
    `ModeloPronostico` del banco de entrenamiento; `S` los sorteos de cada día de mercado del plan y `semilla` la base de los
    sorteos (cada plan se siembra además con el día, la casa y las cargas de hoy: el mismo estado da el mismo plan en cualquier
    fila o tamaño de lote). `tiempo_prep` son los segundos que tardó en estar listo el pronóstico (se informan aparte de la evaluación).

    Una fila se replanifica si está activa y es su primera decisión (`tiempo == 0`), cambió el día de mercado desde su último plan o
    cambió su casa. El estado se reinicia si cambia el tamaño del lote.
    """
    usa_mercado = True

    def __init__(self, tabla, market, time_matrix, distance_arr, diesel_arr, modelo, S: int = UBDP_S, semilla: int = UBDP_SEED,
                 tiempo_prep: float = 0.0):
        super().__init__(tabla, time_matrix, distance_arr, diesel_arr)
        Ns = int(MAX_DURATION / UBDP_DT_HORAS + 1e-9) + 1
        if tabla.Ns != Ns or abs(tabla.dt - UBDP_DT_HORAS) > 1e-12:
            raise ValueError(f"la tabla es de {tabla.Ns} franjas de {tabla.dt} h y el plan usa {Ns} de {UBDP_DT_HORAS} h")
        self.market, self.modelo, self.S, self.semilla, self.tiempo_prep = market, modelo, int(S), int(semilla), float(tiempo_prep)
        self._plan_est = None
        self.planes = self.q_plan = self.casa_plan = None

    def firma_memoria(self) -> str:
        """Huella de lo que determina los planes (para el caché de evaluación): el pronóstico (su firma es la del banco), los sorteos y
        el horizonte. La tabla V global no entra: B3 con memoria no la lee."""
        return hashlib.sha1(repr((_VERSION, self.modelo.firma(), self.S, self.semilla, MARKET_DIAS_EPISODIO, UBDP_DT_HORAS)).encode()).hexdigest()

    # ── Plan ─────────────────────────────────────────────────────────────────

    def _estatico_del_plan(self, device) -> PlanEstatico:
        if self._plan_est is None or self._plan_est.device != torch.device(device):
            self._plan_est = PlanEstatico(self._T_np, self._dist_np, self._diesel_np, device)
        return self._plan_est

    def _planificar(self, obs: ObsLote, activo) -> None:
        """Deja en `planes` el plan vigente de cada fila activa: calcula el de las filas que lo necesitan."""
        if obs.mercado is None:
            raise ValueError("B3 con memoria necesita el estado del mercado de hoy: ObsLote.del_entorno(env, masks, con_mercado=True)")
        est = self._est(obs.nodo.device)
        pe, B = self._estatico_del_plan(est.device), obs.B
        if self.planes is None or self.planes.shape[0] != B or self.planes.device != est.device:
            self.planes = torch.zeros((B, est.N, pe.Ns), dtype=torch.float32, device=est.device)
            self.q_plan = torch.full((B,), -1, dtype=torch.long, device=est.device)
            self.casa_plan = torch.full((B,), -1, dtype=torch.long, device=est.device)
        activas = torch.ones(B, dtype=torch.bool, device=est.device) if activo is None else activo.bool()
        dia = obs.mercado.dia.long()
        nuevas = activas & ((obs.tiempo <= 0) | (dia != self.q_plan) | (obs.casa != self.casa_plan))
        for b in torch.nonzero(nuevas).flatten().tolist():
            self.planes[b] = plan_de_episodio(self.modelo, pe, self.market, obs.mercado, b, int(obs.casa[b]), self.S, self.semilla).to(est.device)
            self.q_plan[b], self.casa_plan[b] = dia[b], obs.casa[b]

    def _V(self, obs: ObsLote, est: _Estatico, s: torch.Tensor) -> torch.Tensor:
        """(B, N) float64: V(j, s) del plan de cada fila."""
        return self.planes[obs.filas[:, None], est.jj[None, :], s].double()

    # ── Decisión ─────────────────────────────────────────────────────────────

    def decidir(self, obs: ObsLote, activo=None) -> tuple:
        self._planificar(obs, activo)
        return super().decidir(obs, activo)

    def precio_en(self, obs: ObsLote, j: torch.Tensor, activo=None) -> torch.Tensor:
        self._planificar(obs, activo)
        return super().precio_en(obs, j, activo)
