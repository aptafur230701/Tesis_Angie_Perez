"""
baselines/estado_mercado.py
===========================
Lo que el entorno publica HOY del mercado y que B3 con memoria lee (el mismo load board público que lee el DRL):
las cargas de todas las lanes, la mediana de precio de cada lane, el índice de cada hub, el día de la semana y los
días de mercado desde la salida. No trae nada del futuro, del competidor ni del LTR.
"""

from dataclasses import dataclass

import torch


@dataclass
class EstadoMercado:
    """Estado de mercado de hoy para B filas (tensores en el dispositivo del entorno).

    cargas (B, N, N) int64 : cargas publicadas hoy en cada lane (`env.cargas_hoy`).
    p50 (B, N, N) f64      : mediana de precio de hoy, USD/milla; es la que está detrás de `env.margen_hoy`
                             (p50 · dist − costo). La diagonal (i → i, cargas locales) es una lane más: tiene cargas
                             y precio, aunque no sea una jugada.
    indice (B, N) f64      : índice de mercado de cada hub hoy (`env.market_index`).
    dow (B,) long          : día de la semana (lunes = 0) de la visita actual (`env.current_dow`).
    dia (B,) long          : días de mercado desde la salida (`env.dias_desde_salida`).
    """
    cargas: torch.Tensor
    p50: torch.Tensor
    indice: torch.Tensor
    dow: torch.Tensor
    dia: torch.Tensor

    @staticmethod
    def del_entorno(env) -> "EstadoMercado":
        dist = env.dist[None].double()
        con_dist = dist > 0
        p50 = torch.where(con_dist, (env.margen_hoy + env.costo[None].double()) / torch.where(con_dist, dist, 1.0),
                          torch.zeros((), dtype=torch.float64, device=dist.device))
        return EstadoMercado(cargas=env.cargas_hoy.long(), p50=p50, indice=env.market_index.double(),
                             dow=env.current_dow, dia=env.dias_desde_salida)
