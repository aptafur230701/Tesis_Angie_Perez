"""
reglas_precio.py
================
Regla de precio con la que se entrena el DRL (ablación de la decisión de precio, main.py --precio):

  · "aprendido" : la cabeza de precio decide (el modelo principal); no hay regla.
  · "mediana"   : la tarifa p50 en TODOS los tramos, sin excepciones.
  · "miope"     : baselines.politicas.cotizar_regla(..., "miope"): el nivel que maximiza la ganancia esperada del tramo.

La regla no toca la red ni el PPO: restringe las opciones válidas que ve la cabeza de precio a UNA por destino. Así
log π(o | j) = 0, la entropía y el gradiente del precio son 0, y el rollout (grabado y sin grabar), el self-critical, la
validación y la evaluación heredan la regla por pasar todos por greedy_rollout.construir_features. Un tramo sin carga
cotizable va VACÍO; uno cotizable siempre se cotiza. Las features de nodo y la máscara de destinos no cambian.

Sin sincronizaciones ni asignaciones por índice: se graba dentro de los CUDA graphs de rollout_grafo.
"""

import torch

from baselines.politicas import ObsLote, _Estatico, cotizar_regla
from pricing import N_NIVELES, indice_nivel
from routing_env import OPCION_VACIO

REGLAS_ENTRENAMIENTO = ("mediana", "miope", "aprendido")


class ReglaPrecio:
    """Una regla fija de precio ("mediana" o "miope") como restricción de las opciones de cada destino."""

    def __init__(self, nombre: str, time_matrix, distance_arr, diesel_arr, device):
        dev = torch.device(device)
        self.nombre = nombre
        self._est = _Estatico(time_matrix, distance_arr, diesel_arr, dev)
        self._niveles = torch.arange(N_NIVELES, device=dev)
        self._p50 = indice_nivel(0.5)          # aquí y no en opciones(): usa numpy, que cortaría el paso grabado

    def opciones(self, env) -> torch.Tensor:
        """(B, N, K+1) bool: de env.opciones_validas, la única opción que permite la regla en cada destino válido."""
        op = env.opciones_validas
        cotizable = op[..., :N_NIVELES].any(dim=-1)                       # (B, N)
        if self.nombre == "mediana":
            nivel = torch.full_like(cotizable, self._p50, dtype=torch.long)
        else:
            obs = ObsLote.del_entorno(env, op.any(dim=-1))
            nivel = cotizar_regla(obs, self._est.jj.expand(op.shape[0], -1), self._est, "miope")
        niveles = (self._niveles == nivel[..., None]) & cotizable[..., None]
        vacio = op[..., OPCION_VACIO:OPCION_VACIO + 1] & ~cotizable[..., None]
        return torch.cat([niveles, vacio], dim=-1)


def crear_regla(nombre: str, time_matrix, distance_arr, diesel_arr, device):
    """La ReglaPrecio de `nombre`, o None con "aprendido"."""
    if nombre not in REGLAS_ENTRENAMIENTO:
        raise ValueError(f"regla de precio desconocida: {nombre!r} (válidas: {', '.join(REGLAS_ENTRENAMIENTO)})")
    if nombre == "aprendido":
        return None
    return ReglaPrecio(nombre, time_matrix, distance_arr, diesel_arr, device)
