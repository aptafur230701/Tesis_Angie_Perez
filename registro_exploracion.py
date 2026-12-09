"""
registro_exploracion.py
=======================
Medidas de exploración de cada update (config.REGISTRO_EXPLORACION=1). Se calculan sobre las transiciones muestreadas,
con los mismos pesos del rollout y antes del update PPO. No consumen números aleatorios ni cambian pesos: el
entrenamiento es el mismo con registro o sin él.

  · destinos_validos      : destinos válidos por decisión (media).
  · pct_distinto_destino  : % de destinos muestreados distintos del más probable, entre las decisiones con ≥ 2 destinos.
  · pct_distinto_precio   : % de opciones de precio distintas de la más probable para el destino elegido, entre las
                            decisiones con ≥ 2 opciones.
  · frac_nivel_<k>        : fracción de las cotizaciones en el nivel k (0 = p10 … 8 = p90).

La entropía ya la calcula am_training. El resultado queda en registro_exploracion.csv, en la carpeta de la corrida.
"""

import os

import torch

from model.encoder import COT_COLS
from pricing import N_NIVELES

ARCHIVO_REGISTRO = "registro_exploracion.csv"
MUESTRA_DECISIONES = 4096      # decisiones (repartidas por todo el rollout) en las que se compara con la más probable
BLOQUE = 512                   # filas por pase de la red
_RUTAS = (("ruta_largo_medio", "mean_length"), ("ruta_largo_p90", "p90_length"),
          ("ruta_tasa_atraso", "time_violation_rate"))      # columna del CSV, clave de log_entry["diag_rutas"]


def _porcentaje(distinta: list, cuenta: list) -> float:
    d, c = torch.cat(distinta), torch.cat(cuenta)
    return 100.0 * float(d[c].float().mean()) if bool(c.any()) else float("nan")


@torch.no_grad()
def medir_exploracion(agent, tr: dict, amp=None) -> dict:
    """Las medidas de un rollout. tr: transiciones de am_training._rollout (o del grabado); amp: el dtype de la
    precisión mixta del rollout. agent debe estar en eval(), como en el rollout."""
    from am_training import _FEATS, _autocast, _tronco_politica       # aquí: am_training importa este módulo

    mask = tr["mask"].bool()
    n = mask.shape[0]
    res = {"destinos_validos": float(mask.sum(1).float().mean())}

    filas = torch.linspace(0, n - 1, min(n, MUESTRA_DECISIONES), device=mask.device).long()
    claves = _FEATS + ("opciones", "current_node")
    dist_j, hay_j, dist_o, hay_o = [], [], [], []
    for ini in range(0, filas.numel(), BLOQUE):
        i = filas[ini:ini + BLOQUE]
        feats = {k: tr[k][i] for k in claves}
        emb, h_t, logits, glimpse = _tronco_politica(agent, feats, mask[i], amp)
        destino, opcion = tr["action"][i], tr["opcion"][i]
        with _autocast(mask.device, amp):
            mas_probable = agent.decoder.greedy_precio(h_t, glimpse, emb, destino, feats["opciones"],
                                                       feats["node_feats"][..., COT_COLS])
        dist_j.append(logits.argmax(-1) != destino)
        hay_j.append(mask[i].sum(1) >= 2)
        dist_o.append(mas_probable != opcion)
        hay_o.append(feats["opciones"][torch.arange(i.numel(), device=i.device), destino].sum(1) >= 2)
    res["pct_distinto_destino"] = _porcentaje(dist_j, hay_j)
    res["pct_distinto_precio"] = _porcentaje(dist_o, hay_o)

    niveles = tr["opcion"][tr["cotizo"].bool()]
    cuenta = torch.bincount(niveles, minlength=N_NIVELES)[:N_NIVELES].float()
    frac = (cuenta / cuenta.sum().clamp_min(1)).tolist()
    res.update({f"frac_nivel_{k}": frac[k] for k in range(N_NIVELES)})
    return res


def guardar_registro(output_dir: str, training_log: list):
    """Escribe los escalares de cada update en registro_exploracion.csv. Devuelve la ruta, o None si el entrenamiento
    corrió sin registro."""
    if not any("destinos_validos" in e for e in training_log):
        return None
    import pandas as pd

    filas = []
    for e in training_log:
        fila = {k: v for k, v in e.items() if isinstance(v, (int, float))}
        rutas = e.get("diag_rutas") or {}                    # largo en tramos (viajes) por ciclo
        for columna, clave in _RUTAS:
            if clave in rutas:
                fila[columna] = rutas[clave]
        filas.append(fila)
    ruta = os.path.join(output_dir, ARCHIVO_REGISTRO)
    pd.DataFrame(filas).to_csv(ruta, index=False)
    return ruta
