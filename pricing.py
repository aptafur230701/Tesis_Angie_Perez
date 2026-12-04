"""
pricing.py
==========
Cotización conjunta: niveles de precio por lane en
escala de percentiles, ubicación a(LTR) del modelo de aceptación, aceptación logística
P(ganar | u_k) = σ(a − b·logit(u_k)) (modelo logístico de precio-respuesta: Phillips 2005; Talluri y van Ryzin 2004;
McFadden 1974) y las reglas de precio fijas (mediana, miope óptima). Lo usan market_process,
el entorno, los baselines y las DP. Las funciones `*_t` son las mismas fórmulas en torch, para el entorno y
las features en el dispositivo (GPU). En cada nodo la política elige a la vez destino y nivel de precio.

La pendiente b (y a0, γ al calcular a) no tienen valor por defecto: los entrega siempre el mercado, así un barrido
de sensibilidad que los cambie llega a todos los usuarios por el mismo camino.
"""

import numpy as np
import torch

from config import (
    MPG, MARGINAL_COST_SIN_DIESEL, U_NIVELES, ACEPTACION_A_MIN, ACEPTACION_A_MAX,
)


# ═════════════════════════════════════════════════════════════════════════════
# Cotización conjunta
# ═════════════════════════════════════════════════════════════════════════════

PCT_CUANTILES = np.array([0.0, 0.25, 0.5, 0.75, 0.90, 1.0])   # percentiles de [min, q1, q2, q3, p90, max]
U_NIVELES_ARR = np.asarray(U_NIVELES, dtype=np.float64)       # (K,) percentil de cada nivel de precio
N_NIVELES = len(U_NIVELES_ARR)
REGLAS_PRECIO = ("mediana", "miope")


def interp_cuantiles(u: np.ndarray, cuantiles: np.ndarray) -> np.ndarray:
    """Inversión de cuantiles por interpolación lineal (Paso 4b-2 de la metodología).

    u : (...,) en [0, 1]. cuantiles : (..., 6) con los puntos [min, q1, q2, q3, p90, max], que se
    interpolan en los percentiles `PCT_CUANTILES` = [0, .25, .5, .75, .90, 1]. Devuelve (...,).
    Es la misma función que convierte en dólares el percentil sorteado de la tarifa
    (market_process) y los percentiles fijos de los niveles de precio (`precios_niveles`).
    """
    seg = np.clip(np.searchsorted(PCT_CUANTILES, u, side="right") - 1, 0, len(PCT_CUANTILES) - 2)
    p0, p1 = PCT_CUANTILES[seg], PCT_CUANTILES[seg + 1]
    v0 = np.take_along_axis(cuantiles, seg[..., None], axis=-1)[..., 0]
    v1 = np.take_along_axis(cuantiles, (seg + 1)[..., None], axis=-1)[..., 0]
    t = np.where(p1 > p0, (u - p0) / np.maximum(p1 - p0, 1e-12), 0.0)
    return v0 + t * (v1 - v0)


def precios_niveles(cuantiles: np.ndarray, u_niveles: np.ndarray = U_NIVELES_ARR) -> np.ndarray:
    """USD/milla de cada nivel de precio: F⁻¹_{lane,día}(u_k).

    cuantiles : (..., 6) de la lane y el día (ordenados de menor a mayor).
    Devuelve (..., K), no decreciente en K si los cuantiles están ordenados.
    """
    c = np.asarray(cuantiles, dtype=np.float64)
    u = np.asarray(u_niveles, dtype=np.float64)
    forma = c.shape[:-1] + u.shape
    p = interp_cuantiles(np.broadcast_to(u, forma), np.broadcast_to(c[..., None, :], forma + (c.shape[-1],)))
    return p


LTR_MIN = 0.01   # piso numérico del LTR (hub sin dato, LTR = 0): evita dividir entre 0; el LTR positivo más bajo
                 # observado es ≈ 0.03, así que solo actúa sobre los ceros


U_EPS = 1e-6     # los percentiles se acotan a [U_EPS, 1 − U_EPS] antes del logit: U = 0 o 1 no dan ±inf


def _sigmoide(z) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))     # estable para |z| grande, sin avisos de overflow


def _logit(u) -> np.ndarray:
    u = np.clip(np.asarray(u, dtype=np.float64), U_EPS, 1.0 - U_EPS)
    return np.log(u / (1.0 - u))


def ubicacion_aceptacion(ltr, ltr_ref: float, a0, gamma) -> np.ndarray:
    """a = clip(a0 + γ · ln(LTR / LTR_REF), A_MIN, A_MAX): ubicación de la logística de aceptación en el nodo de origen.

    Con LTR = LTR_REF, a = a0. LTR alto (más cargas que camiones) ⇒ a alto: es más fácil ganar a igual percentil.
    Un LTR ≤ 0 (hub sin dato) se trata como LTR_MIN.
    """
    ltr = np.maximum(np.asarray(ltr, dtype=np.float64), LTR_MIN)
    return np.clip(a0 + gamma * np.log(ltr / ltr_ref), ACEPTACION_A_MIN, ACEPTACION_A_MAX)


def prob_ganar(u_nivel, a, b) -> np.ndarray:
    """P(ganar | u) = σ(a − b · logit(u)): probabilidad de que el mejor competidor cotice por encima del percentil u."""
    return _sigmoide(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) * _logit(u_nivel))


def valor_reintentos(P, margen, base, intentos: int) -> tuple:
    """Cotizar hasta `intentos` cargas de una misma lane, una tras otra, con el mejor precio en cada intento.

    V_0 = base (lo que vale perderlas todas) y V_a = max_k [P_k · margen_k + (1 − P_k) · V_{a−1}] con a intentos.
    P, margen : (..., K); base : (...). Devuelve (V, k): V (intentos+1, ...) y k (intentos, ...) con k[a−1] el
    nivel óptimo cuando quedan a intentos."""
    P, margen = np.asarray(P, dtype=np.float64), np.asarray(margen, dtype=np.float64)
    forma = np.broadcast_shapes(P.shape, margen.shape)[:-1]
    V, ks = [np.broadcast_to(np.asarray(base, dtype=np.float64), forma)], []
    for _ in range(intentos):
        q = P * margen + (1.0 - P) * V[-1][..., None]
        ks.append(q.argmax(axis=-1))
        V.append(q.max(axis=-1))
    return np.stack(V), np.stack(ks)


def percentil_competidor(U, a, b) -> np.ndarray:
    """Percentil del mejor competidor a partir de un uniforme U: u_comp = σ((logit(U) + a) / b).

    Equivale exactamente a P(ganar | u) = σ(a − b · logit(u)): P(u_comp > u) = P(U > σ(b·logit(u) − a)).
    Con a = 0 y b = 1, u_comp = U: el competidor cotiza la tarifa sorteada.
    """
    return _sigmoide((_logit(U) + np.asarray(a, dtype=np.float64)) / np.asarray(b, dtype=np.float64))


def gana(u_nivel, u_comp) -> np.ndarray:
    """La cotización en el percentil u_nivel gana si queda por debajo del mejor competidor.

    Se compara en percentiles (no en dólares) para evitar empates en lanes con cuantiles repetidos.
    Ningún nivel gana siempre: el más bajo es p10 (U_NIVELES).
    """
    return np.asarray(u_nivel, dtype=np.float64) < np.asarray(u_comp, dtype=np.float64)


def indice_nivel(u: float, u_niveles: np.ndarray = U_NIVELES_ARR) -> int:
    """Índice en U_NIVELES del nivel con percentil `u` (p. ej. 0.5 → el nivel de la mediana)."""
    idx = np.flatnonzero(np.isclose(u_niveles, u))
    if idx.size == 0:
        raise ValueError(f"U_NIVELES no tiene el percentil {u}")
    return int(idx[0])


def nivel_regla(regla: str, precios: np.ndarray, dist, costo, a, b,
                u_niveles: np.ndarray = U_NIVELES_ARR) -> np.ndarray:
    """Nivel (índice en U_NIVELES) que cotiza una regla fija de precio.

    precios : (..., K) USD/milla por nivel (`precios_niveles`).
    dist, costo, a : broadcastables a precios.shape[:-1]. b : pendiente de la aceptación (escalar).
    regla :
      · "mediana"   — u = 0.5.
      · "miope"     — argmax_k σ(a − b·x_k) · (p_k · dist − costo), con x_k = logit(u_k): optimiza contra el
                      mercado solo el tramo actual, sin mirar el futuro.
    Devuelve (...,) int64.
    """
    precios = np.asarray(precios, dtype=np.float64)
    forma = precios.shape[:-1]
    dist = np.broadcast_to(np.asarray(dist, dtype=np.float64), forma)
    costo = np.broadcast_to(np.asarray(costo, dtype=np.float64), forma)
    if regla == "mediana":
        return np.full(forma, indice_nivel(0.5, u_niveles), dtype=np.int64)
    if regla == "miope":
        a = np.broadcast_to(np.asarray(a, dtype=np.float64), forma)
        valor = prob_ganar(u_niveles, a[..., None], b) * (precios * dist[..., None] - costo[..., None])
        return valor.argmax(axis=-1).astype(np.int64)
    raise ValueError(f"regla de precio desconocida: {regla!r} (opciones: {REGLAS_PRECIO})")


# ═════════════════════════════════════════════════════════════════════════════
# Versiones en torch (entorno, features y entrenamiento en el dispositivo)
# ═════════════════════════════════════════════════════════════════════════════
# Mismas fórmulas que las de numpy de arriba, sobre tensores del dispositivo que se les pase.

def interp_cuantiles_t(u: torch.Tensor, cuantiles: torch.Tensor, pct: torch.Tensor = None) -> torch.Tensor:
    """`interp_cuantiles` en torch: u (...,), cuantiles (..., 6) → (...,), en el dtype de `cuantiles`.
    pct: PCT_CUANTILES ya en el dispositivo y el dtype de `cuantiles` (el entorno lo crea una vez). Sin él se copia
    de la CPU en cada llamada, lo que no se puede dentro de una captura de CUDA graphs (rollout_grafo)."""
    if pct is None:
        pct = torch.as_tensor(PCT_CUANTILES, dtype=cuantiles.dtype, device=cuantiles.device)
    u = u.to(cuantiles.dtype)
    seg = (torch.searchsorted(pct, u.contiguous(), right=True) - 1).clamp(0, len(PCT_CUANTILES) - 2)
    p0, p1 = pct[seg], pct[seg + 1]
    v0 = torch.gather(cuantiles, -1, seg.unsqueeze(-1)).squeeze(-1)
    v1 = torch.gather(cuantiles, -1, (seg + 1).unsqueeze(-1)).squeeze(-1)
    t = (u - p0) / (p1 - p0).clamp_min(1e-12)
    return v0 + t * (v1 - v0)


def formas_remuestreo(n) -> list:
    """Formas gamma de la Dirichlet con que se remuestrean q1, q2, q3 y p90 de una lane con n ≥ 1 cargas: (n + 1) por la
    masa de cada tramo entre percentiles (0, .25, .5, .75, .9, 1). Las sumas acumuladas de las gammas, normalizadas, son
    los percentiles reales en los que caen los cuantiles del escenario: media p y varianza p(1−p)/(n+2). n: array o
    tensor."""
    return [(n + 1.0) * masa for masa in (0.25, 0.25, 0.25, 0.15, 0.10)]


def precios_niveles_t(cuantiles: torch.Tensor, u_niveles: torch.Tensor, pct: torch.Tensor = None) -> torch.Tensor:
    """`precios_niveles` en torch: cuantiles (..., 6) y u_niveles (K,) del mismo dispositivo → (..., K)."""
    forma = (*cuantiles.shape[:-1], u_niveles.shape[0])
    return interp_cuantiles_t(u_niveles.expand(forma), cuantiles.unsqueeze(-2).expand(*forma, cuantiles.shape[-1]), pct)


def ubicacion_aceptacion_t(ltr: torch.Tensor, ltr_ref: float, a0, gamma) -> torch.Tensor:
    """`ubicacion_aceptacion` en torch. a0 y gamma pueden ser tensores 0-d del dispositivo (así un barrido los
    actualiza en el sitio sin que un CUDA graph conserve el valor viejo) o escalares."""
    return torch.clamp(a0 + gamma * torch.log(ltr.clamp_min(LTR_MIN) / ltr_ref), ACEPTACION_A_MIN, ACEPTACION_A_MAX)


def prob_ganar_t(u_nivel: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`prob_ganar` en torch: σ(a − b · logit(u)). b es un tensor 0-d del dispositivo (lo entrega el mercado)."""
    return torch.sigmoid(a - b * torch.logit(u_nivel, eps=U_EPS))


def percentil_competidor_t(U: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`percentil_competidor` en torch: σ((logit(U) + a) / b). Solo operaciones de tensores: capturable en CUDA graph."""
    return torch.sigmoid((torch.logit(U, eps=U_EPS) + a) / b)


def valor_reintentos_t(P: torch.Tensor, margen: torch.Tensor, base: torch.Tensor, intentos: int) -> torch.Tensor:
    """`valor_reintentos` en torch (solo V): (intentos+1, ...) con V[a] el valor de cotizar hasta a cargas."""
    V = [base.expand(torch.broadcast_shapes(P.shape, margen.shape)[:-1])]
    for _ in range(intentos):
        V.append((P * margen + (1.0 - P) * V[-1].unsqueeze(-1)).amax(dim=-1))
    return torch.stack(V)


def lane_cost_t(distance: torch.Tensor, diesel: torch.Tensor) -> torch.Tensor:
    """`lane_cost_row` en torch."""
    return distance * (diesel / MPG) + distance * MARGINAL_COST_SIN_DIESEL


def lane_reward_t(rate: torch.Tensor, loads: torch.Tensor, distance: torch.Tensor, diesel: torch.Tensor) -> torch.Tensor:
    """`problem_data.lane_reward` en torch: round(p·d·[loads > 0] − c). torch.round redondea al par, como np.round."""
    revenue = torch.where(loads > 0, rate * distance, torch.zeros_like(rate))
    return torch.round(revenue - lane_cost_t(distance, diesel))


# ═════════════════════════════════════════════════════════════════════════════
# Utilidades compartidas
# ═════════════════════════════════════════════════════════════════════════════

def lane_cost_row(distance_row: np.ndarray, diesel_row: np.ndarray) -> np.ndarray:
    """Costo en USD de recorrer cada lane saliente (misma fórmula que problem_data.lane_reward); sirve con (N,) o (N, N)."""
    return distance_row * (diesel_row / MPG) + distance_row * MARGINAL_COST_SIN_DIESEL


def percentil_historico(valor: float, serie: np.ndarray, cargas: np.ndarray = None) -> float:
    """Percentil (0-100) de `valor` dentro de `serie` (fracción de la serie menor o igual al valor).

    cargas : si se pasa, solo cuentan los días con carga (> 0): el histórico trae tarifa también en días
        sin carga, que el camión nunca habría visto ofertada.
    """
    serie = np.asarray(serie, dtype=float)
    ok = np.isfinite(serie)
    if cargas is not None:
        ok &= np.asarray(cargas) > 0
    serie = serie[ok]
    return float("nan") if serie.size == 0 else 100.0 * float(np.mean(serie <= valor))

