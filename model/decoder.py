"""
model/decoder.py
================
Pointer decoder para el agente AM-Actor-Critic.

Recibe el vector de contexto h_t (de ContextNetwork) y los embeddings de nodos
(de AttentionEncoder) y produce la acción (destino j, opción de precio o), con
o ∈ {nivel 0 … K−1, VACÍO}.

Flujo interno
-------------
1. GlimpseAttention  — cross-attention (h_t → embeddings) → h_t refinado
2. PointerAttention  — compatibilidad dot-product + tanh(C) → logits por nodo
3. apply_mask        — logits de destinos inválidos → -inf; softmax → π(j|s)
4. PriceHead         — valor esperado por nivel + MLP sobre [h_t ; glimpse ; e_j ; cotización de la lane],
                       enmascarado con las opciones válidas de j → π(o|s, j)

Orden autorregresivo: primero j (máscara = el destino tiene alguna opción válida), después o.
    log π(j, o | s) = log π(j | s) + log π(o | s, j)
Si para j solo hay una opción válida (p. ej. solo VACÍO), log π(o | s, j) = 0. La entropía se devuelve por
separado (destino y precio) para poder ponderarlas distinto en el PPO. π(j | s) no depende de la cabeza de
precio, así que la comparación a ruta fija puede fijar el destino del DRL y cambiar solo la regla de precio.
· Entrenamiento (PPO): act_cotizacion samplea; act_mixto samplea en unas filas y toma el argmax en el resto
  (rollout muestreado + greedy del self-critical en un solo batch); evaluate_cotizacion recalcula log π(j, o)
  y las entropías.
· Evaluación (greedy): greedy_cotizacion (argmax de j y de o); greedy_precio para un destino dado.

Compatibilidad
--------------
· La máscara de destinos es la del entorno (routing_env.VectorRoutingEnv): tensor bool (o 0/1), True = válido;
  la de opciones es env.opciones_validas (bool, True = válida).
· Sin dependencias de model/agent.py, am_training.py ni routing_env.py.
"""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import config
from config import CHECK_TENSORS
from model.debug_utils import check_tensor
from model.encoder import COT_P, COT_V, N_COT_FEATURES, compatibilidad, normas_qk, proyectar_cabezas
from pricing import N_NIVELES


# ─────────────────────────────────────────────────────────────────────────────
# Bloque 1: Glimpse — cross-attention para refinar el contexto
# ─────────────────────────────────────────────────────────────────────────────

class GlimpseAttention(nn.Module):
    """
    Cross-attention multi-cabeza: el contexto h_t consulta los embeddings
    de nodos y produce un contexto refinado h_t'.

    Query  : h_t            — vector de contexto (batch, d_h)
    Keys   : embeddings     — (batch, N, d_h)
    Values : embeddings     — (batch, N, d_h)
    Salida : h_t'           — (batch, d_h)

    Parámetros
    ----------
    d_h     : int — dimensión del embedding.
    n_heads : int — cabezas de atención (debe dividir d_h).
    """

    def __init__(self, d_h: int, n_heads: int):
        super().__init__()
        assert d_h % n_heads == 0, "d_h debe ser divisible por n_heads"
        self.n_heads = n_heads
        self.d_k     = d_h // n_heads

        self.W_q = nn.Linear(d_h, d_h, bias=False)
        self.W_k = nn.Linear(d_h, d_h, bias=False)
        self.W_v = nn.Linear(d_h, d_h, bias=False)
        self.W_o = nn.Linear(d_h, d_h, bias=False)
        self.norm_q, self.norm_k = normas_qk(self.d_k)

    def forward(
        self,
        context:    torch.Tensor,   # (batch, d_h)
        embeddings: torch.Tensor,   # (batch, N, d_h)
        mask:       torch.Tensor,   # (batch, N) bool — True = inválido
    ) -> torch.Tensor:
        """Retorna el contexto refinado h_t' de forma (batch, d_h)."""
        B, N, _ = embeddings.shape
        H, dk   = self.n_heads, self.d_k

        # Query desde el contexto: (batch, 1, d_h) → (batch, H, 1, dk)
        Q = proyectar_cabezas(self.W_q, self.norm_q, context.unsqueeze(1), H)
        # Keys/Values desde embeddings: (batch, N, d_h) → (batch, H, N, dk)
        K = proyectar_cabezas(self.W_k, self.norm_k, embeddings, H)
        V = self.W_v(embeddings).view(B, N, H, dk).transpose(1, 2)

        scores = compatibilidad(Q, K)                             # (B,H,1,N), float32

        # Enmascarar nodos inválidos antes del softmax
        if mask is not None:
            scores = scores.masked_fill(
                mask.unsqueeze(1).unsqueeze(2),  # (B,1,1,N)
                float("-inf")
            )

        attn = F.softmax(scores, dim=-1)          # (B, H, 1, N)
        check_tensor("GlimpseAttention attn", attn)
        out  = torch.matmul(attn, V)              # (B, H, 1, dk)
        out  = out.squeeze(2).transpose(1, 2).contiguous().view(B, -1)  # (B, d_h)
        return self.W_o(out)


# ─────────────────────────────────────────────────────────────────────────────
# Bloque 2: Pointer — logits finales con clipping tanh
# ─────────────────────────────────────────────────────────────────────────────

class PointerAttention(nn.Module):
    """
    Atención de puntero: compatibilidad entre el contexto refinado h_t' y
    los embeddings de nodos, con clipping tanh (C · tanh(score/sqrt(dk))).

    La constante C (default 10) controla la entropía de la distribución:
    valores altos producen distribuciones más concentradas.

    Entrada : h_t' (batch, d_h), embeddings (batch, N, d_h)
    Salida  : logits sin enmascarar (batch, N)
    """

    def __init__(self, d_h: int, clip_C: float = 10.0):
        super().__init__()
        self.clip_C = clip_C
        self.W_q    = nn.Linear(d_h, d_h, bias=False)
        self.W_k    = nn.Linear(d_h, d_h, bias=False)
        self.d_k    = d_h

    def puntajes(
        self,
        context:    torch.Tensor,   # (batch, d_h)
        embeddings: torch.Tensor,   # (batch, N, d_h)
    ) -> torch.Tensor:
        """(batch, N): la compatibilidad antes del tanh, en float32 también con precisión mixta (en 16 bits el
        gradiente del tanh es exactamente 0 desde |s| ≈ 5)."""
        q = self.W_q(context).unsqueeze(1)          # (batch, 1, d_h)
        k = self.W_k(embeddings)                     # (batch, N, d_h)
        return compatibilidad(q, k).squeeze(1)       # (batch, N)

    def logits(self, puntajes: torch.Tensor) -> torch.Tensor:
        return self.clip_C * torch.tanh(puntajes)

    def forward(self, context: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        """Retorna logits sin enmascarar de forma (batch, N)."""
        return self.logits(self.puntajes(context, embeddings))


def penalizacion_atasco(puntajes: torch.Tensor, validos: torch.Tensor, umbral: float) -> torch.Tensor:
    """(batch,): en las decisiones con el puntero atrapado (dos o más destinos válidos, todos con puntaje > umbral o
    todos < −umbral: logits iguales y sin gradiente de política), la media sobre los válidos de (|s| − umbral)²; 0 en
    las demás. Su gradiente no pasa por el tanh, así que existe aunque esté saturado. validos (batch, N) bool.

    Sin sincronizaciones ni formas que dependan de los datos: entra en el update PPO compilado."""
    n = validos.sum(dim=-1)
    bajo = puntajes.masked_fill(~validos, float("inf")).amin(dim=-1)
    alto = puntajes.masked_fill(~validos, float("-inf")).amax(dim=-1)
    atrapada = (n >= 2) & ((bajo > umbral) | (alto < -umbral))
    exceso = (puntajes.abs() - umbral).clamp_min(0.0) ** 2
    exceso = exceso.masked_fill(~validos, 0.0).sum(dim=-1) / n.clamp_min(1)
    return torch.where(atrapada, exceso, torch.zeros_like(exceso))


# ─────────────────────────────────────────────────────────────────────────────
# Bloque 3: cabeza de precio (cotización conjunta)
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def _en_float32(ref: torch.Tensor):
    """Con config.PRECIO_FP32, apaga la precisión mixta dentro del bloque y pasa a float32 lo que entre por `ref`
    (las entradas de la cabeza vienen en 16 bits del encoder y del glimpse). Sin él, no hace nada."""
    if not config.PRECIO_FP32:
        yield
        return
    with torch.autocast(device_type=ref.device.type, enabled=False):
        yield


class PriceHead(nn.Module):
    """
    Logits de las opciones de precio (K niveles + VACÍO) para el destino ya elegido.

    Entrada : h_t (batch, d_h), glimpse h_t' (batch, d_h), e_j (batch, d_h) y las features de cotización de la
              lane (batch, N_COT_FEATURES): entre ellas v_k = P_k·(p_k·d − c)/p95 y P_k (model/encoder.py)
    Salida  : logits sin enmascarar (batch, n_opciones)

        logit_k = τ · (v_k + P_k · Δ) + MLP_k          (los niveles; VACÍO: solo MLP)

    Δ = W − L (en unidades de p95) es lo que vale ganar la carga más allá del tramo: W es el valor de seguir después
    de ganar (en j) y L el de seguir después de perder (en i, con un intento menos y 0,25 h más). El valor de cotizar
    el nivel k es L + P_k·(p_k·d − c + W − L), así que el nivel óptimo es argmax_k P_k·(p_k·d − c + Δ); con Δ = 0
    arranca en la cotización miope. El MLP corrige lo que falte.

    W y L salen de la cabeza `delta` (2 salidas) y se aprenden por REGRESIÓN, como un crítico, no por gradiente de
    política (am_training: pérdida auxiliar sobre el valor realizado de la rama que ocurrió, ganar o perder). Como el
    competidor de cada carga es independiente del futuro, el valor de seguir dado que se ganó no depende del nivel
    cotizado: las muestras de cada rama son insesgadas aunque la política elija el nivel. Por eso la cabeza `delta`
    recibe sus entradas y entrega Δ sin gradiente hacia la política (detach): el gradiente de política no la mueve y
    la pérdida auxiliar no mueve el resto de la red.

    El embedding e_j ya trae, por la atención del encoder, el contexto de todo el grafo (cargas, aceptación,
    índice de mercado, continuación esperada desde j); h_t trae el momento del ciclo (tiempo, rechazos).
    """

    _INIT_SEED = 20261124

    def __init__(self, d_h: int, n_opciones: int):
        super().__init__()
        n_in = 3 * d_h + N_COT_FEATURES
        # RNG propio: crear la cabeza no consume el RNG global de torch, así que el resto del agente y el
        # crítico no dependen de ella en su inicialización.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._INIT_SEED + config.SEED - 42)
            self.net = nn.Sequential(
                nn.Linear(n_in, d_h),
                nn.ReLU(),
                nn.Linear(d_h, n_opciones),
            )
            self.delta = nn.Sequential(nn.Linear(n_in, d_h), nn.ReLU(), nn.Linear(d_h, 2))   # (W, L)
            nn.init.zeros_(self.delta[-1].weight)
            nn.init.zeros_(self.delta[-1].bias)
            self.log_tau = nn.Parameter(torch.tensor(float(np.log(10.0))))

    def continuacion(self, context: torch.Tensor, glimpse: torch.Tensor, e_j: torch.Tensor,
                     cot_j: torch.Tensor) -> torch.Tensor:
        """(batch, 2): W (seguir después de ganar) y L (después de perder), en unidades de p95. Con gradiente solo
        hacia la cabeza `delta` (la entrada va sin gradiente): es lo que entrena la pérdida auxiliar."""
        with _en_float32(context):
            x = torch.cat([t.float() for t in (context, glimpse, e_j, cot_j)], dim=-1)
            return self.delta(x.detach()).float()

    def forward(self, context: torch.Tensor, glimpse: torch.Tensor, e_j: torch.Tensor,
                cot_j: torch.Tensor) -> torch.Tensor:
        with _en_float32(context):
            x = torch.cat([t.float() for t in (context, glimpse, e_j, cot_j)], dim=-1)
            wl = self.delta(x.detach()).detach().float()
            delta = wl[:, :1] - wl[:, 1:]                                         # (batch, 1) Δ = W − L
            valor = cot_j[:, COT_V].float() + cot_j[:, COT_P].float() * delta     # (batch, K)
            logits = self.net(x).float()
            K = valor.shape[1]
            return torch.cat([logits[:, :K] + self.log_tau.exp() * valor, logits[:, K:]], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Decoder principal
# ─────────────────────────────────────────────────────────────────────────────

class AttentionDecoder(nn.Module):
    """
    Pointer decoder completo para el agente AM-Actor-Critic.

    Parámetros
    ----------
    d_h            : int   — dimensión del embedding (igual que AttentionEncoder).
    n_heads_glimpse: int   — cabezas para el glimpse (default 8).
    clip_C         : float — constante de clipping tanh (default 10.0).

    Uso en entrenamiento (PPO)
    --------------------------
    destino, opcion, log_prob, H_destino, H_precio = decoder.act_cotizacion(context, embeddings, mask, opciones, cot)

    Uso en evaluación (greedy)
    --------------------------
    destino, opcion = decoder.greedy_cotizacion(context, embeddings, mask, opciones, cot)

    Recálculo para actualización PPO
    ---------------------------------
    log_prob, H_destino, H_precio, (W, L), atasco = decoder.evaluate_cotizacion(context, embeddings, mask, opciones,
                                                                                cot, destino, opcion)
    """

    def __init__(
        self,
        d_h:             int,
        n_heads_glimpse: int   = 8,
        clip_C:          float = 10.0,
        n_opciones:      int   = N_NIVELES + 1,
    ):
        super().__init__()
        self.glimpse = GlimpseAttention(d_h, n_heads_glimpse)
        self.pointer = PointerAttention(d_h, clip_C)
        self.precio  = PriceHead(d_h, n_opciones)
        self.n_opciones = n_opciones
        # Diagnóstico del rollout (no entra al state_dict: los checkpoints no cambian). Ver _sanear y leer_diagnostico.
        self.register_buffer("_diag", torch.zeros(len(self.DIAG_CLAVES), dtype=torch.long), persistent=False)

    DIAG_CLAVES = ("destino_sin_validos", "precio_sin_validas", "destino_no_finito", "precio_no_finito",
                   "entrada_no_finita")

    def _sanear(self, logits: torch.Tensor, cual: str) -> torch.Tensor:
        """Logits (batch, n) listos para muestrear. Una fila con todo en -inf (cual = "destino" o "precio": no hay nada
        válido) o con algún NaN o +inf dejaría el softmax en NaN, y el multinomial abortaría con un assert de CUDA que
        es asíncrono: deja el contexto muerto y no dice dónde nació. Esas filas se cuentan (sin sincronizar la GPU) y
        pasan a logits iguales, así que el muestreo no aborta; el ciclo de entrenamiento lee el contador una vez por
        update (leer_diagnostico) y corta con un error de Python, sin usar lo muestreado. Las filas sanas no cambian."""
        l = logits.detach()
        vacia = torch.isneginf(l).all(dim=-1)
        mala = (torch.isnan(l) | torch.isposinf(l)).any(dim=-1)
        base = 0 if cual == "destino" else 1
        self._diag[base] += vacia.sum()
        self._diag[base + 2] += mala.sum()
        return torch.where((vacia | mala)[:, None], torch.zeros_like(logits), logits)

    def _contar_entradas(self, *tensores: torch.Tensor) -> None:
        """Cuenta las filas cuyo contexto, glimpse o embedding del destino ya llegan con NaN o infinito: dice si el
        problema nació antes del decoder (encoder, contexto) o dentro de él."""
        mala = None
        for t in tensores:
            m = ~torch.isfinite(t.detach()).reshape(t.shape[0], -1).all(dim=-1)
            mala = m if mala is None else (mala | m)
        self._diag[4] += mala.sum()

    def leer_diagnostico(self) -> dict:
        """Los contadores acumulados desde la última lectura (la reinicia). Una sincronización con la GPU."""
        v = self._diag.tolist()
        self._diag.zero_()
        return dict(zip(self.DIAG_CLAVES, v))

    # ── Auxiliares privados ───────────────────────────────────────────────────

    def _logits_y_glimpse(self, context, embeddings, mask) -> tuple:
        """(logits enmascarados (batch, N), glimpse h_t'). mask (batch, N) bool, True = inválido. El glimpse
        lo reusa la cabeza de precio."""
        logits, h_refined, _ = self._logits_glimpse_puntajes(context, embeddings, mask)
        return logits, h_refined

    def _logits_glimpse_puntajes(self, context, embeddings, mask) -> tuple:
        """_logits_y_glimpse más los puntajes del puntero antes del tanh (batch, N)."""
        h_refined = self.glimpse(context, embeddings, mask)    # (batch, d_h)
        puntajes  = self.pointer.puntajes(h_refined, embeddings)
        logits    = self.pointer.logits(puntajes)               # (batch, N)
        check_tensor("decoder raw logits", logits)
        logits    = logits.masked_fill(mask, float("-inf"))
        # Verify no NaN crept in at valid positions after masking (solo con CHECK_TENSORS: fuerza una sincronización)
        if CHECK_TENSORS and torch.isnan(logits[~mask]).any():
            raise RuntimeError("decoder masked logits: NaN at valid positions after masking")
        return logits, h_refined, puntajes

    @staticmethod
    def _categorica(logits: torch.Tensor, tag: str) -> Categorical:
        """Categorical sobre softmax(logits) (en float32 aunque los logits vengan en fp16/bf16 de la precisión mixta).

        Se construye con `logits=` (no con probs recortadas): las acciones enmascaradas (-inf) quedan con
        probabilidad EXACTAMENTE 0 y nunca se muestrean. No usar probs recortadas (clamp mínimo): una probabilidad
        residual dejaría salir de vez en cuando un destino inválido, cuya cabeza de precio
        queda con todas las opciones en -inf → softmax NaN → multinomial aborta con un
        device-side assert. La entropía no da NaN: Categorical reemplaza -inf por finfo.min antes de p·log p.

        Sin validate_args (salvo con CHECK_TENSORS): la validación de torch.distributions revisa el simplex al crear
        la distribución y el soporte en cada log_prob con un `if not valid.all()`, y cada uno obliga a la CPU a
        esperar a la GPU (cuatro esperas por forward)."""
        logits = logits.float()
        if CHECK_TENSORS:
            check_tensor(tag, F.softmax(logits, dim=-1))
        # Un lote vacío (todo el rollout en modo greedy: logits[:0]) no se puede validar: torch revienta al reordenar 0 filas.
        return Categorical(logits=logits, validate_args=CHECK_TENSORS and logits.shape[0] > 0)

    def _dist_precio(self, context, glimpse, embeddings, destinos, opciones, cot, contar: bool = False) -> Categorical:
        """Distribución de la opción de precio para el destino `destinos` (batch,), con la máscara
        opciones (batch, N, n_opciones) bool (True = válida) de ese destino."""
        B = embeddings.shape[0]
        filas = torch.arange(B, device=embeddings.device)
        validas = opciones[filas, destinos]                                   # (batch, n_opciones)
        if CHECK_TENSORS and (~validas).all(dim=-1).any():
            raise RuntimeError("cabeza de precio: destino sin opciones válidas")
        logits = self.precio(context, glimpse, embeddings[filas, destinos], cot[filas, destinos])  # (batch, n_opciones)
        check_tensor("price head raw logits", logits)
        logits = logits.masked_fill(~validas, float("-inf"))
        if contar:                          # solo en el rollout: en el update PPO (compilado) no se muta nada
            self._contar_entradas(context, glimpse, embeddings[filas, destinos])
            logits = self._sanear(logits, "precio")
        return self._categorica(logits, "price head probs")

    @staticmethod
    def _bool_mask(action_mask: torch.Tensor) -> torch.Tensor:
        """Convierte la máscara del entorno (True/1 = válido) a bool (True = inválido)."""
        return ~action_mask.bool()

    # ── API pública: acción (destino, opción de precio) ──────────────────────

    def _dist_destino(self, context, embeddings, action_mask, tag, contar: bool = False) -> tuple:
        mask = self._bool_mask(action_mask)
        logits, glimpse = self._logits_y_glimpse(context, embeddings, mask)
        if contar:
            self._contar_entradas(context, glimpse)
            logits = self._sanear(logits, "destino")
        return self._categorica(logits, tag), glimpse

    def act_cotizacion(
        self,
        context:     torch.Tensor,   # (batch, d_h)
        embeddings:  torch.Tensor,   # (batch, N, d_h)
        action_mask: torch.Tensor,   # (batch, N) int8: 1 = el destino tiene alguna opción válida
        opciones:    torch.Tensor,   # (batch, N, n_opciones) bool: True = opción válida
        cot:         torch.Tensor,   # (batch, N, N_COT_FEATURES): node_feats[..., COT_COLS]
    ):
        """Samplea (destino, opción). Retorna destino, opción, log π(j, o), entropía del destino y del precio."""
        dist_j, glimpse = self._dist_destino(context, embeddings, action_mask, "decoder softmax probs", contar=True)
        destino = dist_j.sample()
        dist_o = self._dist_precio(context, glimpse, embeddings, destino, opciones, cot, contar=True)
        opcion = dist_o.sample()
        return destino, opcion, dist_j.log_prob(destino) + dist_o.log_prob(opcion), dist_j.entropy(), dist_o.entropy()

    def act_mixto(self, context, embeddings, action_mask, opciones, cot, n_muestra: int) -> tuple:
        """Las primeras `n_muestra` filas samplean (igual que act_cotizacion) y el resto toma el argmax (igual que
        greedy_cotizacion), con un solo pase del glimpse, el puntero y la cabeza de precio. Lo usa el rollout de
        entrenamiento para correr el muestreado y el greedy del self-critical en el mismo batch.

        Retorna destino (batch,), opción (batch,) y, solo de las n_muestra filas muestreadas, log π(j, o),
        entropía del destino y del precio."""
        logits, glimpse = self._logits_y_glimpse(context, embeddings, self._bool_mask(action_mask))
        return self.muestrear_mixto(context, glimpse, embeddings, logits, opciones, cot, n_muestra)

    def muestrear_mixto(self, context, glimpse, embeddings, logits, opciones, cot, n_muestra: int) -> tuple:
        """La parte de act_mixto que va después de los logits enmascarados del destino y el glimpse
        (_logits_y_glimpse): muestreo / argmax del destino, cabeza de precio y muestreo / argmax de la opción. El rollout
        compilado (am_training._AceleradorRollout) calcula lo anterior en un grafo y llama a esto sin compilar."""
        m = int(n_muestra)
        self._contar_entradas(context, glimpse)
        logits = self._sanear(logits, "destino")
        dist_j = self._categorica(logits[:m], "decoder softmax probs")
        destino = torch.cat([dist_j.sample(), logits[m:].argmax(dim=-1)])
        filas = torch.arange(embeddings.shape[0], device=embeddings.device)
        validas = opciones[filas, destino]
        if CHECK_TENSORS and (~validas).all(dim=-1).any():
            raise RuntimeError("cabeza de precio: destino sin opciones válidas")
        logits_o = self.precio(context, glimpse, embeddings[filas, destino], cot[filas, destino])
        check_tensor("price head raw logits", logits_o)
        logits_o = logits_o.masked_fill(~validas, float("-inf"))
        self._contar_entradas(embeddings[filas, destino])
        logits_o = self._sanear(logits_o, "precio")
        dist_o = self._categorica(logits_o[:m], "price head probs")
        opcion = torch.cat([dist_o.sample(), logits_o[m:].argmax(dim=-1)])
        log_prob = dist_j.log_prob(destino[:m]) + dist_o.log_prob(opcion[:m])
        return destino, opcion, log_prob, dist_j.entropy(), dist_o.entropy()

    def greedy_cotizacion(self, context, embeddings, action_mask, opciones, cot) -> tuple:
        """Argmax del destino y, para ese destino, argmax de la opción de precio. Retorna (destino, opción)."""
        if CHECK_TENSORS and (action_mask.sum(dim=-1) == 0).any():
            raise RuntimeError("AttentionDecoder.greedy_cotizacion: zero valid actions in mask")
        logits, glimpse = self._logits_y_glimpse(context, embeddings, self._bool_mask(action_mask))
        destino = logits.argmax(dim=-1)
        return destino, self.greedy_precio(context, glimpse, embeddings, destino, opciones, cot)

    def greedy_precio(self, context, glimpse, embeddings, destino, opciones, cot) -> torch.Tensor:
        """Argmax de la opción de precio para un destino dado (lo usa también la comparación a ruta fija)."""
        B = embeddings.shape[0]
        filas = torch.arange(B, device=embeddings.device)
        logits = self.precio(context, glimpse, embeddings[filas, destino], cot[filas, destino])
        return logits.masked_fill(~opciones[filas, destino], float("-inf")).argmax(dim=-1)

    def evaluate_cotizacion(self, context, embeddings, action_mask, opciones, cot, destino, opcion) -> tuple:
        """Recalcula log π(j, o) y las dos entropías para un batch almacenado (actualización PPO), la continuación
        (W, L) de la cabeza de precio para el destino almacenado (batch, 2), para la pérdida auxiliar de Δ, y la
        penalización del puntero atrapado (batch,) (penalizacion_atasco)."""
        mask = self._bool_mask(action_mask)
        logits, glimpse, puntajes = self._logits_glimpse_puntajes(context, embeddings, mask)
        dist_j = self._categorica(logits, "decoder softmax probs (eval)")
        dist_o = self._dist_precio(context, glimpse, embeddings, destino, opciones, cot)
        filas = torch.arange(embeddings.shape[0], device=embeddings.device)
        wl = self.precio.continuacion(context, glimpse, embeddings[filas, destino], cot[filas, destino])
        atasco = penalizacion_atasco(puntajes, ~mask, config.PUNTERO_UMBRAL_ATASCO)
        return dist_j.log_prob(destino) + dist_o.log_prob(opcion), dist_j.entropy(), dist_o.entropy(), wl, atasco
