"""
baselines/b2_b3_memoria.py
==========================
B2 y B3, las dos con memoria del mercado: cada una decide con un PLAN del episodio (`baselines/plan_episodio.py`), la recursión de la casa
del camión sobre los tableros que el pronóstico espera a partir del mercado publicado HOY (`ObsLote.mercado`: las cargas, la mediana de
precio y el índice de toda la red; lo mismo que lee el DRL). El plan se calcula al salir y se recalcula cada vez que el camión llega a un
nodo en un día de mercado nuevo, con el mercado que ya se ve ese día; dentro de un día (los rechazos de una visita, los viajes que no
cruzan la medianoche) no cambia.

  · B2, reoptimización determinista con valores esperados (CFA): elige la jugada que maximiza el valor inmediato real de la fila
    observada más la mejor continuación del plan, que usa el valor esperado de cada arco futuro (`plan_episodio.valores_esperados`), y
    ejecuta solo el primer arco. Cotiza con la regla fija de los baselines.
  · B3, programación dinámica (ADP): un paso sobre el plan de la DP con los intentos de cotización, que sí ve la distribución de los
    tableros futuros. Decide destino y precio a la vez.

Ni B2 ni B3 ven nada que el DRL no vea: ni el competidor, ni los tableros de días que todavía no han llegado. De los días siguientes solo
saben lo que el pronóstico (estimado del banco de entrenamiento) dice a partir del tablero de hoy; las dos leen el MISMO pronóstico (la
semilla de un plan es la misma para las dos).
"""

import hashlib

import torch

import config
from config import (
    COTIZACION_HORAS, COTIZACIONES_MAX_POR_NODO, MARKET_DIAS_EPISODIO, MAX_DURATION, PENALIZACION_USD, REGLA_PRECIO_BASELINES, UBDP_DT_HORAS,
)
from baselines.plan_episodio import PlanEstatico, cache_de, planes_de_episodios
from baselines.politicas import ObsLote, _argmax_primero, _ConEstatico, _Estatico, _P, _VACIO, cotizar_regla, valor_inmediato
from pricing import N_NIVELES, lane_reward_t

_VERSION = "b2-b3-memoria-v1"    # cambia si cambia lo que calcula un plan: invalida los cachés de evaluación
_C = COTIZACIONES_MAX_POR_NODO
_INF = float("inf")


class _ConPlan(_ConEstatico):
    """Lo común de B2 y B3: un plan `V[nodo, franja]` por episodio del lote (una fila de `planes` por fila de la observación), que se
    replanifica cuando hace falta.

    `modelo` es el `ModeloPronostico` del banco de entrenamiento; `S` los sorteos de cada día de mercado del plan (UBDP_S) y `semilla` la
    base de los sorteos (UBDP_SEED; cada plan se siembra además con el día, la casa y las cargas de hoy: el mismo estado da el mismo plan
    en cualquier fila o tamaño de lote). `tiempo_prep` son los segundos que tardó en estar listo el pronóstico (se informan aparte de la evaluación).

    Una fila se replanifica si está activa y es su primera decisión (`tiempo == 0`), cambió el día de mercado desde su último plan o
    cambió su casa. El estado se reinicia si cambia el tamaño del lote."""
    usa_mercado = True
    tipo = None                # "b2" | "b3": qué plan calcula `planes_de_episodios`
    tablero_medio = False      # True: el plan se calcula sobre el tablero medio del pronóstico (solo la variante de diagnóstico de B3)

    def __init__(self, market, time_matrix, distance_arr, diesel_arr, modelo, S: int = None, semilla: int = None, tiempo_prep: float = 0.0):
        self._T_np, self._dist_np, self._diesel_np = time_matrix, distance_arr, diesel_arr
        self.market, self.modelo, self.tiempo_prep = market, modelo, float(tiempo_prep)
        self.S = int(config.UBDP_S if S is None else S)
        self.semilla = int(config.UBDP_SEED if semilla is None else semilla)
        self._plan_est = None
        self._cache = cache_de(modelo)       # los planes ya resueltos, compartidos con las demás políticas del mismo pronóstico
        self.planes = self.q_plan = self.casa_plan = None

    def firma_memoria(self) -> str:
        """Huella de lo que determina los planes de B2 y B3 (para el caché de evaluación): el pronóstico (su firma es la del banco), los
        sorteos y el horizonte."""
        return hashlib.sha1(repr((_VERSION, self.modelo.firma(), self.S, self.semilla, MARKET_DIAS_EPISODIO, UBDP_DT_HORAS)).encode()).hexdigest()

    # ── Plan ─────────────────────────────────────────────────────────────────

    def _estatico_del_plan(self, device) -> PlanEstatico:
        if self._plan_est is None or self._plan_est.device != torch.device(device):
            self._plan_est = PlanEstatico(self._T_np, self._dist_np, self._diesel_np, device)
        return self._plan_est

    def _planificar(self, obs: ObsLote, activo) -> None:
        """Deja en `planes` el plan vigente de cada fila activa: calcula el de las filas que lo necesitan."""
        if obs.mercado is None:
            raise ValueError(f"{self.nombre} necesita el estado del mercado de hoy: ObsLote.del_entorno(env, masks, con_mercado=True)")
        est = self._est(obs.nodo.device)
        pe, B = self._estatico_del_plan(est.device), obs.B
        if self.planes is None or self.planes.shape[0] != B or self.planes.device != est.device:
            self.planes = torch.zeros((B, est.N, pe.Ns), dtype=torch.float32, device=est.device)
            self.q_plan = torch.full((B,), -1, dtype=torch.long, device=est.device)
            self.casa_plan = torch.full((B,), -1, dtype=torch.long, device=est.device)
        activas = torch.ones(B, dtype=torch.bool, device=est.device) if activo is None else activo.bool()
        dia = obs.mercado.dia.long()
        nuevas = activas & ((obs.tiempo <= 0) | (dia != self.q_plan) | (obs.casa != self.casa_plan))
        idx = torch.nonzero(nuevas).flatten()
        if idx.numel() == 0:
            return
        # Todos los planes de este paso juntos: el pronóstico y la recursión corren en la GPU, por lotes. Los que otra política (o una
        # corrida anterior) ya resolvió con el mismo tablero, casa, día y creencia salen del caché y no se recalculan.
        self.planes[idx] = planes_de_episodios(self.modelo, pe, self.market, obs.mercado, idx.tolist(), obs.casa[idx].tolist(),
                                               self.S, self.semilla, tipo=self.tipo, medio=self.tablero_medio,
                                               cache=self._cache).to(est.device)
        self.q_plan[idx], self.casa_plan[idx] = dia[idx], obs.casa[idx]

    def _V(self, obs: ObsLote, est: _Estatico, s: torch.Tensor) -> torch.Tensor:
        """(B, N) float64: V(j, s) del plan de cada fila, para las franjas s (B, N) de llegada a cada destino j."""
        return self.planes[obs.filas[:, None], est.jj[None, :], s].double()

    def decidir(self, obs: ObsLote, activo=None) -> tuple:
        self._planificar(obs, activo)
        return self._decidir(obs)


class PoliticaB2(_ConPlan):
    """B2, reoptimización determinista con valores esperados (CFA).

    En cada nodo elige la jugada que maximiza el valor inmediato real de la fila observada (`valor_inmediato`, con el cierre del ciclo)
    más la mejor continuación del plan, y ejecuta solo el primer arco. El plan es la recursión determinista de la casa del camión con el
    valor esperado de cada arco futuro según el pronóstico del mercado de hoy (`plan_episodio.calcular_planes_b2`): el camión puede volver
    a pasar por un nodo, así que el futuro es V[nodo, franja]: en cada nodo futuro se puede cerrar el ciclo o seguir a otro nodo con tiempo
    de volver a casa. Las franjas son de UBDP_DT_HORAS y los tiempos de viaje se redondean hacia abajo. La profundidad solo la acota
    MAX_DURATION. Precio con la regla fija (`cotizar_regla`).
    """
    nombre = "B2"
    regla = REGLA_PRECIO_BASELINES
    tipo = "b2"

    def _decidir(self, obs: ObsLote) -> tuple:
        est = self._est(obs.nodo.device)
        b, i, h, t = obs.filas, obs.nodo, obs.casa, obs.tiempo
        r = valor_inmediato(obs, est, cierre=True)                              # (B, N)
        # Ir a j ∉ {i, h}: r_j + V(j, franja de llegada). Cerrar en casa: r_h.
        s_a = torch.floor((t[:, None] + est.T[i]) / est.dt + 1e-9).long().clamp(max=est.smax)   # (B, N)
        v = torch.where(est.jj[None, :] == h[:, None], r, r + self._V(obs, est, s_a))
        v[b, i] = -_INF                                                        # j = i nunca es una jugada
        a = _argmax_primero(v, obs.mascara)
        return a, cotizar_regla(obs, a, est, self.regla)


class PoliticaB3(_ConPlan):
    """B3, programación dinámica con los intentos de cotización: un paso sobre el plan de la DP (`plan_episodio.calcular_planes_b3`).

    Con el tablero observado del nodo i (precios por nivel, aceptación creída (a, b), cargas) y
    G_jk(t) = r_jk + V(j, t + τ_ij) (V(casa) = 0), P_k = σ(a − b·logit(u_k)) y t_r = t + r · COTIZACION_HORAS:

        B_r = max( E(t_r), max_j max_k [ P_k G_jk(t_r) + (1 − P_k) B_{r+1} ] )    (lanes con más de r cargas)
        E(t) = max_j e_j(t): la mejor jugada sin carga
        e_j(t) = R0_ij + V(j, t + τ_ij)                       (vacío a j: casa o reposicionamiento)

    r cuenta los rechazos futuros, hasta los que quedan en la visita. Elige la jugada (j, k) que alcanza B_0: destino
    y precio salen del mismo máximo (VACÍO si gana e_j). Empates por el índice menor.
    """
    nombre = "B3"
    tipo = "b3"
    rondas = _C            # cotizaciones que el plan de HOY cuenta en la visita (las variantes de diagnóstico la acortan)

    def _continuacion(self, obs: ObsLote, est: _Estatico, t_r: torch.Tensor) -> torch.Tensor:
        """(B, N) V(j, t_r + τ_ij): lo que vale llegar a cada destino j según el plan; 0 para casa."""
        c = self._V(obs, est, est.franja(t_r[:, None] + est.T[obs.nodo]))
        return torch.where(est.jj[None, :] == obs.casa[:, None], torch.zeros_like(c), c)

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

        quedan = _C - obs.n_rech
        R = min(_C, int(self.rondas))
        B_ = torch.full((obs.B,), -_INF, dtype=torch.float64, device=est.device)
        for r in range(R, -1, -1):
            t_r = t + r * COTIZACION_HORAS
            c_r = self._continuacion(obs, est, t_r)
            e1 = torch.where(vacia, r0 + c_r, torch.full_like(c_r, -_INF))
            # Como la máscara del entorno: lejos de casa se cotiza solo si, al perder, todavía se puede volver.
            a_tiempo = (i == h) | (t_r + COTIZACION_HORAS + est.T[i, h] <= MAX_DURATION)
            permitido = cotiza & a_tiempo[:, None] & (obs.intentos > r) & (r < quedan)[:, None] & ~es_i & (r < R)
            Q = torch.where(permitido[..., None], P * (r_k + c_r[..., None]) + (1.0 - P) * B_[:, None, None],
                            torch.full_like(r_k, -_INF))
            v_cot = Q.amax(dim=-1)
            Bn = torch.where(obs.mascara, torch.maximum(v_cot, e1), torch.full_like(e1, -_INF)).amax(dim=1)
            Bn = torch.where(torch.isfinite(Bn), Bn, torch.full_like(Bn, PENALIZACION_USD))   # sin respaldo: falla
            B_ = torch.where(r <= quedan, Bn, B_)
        return v_cot, e1, Q

    def _decidir(self, obs: ObsLote) -> tuple:
        est = self._est(obs.nodo.device)
        v_cot, e1, Q = self._resolver(obs, est)
        a = _argmax_primero(torch.maximum(v_cot, e1), obs.mascara)
        b = obs.filas
        o = torch.where(v_cot[b, a] >= e1[b, a], Q[b, a].argmax(dim=-1), torch.full_like(a, _VACIO))
        return a, o

    def _opcion_y_valores_en(self, obs: ObsLote, j: torch.Tensor, activo=None) -> tuple:
        """(o, valores, v_estado) para un destino j fijado desde afuera: la opción `o` de `precio_en` (B,), el valor que el plan da a cada
        opción de j, `valores` (B, K+1) float64 (los K niveles y VACÍO; −inf si el plan no la permite), y `v_estado` (B,) float64, lo que
        el plan vale en este estado con la mejor jugada hacia cualquier destino (B_0: el resto del ciclo, incluida la cotización de ahora;
        PENALIZACION_USD si no ve ninguna jugada)."""
        self._planificar(obs, activo)
        est = self._est(obs.nodo.device)
        v_cot, e1, Q = self._resolver(obs, est)
        b, j = obs.filas, j.long()
        vc, ve = v_cot[b, j], e1[b, j]
        o = torch.where(vc >= ve, Q[b, j].argmax(dim=-1), torch.full_like(j, _VACIO))
        sin_jugada = ~torch.isfinite(torch.maximum(vc, ve))
        o = torch.where(sin_jugada, cotizar_regla(obs, j, est, "miope"), o)
        v_estado = torch.where(obs.mascara, torch.maximum(v_cot, e1), torch.full_like(e1, -_INF)).amax(dim=1)
        v_estado = torch.where(torch.isfinite(v_estado), v_estado, torch.full_like(v_estado, PENALIZACION_USD))
        return o, torch.cat([Q[b, j], ve[:, None]], dim=-1), v_estado

    def precio_en(self, obs: ObsLote, j: torch.Tensor, activo=None) -> torch.Tensor:
        """Opción de B3 para un destino FIJADO desde afuera (comparación "rutas del DRL + precio del plan"; `activo` es para planificar
        únicamente las filas que siguen en curso): con el mismo máximo de `decidir` pero restringido a j. El valor de lo que pasa
        después de un rechazo (B_1) sigue siendo libre: se puede cambiar de destino. El nivel de precio que maximiza el valor, o VACÍO si
        gana la jugada sin carga (la regla miope si el plan no ve ninguna jugada en j)."""
        return self._opcion_y_valores_en(obs, j, activo)[0]

    def precio_y_perdida_en(self, obs: ObsLote, j: torch.Tensor, o_ref: torch.Tensor, activo=None) -> tuple:
        """(o, perdida, v_estado) en el destino j: `o` es la opción del plan (`precio_en`), `perdida` (B,) float64 los USD que el plan cree
        perder por tomar la opción `o_ref` (la del DRL) en vez de `o`: valor de la mejor opción − valor de `o_ref`, ambos según el plan
        (con la aceptación creída; incluye lo que vale lo que viene después), y `v_estado` (B,) lo que el plan vale en este estado
        (`_opcion_y_valores_en`). NaN en la pérdida si el plan no permite `o_ref`. No cambia nada del episodio."""
        o, valores, v_estado = self._opcion_y_valores_en(obs, j, activo)
        mejor = valores.amax(dim=-1)
        ref = valores.gather(1, o_ref.long()[:, None])[:, 0]
        perdida = torch.where(torch.isfinite(ref) & torch.isfinite(mejor), mejor - ref, torch.full_like(ref, float("nan")))
        return o, perdida, v_estado


# ═════════════════════════════════════════════════════════════════════════════
# Variantes de diagnóstico de B3
# ═════════════════════════════════════════════════════════════════════════════
# Cada una quita (o cambia) UNA pieza de B3 para medir cuánto aporta: comparadas con B3, con B2 y con el DRL dicen de dónde sale la
# diferencia. Corren con los mismos escenarios y el mismo pronóstico que B3; no son métodos de comparación (la evaluación las
# reporta aparte).

class PoliticaB3UnaCot(PoliticaB3):
    """B3-1cot: B3 que valora cada cotización como si fuera la última de la visita: si la pierden, el plan de hoy supone que se
    sale vacío (no cuenta el valor de volver a cotizar). El futuro (V) sí es el del plan completo. Mide el valor del reintento en el
    precio de hoy; al reintentar de verdad, cada rechazo vuelve a decidir con este mismo criterio."""
    nombre = "B3-1cot"
    rondas = 1


class PoliticaB3TableroMedio(PoliticaB3):
    """B3-tablero-medio: B3 cuyo futuro (V) se planea sobre el tablero MEDIO del pronóstico y no sobre sus S sorteos. La aceptación y
    los reintentos siguen siendo estocásticos; lo que se quita es el promedio sobre escenarios del mercado futuro (con las cargas
    redondeadas, ver `plan_episodio._tablero_medio`). Frente a B3 mide cuánto del margen viene de valorar el futuro sobre muchos
    escenarios; el tablero de hoy y las cotizaciones de hoy son los observados, igual que en B3."""
    nombre = "B3-tablero-medio"
    tablero_medio = True

    def firma_memoria(self) -> str:
        return hashlib.sha1((super().firma_memoria() + "|tablero-medio").encode()).hexdigest()


class _MercadoMundo:
    """Vista del mercado cuya creencia sobre la aceptación es la del MUNDO. Solo para B3-mundo."""

    def __init__(self, market):
        self._m = market

    def __getattr__(self, nombre):
        return getattr(self._m, nombre)

    a0_creida = property(lambda s: s._m.a0)
    b_creida = property(lambda s: s._m.b)
    gamma_creida = property(lambda s: s._m.gamma)


class PoliticaB3Mundo(PoliticaB3):
    """B3-mundo: B3 que planifica con la aceptación VERDADERA (a0, b, γ del mundo) aunque la corrida use una creencia imperfecta.
    Es una referencia, no un método aplicable: la evaluación le pasa la ubicación y la pendiente del mundo (`PoliticaBaselineMundo`).
    Frente a B3 mide lo que cuesta la creencia imperfecta; con CREENCIA=mundo coincide con B3."""
    nombre = "B3-mundo"

    def __init__(self, market, *args, **kwargs):
        super().__init__(_MercadoMundo(market), *args, **kwargs)


VARIANTES_B3 = (PoliticaB3UnaCot, PoliticaB3TableroMedio, PoliticaB3Mundo)
