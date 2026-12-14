"""
tests/dp_exacto_mercado.py
==========================
Un mercado de juguete (3 nodos) donde la DP EXACTA con el estado del mercado dentro del estado sí es posible, para medir cuánto
pierde B3 con memoria frente al óptimo y comprobar que nunca lo supera.

Estado de mercado (128 = 2 · 2⁶): nivel de la red ∈ {0, 1} y presencia de cada una de las 6 lanes. La red persiste con `phi_red` (cadena
simétrica de dos estados: autocorrelación phi_red por día); cada lane usa la cadena medida (0,93 presente → presente, 0,17
ausente → presente), independiente de las demás. Una lane presente publica 2 cargas con la red en 1 y 1 con la red en 0, a una
tarifa fija por lane y nivel de red; el LTR es fijo. Cada día de mercado (14 h) el estado se renueva con `matriz_transicion()`. Las reglas del episodio (horizonte `horas` y rechazos
máximos por visita `rechazos`) son las de producción por defecto; el juguete puede reducirlas (menos franjas, menos pasos de la
DP) para que el plan de cada uno de los 128 estados × días de mercado se calcule en CPU en pocos minutos.

  · `valor_optimo`: el mejor valor posible, con el estado de mercado en el estado de la DP (la política ve el tablero de hoy y
    reacciona al del día siguiente). Es la misma recursión de la DP de B3 (intentos de cotización con el mismo tablero, retorno vacío,
    reposicionamiento) con el valor de continuación promediado con la transición del mercado.
  · `valor_de_b3`: el valor EXACTO (sin Monte Carlo del mercado) de la política de B3 con memoria: en cada llegada, el plan del día
    sale de `planes_de_episodios` con el pronóstico exacto de las marginales de la cadena; con ese plan decide (la regla de `PoliticaB3`:
    el destino y el nivel que alcanzan el mayor valor creído, empates por el índice menor) y su valor REAL se evalúa con la transición
    verdadera del mercado.
"""

import contextlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from baselines import plan_episodio as pe
from baselines.estado_mercado import EstadoMercado
from baselines.plan_episodio import PlanEstatico, _tableros_del_plan, planes_de_episodios
from baselines.pronostico_mercado import TablerosPronostico
from config import ACEPTACION_A0, ACEPTACION_B, ACEPTACION_GAMMA, COTIZACIONES_MAX_POR_NODO, MAX_DURATION
from baselines.plan_episodio import franjas_rechazo
from pricing import U_NIVELES_ARR
from problem_data import lane_reward
from routing_env import vacio_permitido

N = 3
LANES = [(i, j) for i in range(N) for j in range(N) if i != j]
FORMA_CUANTILES = np.array([0.80, 0.90, 1.00, 1.10, 1.22, 1.38])      # cuantiles de la lane / su mediana
TARIFA_BASE = np.array([3.0, 3.3, 3.6, 3.2, 3.5, 3.8])                  # USD/milla de la mediana de cada lane con la red en 0
DIST = np.array([[0.0, 280.0, 450.0], [290.0, 0.0, 520.0], [460.0, 510.0, 0.0]])
DIESEL = np.full((N, N), 4.0)


class MercadoJuguete:
    """Ver el docstring del módulo. `transicion` (128, 128) reemplaza a la de las cadenas (identidad, sin memoria…)."""

    M = 2 * 2 ** len(LANES)

    def __init__(self, phi_red=0.8, p11=0.93, p01=0.17, transicion=None, horas=MAX_DURATION, rechazos=COTIZACIONES_MAX_POR_NODO):
        self.N, self.K = N, 9
        self.horas, self.rechazos = horas, rechazos
        self.dias_mercado = int(horas // 14) + 1                    # = MARKET_DIAS_EPISODIO con estas reglas
        self.dist, self.diesel = DIST, DIESEL
        # Lo único que el plan lee del mercado: la aceptación con la creencia (a0, γ, b) y el LTR de referencia.
        self.market = SimpleNamespace(ltr_ref=1.0, a0_creida=ACEPTACION_A0, gamma_creida=ACEPTACION_GAMMA, b_creida=ACEPTACION_B)
        red = np.array([[(1 + phi_red) / 2, (1 - phi_red) / 2], [(1 - phi_red) / 2, (1 + phi_red) / 2]])
        lane = np.array([[1 - p01, p01], [1 - p11, p11]])
        P = red
        for _ in LANES:
            P = np.kron(P, lane)
        self._P = P if transicion is None else np.asarray(transicion, dtype=float)
        self._tab = [self._armar(s) for s in range(self.M)]
        self.tabs = {k: np.stack([t[k] for t in self._tab]).astype(np.float64) for k in ("A", "P", "Rk")}
        self.tabs["R0"] = self._tab[0]["R0"].astype(np.float64)

    # ── el estado ────────────────────────────────────────────────────────────
    @staticmethod
    def partes(s):
        """(red, presentes (6,) bool) del estado s = red · 64 + Σ presente_l · 2^l."""
        return s // 64, np.array([(s >> l) & 1 for l in range(len(LANES))], dtype=bool)

    def tablero(self, s) -> TablerosPronostico:
        red, pres = self.partes(s)
        loads = np.zeros((1, 1, N, N), dtype=np.int32)
        cuant = np.zeros((1, 1, N, N, 6), dtype=np.float32)
        for l, (i, j) in enumerate(LANES):
            loads[0, 0, i, j] = (1 + red) * pres[l]
            tarifa = TARIFA_BASE[l] * (1.15 if red else 0.85)               # la lane tiene precio aunque hoy no tenga cargas
            cuant[0, 0, i, j] = tarifa * FORMA_CUANTILES
        return TablerosPronostico(loads=loads, cuant=cuant, ltr=np.ones((1, 1, N)))

    def estado(self, s, dia) -> EstadoMercado:
        t = self.tablero(s)
        T = torch.as_tensor
        return EstadoMercado(cargas=T(t.loads[0].astype(np.int64)), p50=T(t.cuant[0, ..., 2].astype(np.float64)),
                             indice=torch.zeros(1, N, dtype=torch.float64), dow=torch.zeros(1, dtype=torch.long),
                             dia=T(np.array([dia])))

    def decodificar(self, estado, fila) -> int:
        """El estado de mercado que muestra el tablero de hoy (las cargas dan la presencia y la mediana de una lane, la red)."""
        cargas, p50 = np.asarray(estado.cargas[fila]), np.asarray(estado.p50[fila])        # tensores, o numpy (planes por lotes)
        i0, j0 = LANES[0]
        red = int(abs(p50[i0, j0] - TARIFA_BASE[0] * 1.15) < abs(p50[i0, j0] - TARIFA_BASE[0] * 0.85))
        return red * 64 + sum(int(cargas[i, j] > 0) << l for l, (i, j) in enumerate(LANES))

    def _armar(self, s) -> dict:
        """Los tableros del plan (`_tableros_del_plan`) del estado s sin las dimensiones de lag y sorteo: A (N, N), P (N, K), Rk (N, N, K), R0."""
        est = SimpleNamespace(device=torch.device("cpu"), u_niv=torch.as_tensor(U_NIVELES_ARR, dtype=torch.float64),
                              dist_t=torch.as_tensor(DIST)[..., None], diesel_t=torch.as_tensor(DIESEL)[..., None])
        A, P, Rk = _tableros_del_plan(est, self.market, self.tablero(s))
        return dict(A=A[0, :, 0, :].numpy(), P=P[0, :, 0, :].numpy(), Rk=Rk[0, :, :, 0, :].permute(1, 2, 0).numpy(),
                    R0=lane_reward(np.zeros_like(DIST), 0, DIST, DIESEL).astype(np.float32))

    # ── la cadena ────────────────────────────────────────────────────────────
    def matriz_transicion(self) -> np.ndarray:
        return self._P

    def potencias(self, kmax) -> list:
        """[P⁰, P¹, …, P^kmax]."""
        out = [np.eye(self.M)]
        for _ in range(kmax):
            out.append(out[-1] @ self._P)
        return out


class ModeloJuguete:
    """Pronóstico exacto del juguete: el mismo método `tableros` que `ModeloPronostico` (en numpy: el plan lo pasa al dispositivo), sin estimar nada. El rezago 0 es el
    tablero observado; el rezago l sortea S estados de las marginales exactas P^l[hoy, ·] (muestreo sistemático)."""

    def __init__(self, mj: MercadoJuguete):
        self.mj = mj
        self._potencias = mj.potencias(mj.dias_mercado)
        t = [mj.tablero(s) for s in range(mj.M)]
        self._loads = np.concatenate([x.loads[0] for x in t])        # (M, N, N)
        self._cuant = np.concatenate([x.cuant[0] for x in t])        # (M, N, N, 6)

    def firma(self) -> str:
        return "juguete"

    def tableros(self, estado, fila: int, n_lags: int, S: int, semilla: int, device=None) -> TablerosPronostico:
        mj = self.mj
        hoy = mj.decodificar(estado, fila)
        rng = np.random.default_rng(semilla)
        loads = np.zeros((n_lags, S, N, N), dtype=np.int32)
        cuant = np.zeros((n_lags, S, N, N, 6), dtype=np.float32)
        for l in range(n_lags):
            if l == 0:
                idx = np.full(S, hoy)
            else:
                u = (np.arange(S) + rng.random()) / S
                idx = np.minimum(np.searchsorted(np.cumsum(self._potencias[min(l, len(self._potencias) - 1)][hoy]), u), mj.M - 1)
            loads[l], cuant[l] = self._loads[idx], self._cuant[idx]
        return TablerosPronostico(loads=loads, cuant=cuant, ltr=np.ones((n_lags, S, N)))


# ═════════════════════════════════════════════════════════════════════════════
# La recursión exacta (óptimo y B3 comparten el código: el óptimo decide con el valor real)
# ═════════════════════════════════════════════════════════════════════════════

def _recursion(mj: MercadoJuguete, T, dt, casa, Vb=None) -> np.ndarray:
    """W[m, i, s] (M, N, Ns): valor de llegar al nodo i (≠ casa) en la franja s con el mercado en m, siguiendo la regla de decisión
    con el valor creído `Vb[q, m, j, s]` (q = día de la llegada, plan de ese día) y evaluando el resultado con la transición
    verdadera. Sin `Vb` el valor creído es el real: es la DP óptima."""
    f = np.floor(np.asarray(T, dtype=float) / dt + 1e-9).astype(int)
    smax = int(np.floor(mj.horas / dt + 1e-9))
    tau, C, M = franjas_rechazo(dt), mj.rechazos, mj.M
    rep = vacio_permitido(DIST)
    A, Pw, Rk, R0 = mj.tabs["A"], mj.tabs["P"], mj.tabs["Rk"], mj.tabs["R0"]
    PK = mj.potencias(int(smax * dt // 14) + 2)
    W = np.zeros((M, N, smax + 1))
    m_idx = np.arange(M)
    NEG = -1e18
    for s in range(smax, -1, -1):
        q = int((s * dt) // 14)
        for i in range(N):
            if i == casa:
                continue
            ss = [min(s + r * tau, smax) for r in range(C + 1)]

            def continuaciones(t):
                """(cont_creida (N, M), cont_real (N, M)): lo que sigue de llegar a j saliendo de i en la franja t (0 en casa)."""
                cb, cw = np.zeros((N, M)), np.zeros((N, M))
                for j in range(N):
                    if j in (i, casa):
                        continue
                    sj = min(t + f[i, j], smax)
                    cw[j] = PK[int((sj * dt) // 14) - q] @ W[:, j, sj]
                    cb[j] = cw[j] if Vb is None else Vb[q, :, j, sj]
                return cb, cw

            def vacios(t, cb, cw):
                """Valores (creído, real) de la jugada sin carga a cada destino j: (N, M); NEG si no se puede."""
                eb, ew = np.full((N, M), NEG), np.full((N, M), NEG)
                eb[casa], ew[casa] = R0[i, casa], R0[i, casa]
                for j in range(N):
                    if j not in (i, casa) and rep[i, j] and t + f[i, j] + f[j, casa] <= smax:
                        eb[j], ew[j] = R0[i, j] + cb[j], R0[i, j] + cw[j]
                return eb, ew

            cb, cw = continuaciones(ss[C])
            eb, ew = vacios(ss[C], cb, cw)
            a = eb.argmax(axis=0)
            Bb, Wr = eb[a, m_idx], ew[a, m_idx]
            for r in range(C - 1, -1, -1):
                t = ss[r]
                cb, cw = continuaciones(t)
                eb, ew = vacios(t, cb, cw)
                valido = np.zeros((N, M), dtype=bool)
                if t + tau + f[i, casa] <= smax:
                    for j in range(N):
                        if j == casa or (j != i and t + f[i, j] + f[j, casa] <= smax):
                            valido[j] = A[:, i, j] > r
                # (N, M, K): valor creído y real de cotizar j al nivel k, con el tablero real de cada m
                Pk = Pw[:, i, :][None]                                              # (1, M, K)
                rk = Rk[:, i, :, :].transpose(1, 0, 2)                              # (N, M, K)
                qb = np.where(valido[..., None], Pk * (rk + cb[..., None]) + (1 - Pk) * Bb[None, :, None], NEG)
                qw = Pk * (rk + cw[..., None]) + (1 - Pk) * Wr[None, :, None]
                kb = qb.argmax(axis=-1)                                             # (N, M)
                vcot = np.take_along_axis(qb, kb[..., None], axis=-1)[..., 0]
                val = np.maximum(vcot, eb)
                a = val.argmax(axis=0)
                cotiza = vcot[a, m_idx] >= eb[a, m_idx]
                real_cot = np.take_along_axis(qw, kb[..., None], axis=-1)[..., 0][a, m_idx]
                Bb = val[a, m_idx]
                Wr = np.where(cotiza, real_cot, ew[a, m_idx])
            W[:, i, s] = Wr
    return W


def valor_optimo(mj: MercadoJuguete, T, dt, casa=0) -> np.ndarray:
    """(M, N, Ns): la DP exacta con el estado del mercado dentro del estado, para la casa `casa` (la entrada del nodo casa es 0)."""
    return _recursion(mj, T, dt, casa)


@contextlib.contextmanager
def _reglas_del_juguete(mj):
    """Las reglas del episodio del juguete en el código de producción del plan (que las lee de módulos): horizonte, días de mercado
    y rechazos por visita. Con los valores por defecto del juguete no cambia nada."""
    with mock.patch.object(pe, "MAX_DURATION", mj.horas), mock.patch.object(pe, "MARKET_DIAS_EPISODIO", mj.dias_mercado), \
            mock.patch.object(pe, "COTIZACIONES_MAX_POR_NODO", mj.rechazos):
        yield


def valor_de_b3(mj: MercadoJuguete, T, dt, S, semilla, casa=0) -> np.ndarray:
    """(M, N, Ns): el valor exacto de la política de B3 con memoria (ver el docstring del módulo), con `S` sorteos por rezago en
    cada plan. Un plan por (estado de mercado de hoy, día desde la salida)."""
    modelo = ModeloJuguete(mj)
    with _reglas_del_juguete(mj):
        est = PlanEstatico(T, DIST, DIESEL, torch.device("cpu"), dt=dt)
        Vb = np.zeros((mj.dias_mercado, mj.M, N, est.Ns))
        for q0 in range(mj.dias_mercado):
            # Los M estados de hoy de este día, como un lote de M filas: la ruta de producción (planes por lotes).
            e = [mj.estado(m, q0) for m in range(mj.M)]
            estado = EstadoMercado(*(torch.cat([getattr(x, c) for x in e]) for c in ("cargas", "p50", "indice", "dow", "dia")))
            Vb[q0] = planes_de_episodios(modelo, est, mj.market, estado, range(mj.M), [casa] * mj.M, S, semilla).double().numpy()
    return _recursion(mj, T, dt, casa, Vb)
