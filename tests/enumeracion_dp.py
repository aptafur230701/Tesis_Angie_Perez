"""
tests/enumeracion_dp.py
=======================
La DP de B3 escrita con loops (la enumeración de `test_b3_tabla_dp_coincide_con_calculo_con_loops` de test_baselines.py, copiada
y parametrizada por los tableros `tab` y por la fila de tableros que lee cada día), para una sola casa. Es la referencia con
la que se prueba `plan_episodio.calcular_plan` y la DP exacta del juguete. No se importa nada de la DP vectorizada.

`tab` en numpy: A (L,N,S,N), D (L,N,S), Rk (L,Dmax,N,N,K), P (L,N,S,K), R0 (N,N). `dia_tab(q)`: fila de `tab` del día q desde la
salida.
"""

import numpy as np

from config import COTIZACIONES_MAX_POR_NODO, MAX_DURATION
from baselines.dp_relajada import franjas_rechazo
from routing_env import vacio_permitido


class EnumeracionDP:
    def __init__(self, tab, T, dist, dt, casa, dia_tab, horas=MAX_DURATION, rechazos=COTIZACIONES_MAX_POR_NODO):
        self.A, self.D, self.Rk, self.P, self.R0 = (np.asarray(tab[k]) for k in ("A", "D", "Rk", "P", "R0"))
        self.n = self.A.shape[1]
        self.S = self.A.shape[2]
        self.dt, self.h, self.dia_tab = dt, int(casa), dia_tab
        self.f = np.floor(np.asarray(T, dtype=float) / dt + 1e-9).astype(int)
        self.smax = int(np.floor(horas / dt + 1e-9))
        self.tau = franjas_rechazo(dt)
        self.C = rechazos
        self.rep = vacio_permitido(np.asarray(dist, dtype=float))
        self.niveles = range(self.Rk.shape[-1])
        self._memo = {}

    def _E(self, i, t):
        """La mejor jugada sin carga desde el intermedio i en la franja t: casa vacío o reposicionarse (≤ 300 mi)."""
        f, h, smax = self.f, self.h, self.smax
        e = float(self.R0[i, h])
        for j in range(self.n):
            if self.rep[i, j] and j not in (i, h) and t + f[i, j] + f[j, h] <= smax:
                e = max(e, float(self.R0[i, j]) + self.V(j, t + f[i, j]))
        return e

    def V(self, i, s):
        """Valor de llegar al intermedio i (i ≠ casa) en la franja s."""
        clave = (i, s)
        if clave in self._memo:
            return self._memo[clave]
        f, h, smax, tau, C, n = self.f, self.h, self.smax, self.tau, self.C, self.n
        dw = self.dia_tab(int((s * self.dt) // 14))
        ts = [min(s + r * tau, smax) for r in range(C + 1)]
        Es = [self._E(i, t) for t in ts]
        vals = []
        for m in range(self.S):
            d = self.D[dw, i, m]

            def valido(j, t, r):
                if self.A[dw, i, m, j] <= r:
                    return False
                if t + tau + f[i, h] > smax:                        # si se pierde, no alcanza a volver
                    return False
                if j == h:
                    return True
                return j != i and t + f[i, j] + f[j, h] <= smax

            def G(j, lvl, t):
                cont = 0.0 if j == h else self.V(j, t + f[i, j])
                return float(self.Rk[dw, d, i, j, lvl]) + cont

            def intento(j, t, respaldo):
                return max(self.P[dw, i, m, l] * G(j, l, t) + (1 - self.P[dw, i, m, l]) * respaldo for l in self.niveles)

            b = Es[C]
            for r in range(C - 1, -1, -1):
                b = max([Es[r]] + [intento(j, ts[r], b) for j in range(n) if valido(j, ts[r], r)])
            vals.append(b)
        self._memo[clave] = float(np.mean(vals))
        return self._memo[clave]
