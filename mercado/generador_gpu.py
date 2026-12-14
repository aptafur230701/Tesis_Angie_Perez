"""
mercado/generador_gpu.py
========================
El generador de mercado de analisis_mercado/codigo/generador_mercado.py (el calibrado y validado con las métricas de fidelidad) escrito en
torch: simula bloques de escenarios en el dispositivo (la GPU) y los entrega en el formato del banco del DRL, sin pandas ni procesos.

Qué es lo mismo: los parámetros (se leen del `GeneradorMercado` ya calibrado, con su configuración "alterna" si se pide) y el modelo:
    log(cargas), log(tarifa q2) de la lane = nivel + patrón semanal + sd_origen·z_origen[hub] + sd_destino·z_destino[hub] + sd_propia·AR(1)
    (z de hub: AR(1) por región con correlación entre hubs; cambio de nivel del episodio; memoria propia sorteada por episodio)
    presencia de la lane: cadena de Markov de dos estados con efecto del día de la semana; cargas = max(1, round(exp(·)))
    forma de la tarifa: min, q1, q3, p90, max y media como cociente de q2 (nivel + b·residuo de q2 + AR(1) correlacionado), ordenados
    LTR de cada hub: nivel del hub + ruido independiente
y del escenario del DRL (analisis_mercado/codigo/escenarios_drl.py): cuantiles [min, q1, q2, q3, p90, max], donde una lane-día no tiene
cargas el de su día más cercano con cargas del bloque (0 si no tuvo ninguna), y el índice de mercado de cada hub (promedio sobre sus lanes
salientes de tarifa media − media de la lane en la simulación de referencia, menos el promedio de los nodos).

Qué cambia (el resultado es el mismo en distribución, no en valores): los números aleatorios son los de torch (un `torch.Generator` por
escenario, sembrado con su semilla: un escenario no depende de los que se simulan con él, salvo el redondeo de la multiplicación de matrices en CUDA), y los procesos AR(1) arrancan estacionarios
sin los 20 días de calentamiento (no cambian nada: el primer valor ya es estacionario); solo la cadena de presencia los usa. Los sorteos
del episodio (día de la semana de salida, día de salida, memoria propia y nivel) salen del mismo generador de numpy con las mismas semillas
que antes, y son iguales en los dos regímenes (se comparan por pares). Con otro dispositivo (CPU o CUDA) los números son otros.

  g = GeneradorGPU("entrenamiento", device)
  e = g.escenarios([1, 2, 3])      # loads (B, 30, N, N) int32, cuant (B, 30, N, N, 6) f32, ltr y indice (B, 30, N) f64, dow (B, 30), dia0 (B,)
"""
import os
import sys

import numpy as np
import torch

import config
from memoria_gpu import memoria_libre
from problem_data import orden_hubs

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAS = 30                           # días de un escenario
CALENTAMIENTO = 20                  # días de calentamiento de la cadena de presencia
REFERENCIA = 90_001                 # semilla de la simulación de referencia del índice
DIAS_REFERENCIA = 78
DOW_REFERENCIA = 1                  # 2026-09-01, el inicio de la simulación de referencia, es martes
_SEMILLA_EPISODIO = 20261210        # sorteos del episodio (los mismos que escenarios_drl.py)
_SEMILLA_RUIDO = 20261211           # números aleatorios del escenario en el dispositivo


def _generador_numpy(regimen: str):
    """`GeneradorMercado` de analisis_mercado/ (la fuente de los parámetros) en el régimen pedido."""
    ruta = os.path.join(RAIZ, "analisis_mercado", "codigo")
    if ruta not in sys.path:
        sys.path.insert(0, ruta)
    from generador_mercado import GeneradorMercado
    g = GeneradorMercado()
    if regimen == "alterna":
        from regimen_sep_oct import aplicar
        aplicar(g)
    return g


class _Parametros:
    """Los parámetros de un `GeneradorMercado` como tensores del dispositivo (float32; el LTR de los hubs en float64)."""

    def __init__(self, g, dev):
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self.hubs, self.nh, self.nl = np.asarray(g.hubs), len(g.hubs), len(g.lane)
        self.origen, self.destino = np.asarray(g.origin), np.asarray(g.destination)          # hub_id de cada lane
        self.oi, self.di = t(g.oi, torch.long), t(g.di, torch.long)
        ks = ("cargas", "tarifa")
        self.phi_hub = {"cargas": t(g.phi_c_hub), "tarifa": t(g.phi_t_hub)}
        self.L_hub = {k: t(g.L[k]) for k in ks}
        self.mu = {"cargas": t(g.mu_c), "tarifa": t(g.mu_t)}
        self.patron = {"cargas": t(g.s_c), "tarifa": t(g.s_t)}                                # (7,): por día de la semana
        self.sd = {k: {n: t(v) for n, v in g.sd[k].items()} for k in ks}
        self.phi_propia = {k: tuple(float(x) for x in g.phi_propia[k]) for k in ks}
        self.cambio_nivel = {k: tuple(float(x) for x in g.cambio_nivel[k]) for k in ks}
        self.p_pres, self.lg_a, self.lg_b, self.delta_dow = t(g.p_pres), t(g.lg_a), t(g.lg_b), t(g.delta_dow)
        f = g.forma
        self.col = {c: j for j, c in enumerate(f["k"])}                                       # columnas de la forma: min, q1, q3, p90, max, media
        self.f_m, self.f_b, self.f_phi, self.f_sd, self.f_Lc = t(f["m"]), t(f["b"]), t(f["phi"]), t(f["sd"]), t(f["Lc"])
        self.mu_ltr, self.sd_ltr = t(g.mu_ltr, torch.float64), t(g.sd_ltr, torch.float64)


def _ar(phi: torch.Tensor, innov: torch.Tensor) -> torch.Tensor:
    """AR(1) estacionario de varianza 1 sobre la dimensión 1 de `innov` (B, T, ...), EN EL SITIO: z_t = phi·z_{t−1} + sqrt(1 − phi²)·e_t.
    `phi` se transmite contra innov[:, t]."""
    s = torch.sqrt(1.0 - phi * phi)
    for t in range(1, innov.shape[1]):
        innov[:, t].mul_(s).add_(phi * innov[:, t - 1])
    return innov


class GeneradorGPU:
    """Ver el módulo. `nodos`: los hub_id de los nodos de los escenarios, en su orden (por defecto, los 194 de `orden_hubs()`)."""

    def __init__(self, regimen: str, device=None, nodos=None):
        if regimen not in ("entrenamiento", "alterna"):
            raise ValueError("regimen debe ser 'entrenamiento' o 'alterna'")
        self.regimen, self.device = regimen, torch.device(config.DEVICE if device is None else device)
        self.nodos = np.asarray(orden_hubs() if nodos is None else nodos, dtype=np.int64)
        base = _generador_numpy("entrenamiento")
        p_base = _Parametros(base, self.device)
        self.p = p_base if regimen == "entrenamiento" else _Parametros(_generador_numpy(regimen), self.device)
        faltan = [h for h in self.nodos if h not in set(int(x) for x in p_base.hubs)]
        if faltan:
            raise ValueError(f"hubs que no están en el generador: {faltan}")
        N, dev = len(self.nodos), self.device
        pos = np.full(int(max(p_base.hubs)) + 1, -1, dtype=np.int64)
        pos[self.nodos] = np.arange(N)
        i, j = pos[self.p.origen], pos[self.p.destino]
        ok = (i >= 0) & (j >= 0) & (i != j)
        self._lane = torch.as_tensor(np.flatnonzero(ok), device=dev)                           # lanes con los dos extremos en los nodos, i ≠ j
        self._flat = torch.as_tensor(i[ok] * N + j[ok], device=dev)                            # su posición en la matriz (N, N) aplanada
        self._hub_de_nodo = torch.as_tensor(np.searchsorted(p_base.hubs, self.nodos), device=dev)
        self._referencia(p_base)

    # ── Simulación de bloques de escenarios ──────────────────────────────────────────────────────────────

    def _simular(self, p: _Parametros, semillas, dias: int, calentamiento: int, episodio: dict) -> dict:
        """Lane-día de `len(semillas)` escenarios (B) de `dias` días, todos los lanes del universo.
        episodio: dow0 (B,), u_tarifa, u_cargas, u_nivel_volumen, u_nivel_tarifa (B,) numpy. Devuelve tensores (B, dias, NL):
        presente (bool), cargas, q2, cuant (…, 6) [min, q1, q2, q3, p90, max], media; y ltr (B, dias, nh) f64 y dow (B, dias)."""
        dev, B, NL, nh = self.device, len(semillas), p.nl, p.nh
        gens = []
        for s in semillas:
            g = torch.Generator(device=dev)
            g.manual_seed(int(np.random.SeedSequence([int(s), _SEMILLA_RUIDO]).generate_state(1, dtype=np.uint64)[0]))
            gens.append(g)

        def normal(*forma):
            out = torch.empty((B,) + forma, device=dev)
            for b, g in enumerate(gens):
                out[b].normal_(generator=g)
            return out

        def uniforme(*forma):
            out = torch.empty((B,) + forma, device=dev)
            for b, g in enumerate(gens):
                out[b].uniform_(generator=g)
            return out

        T = dias + calentamiento
        dow0 = torch.as_tensor(episodio["dow0"], dtype=torch.long, device=dev)[:, None]
        dow = (dow0 + torch.arange(-calentamiento, dias, device=dev)[None, :]) % 7                    # (B, T): los días de calentamiento primero
        dow_r = dow[:, calentamiento:]
        u = {k: torch.as_tensor(episodio[v], dtype=torch.float32, device=dev) for k, v in
             (("tarifa", "u_tarifa"), ("cargas", "u_cargas"))}
        lat = {}
        for k in ("cargas", "tarifa"):
            bajo, alto = p.phi_propia[k]
            phi_own = (bajo + u[k] * (alto - bajo))[:, None]                                          # (B, 1)
            zo = _ar(p.phi_hub[k], normal(dias, nh) @ p.L_hub[k].T)                                   # (B, D, nh)
            zd = _ar(p.phi_hub[k], normal(dias, nh) @ p.L_hub[k].T)
            own = _ar(phi_own, normal(dias, NL))
            sd = p.sd[k]
            x = p.mu[k] + p.patron[k][dow_r][:, :, None] + sd["origen"] * zo[:, :, p.oi]
            x += sd["destino"] * zd[:, :, p.di]
            x += sd["propia"] * own
            c0, c1 = p.cambio_nivel[k]
            un = torch.as_tensor(episodio["u_nivel_volumen" if k == "cargas" else "u_nivel_tarifa"], dtype=torch.float32, device=dev)
            x += (c0 + un * (c1 - c0))[:, None, None]
            lat[k] = x
            del zo, zd, own
        # Presencia: cadena de dos estados por lane (los días de calentamiento llevan la cadena a su estado estacionario).
        up = uniforme(T, NL)
        pres = torch.empty((B, T, NL), dtype=torch.bool, device=dev)
        pres[:, 0] = up[:, 0] < p.p_pres
        for t in range(1, T):
            d = p.delta_dow[dow[:, t]][:, None]
            prob = torch.where(pres[:, t - 1], torch.sigmoid(p.lg_a + d), torch.sigmoid(p.lg_b + d))
            pres[:, t] = up[:, t] < prob
        pres = pres[:, calentamiento:]
        del up
        cargas = torch.exp(lat["cargas"]).round().clamp_min(1.0)
        q2 = torch.exp(lat["tarifa"])
        # Forma de la tarifa: d_k = log(q_k / q2) = nivel de la lane + b_k · residuo de q2 + escala · AR(1) correlacionado.
        xi = normal(dias, NL, len(p.col)) @ p.f_Lc.T
        d = p.f_m + p.f_b * (lat["tarifa"] - p.mu["tarifa"])[..., None] + p.f_sd * _ar(p.f_phi, xi)
        del xi, lat
        qs = q2[..., None] * torch.exp(d)                                                             # columnas de `p.col`
        del d
        c = p.col
        q1 = torch.minimum(qs[..., c["q1"]], q2)
        q3 = torch.maximum(qs[..., c["q3"]], q2)
        mn = torch.minimum(qs[..., c["min"]], q1)
        p90 = torch.maximum(qs[..., c["p90"]], q3)
        mx = torch.maximum(qs[..., c["max"]], p90)
        cuant = torch.stack([mn, q1, q2, q3, p90, mx], dim=-1)
        ltr = torch.exp(p.mu_ltr + p.sd_ltr * torch.stack([torch.randn((dias, nh), generator=g, device=dev, dtype=torch.float64) for g in gens]))
        return dict(presente=pres, cargas=cargas, q2=q2, cuant=cuant, media=qs[..., c["mean"]], ltr=ltr, dow=dow_r)

    def _referencia(self, p_base: _Parametros) -> None:
        """Media de la tarifa media de cada lane y universo de lanes, de una simulación de 78 días del régimen de entrenamiento en el escenario
        típico (memoria propia y nivel en el centro de su rango)."""
        N = len(self.nodos)
        tipico = dict(dow0=[DOW_REFERENCIA], u_tarifa=[0.5], u_cargas=[0.5], u_nivel_volumen=[0.5], u_nivel_tarifa=[0.5])
        r = self._simular(p_base, [REFERENCIA], DIAS_REFERENCIA, CALENTAMIENTO, tipico)
        pres = r["presente"][0][:, self._lane]                                                       # (D, lanes válidas)
        suma = (r["media"][0][:, self._lane] * pres).sum(dim=0, dtype=torch.float64)
        cuenta = pres.sum(dim=0).double()
        media = torch.zeros(N * N, dtype=torch.float64, device=self.device)
        universo = torch.zeros(N * N, dtype=torch.bool, device=self.device)
        media[self._flat] = torch.where(cuenta > 0, suma / cuenta.clamp_min(1.0), torch.zeros_like(suma))
        universo[self._flat] = cuenta > 0
        self.media_lane, self.universo = media.reshape(N, N), universo.reshape(N, N)
        sin = (self.universo.sum(dim=1) == 0).nonzero().flatten().tolist()
        if sin:
            raise ValueError(f"nodos sin lanes salientes en el universo: {self.nodos[sin].tolist()}")

    def escenarios_por_bloque(self, libre: int = None) -> int:
        """Cuántos escenarios se pueden simular a la vez en `libre` bytes (por defecto, la memoria libre del dispositivo; ~64 en la CPU)."""
        N, nl = len(self.nodos), self.p.nl
        por_escenario = DIAS * (nl * (4 * 6 * 6 + 4 * 14) + N * N * (4 * 6 * 3 + 4 * 3 + 8 * 3))      # lane-día y matrices, con su cola de temporales
        if libre is None:
            libre = memoria_libre(self.device)
        return 64 if libre is None else int(max(1, min(64, 0.6 * libre // por_escenario)))

    def sorteos_del_episodio(self, semilla: int) -> dict:
        """Lo que cada escenario sortea antes de simular (los mismos, en el mismo orden y con las mismas semillas que escenarios_drl.py):
        día de la semana en que empieza el bloque, día de salida del episodio, memoria propia (tarifa, cargas) y nivel (volumen, tarifa)."""
        rng = np.random.default_rng([int(semilla), _SEMILLA_EPISODIO])
        dow0 = int(rng.integers(7))
        dia0 = int(rng.integers(0, DIAS - config.MARKET_DIAS_EPISODIO + 1))
        ut, uc, uv, un = rng.random(), rng.random(), rng.random(), rng.random()
        return dict(dow0=dow0, dia0=dia0, u_tarifa=ut, u_cargas=uc, u_nivel_volumen=uv, u_nivel_tarifa=un)

    def escenarios(self, semillas) -> dict:
        """Los escenarios de `semillas` (B), en el dispositivo: loads (B, 30, N, N) int32, cuant (B, 30, N, N, 6) float32 ordenados, ltr y
        indice (B, 30, N) float64, dow (B, 30) int64 y dia0 (B,) int32; más la semilla (B,) int64."""
        semillas = [int(s) for s in semillas]
        B, N, D, dev = len(semillas), len(self.nodos), DIAS, self.device
        ep = [self.sorteos_del_episodio(s) for s in semillas]
        episodio = {k: np.array([e[k] for e in ep]) for k in ep[0]}
        r = self._simular(self.p, semillas, D, CALENTAMIENTO, episodio)
        lane = self._lane
        pres = r["presente"][:, :, lane]                                                              # (B, D, lanes válidas)
        loads = torch.zeros((B, D, N * N), dtype=torch.int32, device=dev)
        loads[:, :, self._flat] = torch.where(pres, r["cargas"][:, :, lane], torch.zeros(())).to(torch.int32)
        cuant = torch.zeros((B, D, N * N, 6), dtype=torch.float32, device=dev)
        cuant[:, :, self._flat] = torch.where(pres[..., None], r["cuant"][:, :, lane], torch.zeros(())).float()
        rate = torch.zeros((B, D, N * N), dtype=torch.float32, device=dev)
        rate[:, :, self._flat] = torch.where(pres, r["media"][:, :, lane], torch.zeros(()))
        cuant = self._rellenar(cuant, loads > 0).reshape(B, D, N, N, 6)
        # Índice del hub i: promedio sobre sus lanes salientes del universo de (tarifa media − media de la lane), menos el promedio de los nodos.
        desvio = torch.where(loads > 0, rate.double() - self.media_lane.reshape(1, 1, -1), torch.zeros((), dtype=torch.float64))
        desvio = (desvio * self.universo.reshape(1, 1, -1)).reshape(B, D, N, N)
        bruto = desvio.sum(dim=3) / self.universo.sum(dim=1)[None, None]
        indice = bruto - bruto.mean(dim=2, keepdim=True)
        return dict(loads=loads.reshape(B, D, N, N), cuant=cuant, ltr=r["ltr"][:, :, self._hub_de_nodo], indice=indice, dow=r["dow"].long(),
                    dia0=torch.as_tensor(episodio["dia0"], dtype=torch.int32, device=dev), semilla=torch.as_tensor(semillas, dtype=torch.long, device=dev))

    @staticmethod
    def _rellenar(cuant: torch.Tensor, con: torch.Tensor) -> torch.Tensor:
        """Donde no hay cargas, el cuantil del día más cercano con cargas de la misma lane (el anterior si hay empate; 0 si no hubo en todo el
        bloque). cuant (B, D, M, 6), con (B, D, M)."""
        B, D, M = con.shape
        dias = torch.arange(D, device=con.device)[None, :, None]
        ant = torch.where(con, dias, torch.full_like(dias.expand(B, D, M), -1)).cummax(dim=1).values
        sig = torch.where(con, dias, torch.full_like(dias.expand(B, D, M), 10 ** 6)).flip(1).cummin(dim=1).values.flip(1)
        dist_a = torch.where(ant >= 0, dias - ant, torch.full_like(ant, 10 ** 6))
        dist_s = torch.where(sig < 10 ** 6, sig - dias, torch.full_like(sig, 10 ** 6))
        cerca = torch.where(dist_a <= dist_s, ant, sig)
        hay = (ant >= 0) | (sig < 10 ** 6)
        res = cuant.gather(1, torch.where(hay, cerca, torch.zeros_like(cerca))[..., None].expand(B, D, M, 6))
        return torch.where(hay[..., None], res, torch.zeros(()))
