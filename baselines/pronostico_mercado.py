"""
baselines/pronostico_mercado.py
===============================
Pronóstico del mercado para B2 y B3: estimado del banco de entrenamiento por regresión y conteo (no se leen los
parámetros del generador).

Primera parte: descomposición del exceso de una lane respecto a su media por día de la semana en cuatro componentes,
las que el generador usa para dar memoria al mercado:
    E[i, j] ≈ n + h[i] + g[j] + o[i, j]
    n  nivel de la red (media de todas las lanes presentes),
    h  nivel del hub de origen i,   g  nivel del hub de destino j,   o  parte propia de la lane.
La diagonal (i → i, cargas locales) es una lane más. Esta parte es numpy, con cualquier forma de lote delante de (N, N): la usa el
ajuste (una vez, sobre el banco) y la descomposición del único tablero observado de cada plan. El sorteo del pronóstico es torch.
"""

import numpy as np


def exceso(x, presente, mu_dow, dow):
    """Exceso de `x (..., N, N)` sobre su media por día de la semana `mu_dow (7, N, N)`; 0 donde no hay lane.
    `dow (...,)` es el día de la semana de cada tablero. Devuelve `(E, presente)`."""
    presente = np.asarray(presente, dtype=bool)
    E = np.where(presente, np.asarray(x, dtype=float) - mu_dow[np.asarray(dow)], 0.0)
    return E, presente


def descomponer(E, presente):
    """`dict(n (...,), h (..., N), g (..., N), o (..., N, N))` con `E ≈ n + h[i] + g[j] + o[i, j]` sobre las lanes
    presentes. `n` es la media de la red; `h` (origen) y `g` (destino) salen de 3 pasadas de retroajuste sobre
    `E − n`; `o` es el resto (0 en las lanes ausentes). Un hub sin lanes presentes en su fila (columna) tiene h (g) = 0."""
    p = np.asarray(presente, dtype=float)
    n = (E * p).sum(axis=(-2, -1)) / np.maximum(p.sum(axis=(-2, -1)), 1.0)
    R = (E - n[..., None, None]) * p
    cuenta_i, cuenta_j = np.maximum(p.sum(axis=-1), 1.0), np.maximum(p.sum(axis=-2), 1.0)
    g = np.zeros(E.shape[:-1])
    for _ in range(3):
        h = ((R - g[..., None, :]) * p).sum(axis=-1) / cuenta_i
        g = ((R - h[..., :, None]) * p).sum(axis=-2) / cuenta_j
    o = (R - h[..., :, None] - g[..., None, :]) * p
    return dict(n=n, h=h, g=g, o=o)


def recomponer(n, h, g, o):
    """`E (..., N, N) = n + h[i] + g[j] + o[i, j]`. No sabe qué lanes existen: quien lo usa aplica la presencia."""
    return n[..., None, None] + h[..., :, None] + g[..., None, :] + o


# ═════════════════════════════════════════════════════════════════════════════
# Ajuste del pronóstico: persistencia estimada del banco de entrenamiento
# ═════════════════════════════════════════════════════════════════════════════
#
# Se pronostican dos magnitudes por lane, X ∈ {"y" (log de las cargas), "w" (log de la mediana de precio)}, sobre su exceso
# respecto a la media de la lane por día de la semana, y la presencia de la lane (cargas > 0). Cada componente del exceso
# (red n, origen h, destino g, propio o) tiene su propia memoria: la regresión directa del componente en t + l sobre el mismo
# componente en t, para cada rezago l = 1 … lags (sin intercepto: los componentes tienen media ≈ 0 por construcción). Para
# el precio, el componente de origen se regresa además sobre el índice del hub en t (`psi_h_w`).

import os
import tempfile
from dataclasses import dataclass, fields

import torch

from config import MARKET_DIAS_EPISODIO

_VERSION = "pronostico-v1"
_K_FORMA = (0, 1, 3, 4, 5)       # cuantiles que se describen como log(cuantil_k / mediana), la mediana es la columna 2
_X = ("y", "w")
_ESCALARES = ("phi_n", "sd_n", "phi_o", "sd_o")           # por X: (lags + 1,)
_VECTORES = ("phi_h", "phi_g")                              # por X: (lags + 1, N)
_COVARIANZAS = ("cov_h", "cov_g")                           # por X: (lags + 1, N, N)


@dataclass
class ParametrosPronostico:
    """Todo lo que el modelo de pronóstico necesita (ver `ajustar_pronostico`). Los campos que dependen de X son dicts con
    las claves "y" y "w"; el rezago 0 de cada serie no se usa (el tablero de hoy es exactamente el observado)."""
    num_nodes: int
    lags: int
    firma: str
    mu_y: np.ndarray            # (7, N, N) media de log-cargas con cargas, por día de la semana
    mu_w: np.ndarray            # (7, N, N) media de log de la mediana de precio con cargas y precio
    pi: np.ndarray              # (7, N, N) fracción de días con cargas
    media_cargas: np.ndarray    # (7, N, N) media de cargas (con los días sin cargas)
    mu_s: np.ndarray            # (N, N, 5) media de la forma de los cuantiles por lane
    cov_s: np.ndarray           # (5, 5) covarianza (agrupada) de la forma
    lam: np.ndarray             # (lags + 1,) persistencia de la presencia: P(1 en t+l) = pi + (z_t − pi)·lam[l]
    phi_n: dict
    sd_n: dict
    phi_h: dict
    cov_h: dict
    phi_g: dict
    cov_g: dict
    phi_o: dict
    sd_o: dict
    psi_h_w: np.ndarray         # (lags + 1, N) peso del índice del hub en su componente de origen del precio

    def a_arreglos(self) -> dict:
        """Todos los campos como arreglos (los dicts por X se aplanan a `campo__X`): el contenido del .npz."""
        salida = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, dict):
                salida.update({f"{f.name}__{x}": np.asarray(a) for x, a in v.items()})
            else:
                salida[f.name] = np.asarray(v)
        return salida

    @staticmethod
    def de_arreglos(d) -> "ParametrosPronostico":
        kw = {}
        for f in fields(ParametrosPronostico):
            if f.type is dict or f.type == "dict":
                kw[f.name] = {x: np.asarray(d[f"{f.name}__{x}"]) for x in _X}
            elif f.name == "firma":
                kw[f.name] = str(d["firma"])
            elif f.name in ("num_nodes", "lags"):
                kw[f.name] = int(d[f.name])
            else:
                kw[f.name] = np.asarray(d[f.name])
        return ParametrosPronostico(**kw)


def firma_pronostico(banco, lags: int) -> str:
    from mercado.tablas_generador import _tamano
    return repr((_VERSION, banco.regimen, banco.n, _tamano(banco.ruta), int(lags)))


def pronostico_path(num_nodes: int) -> str:
    """Ruta absoluta del .npz del pronóstico de `num_nodes` nodos (baselines/datos/)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", f"pronostico_{num_nodes}nodos_tablas-generador.npz")


def _escalar(A, l):
    """(phi, sd del residuo) de A[t + l] sobre A[t], A (n, D), sin intercepto."""
    x0, x1 = A[:, :A.shape[1] - l], A[:, l:]
    phi = float((x1 * x0).sum() / max((x0 ** 2).sum(), 1e-12))
    return phi, float(np.sqrt(((x1 - phi * x0) ** 2).mean()))


def _vectorial(H, l, idx=None):
    """Por hub, (phi, psi, covarianza de los residuos) de H[t + l] sobre H[t] (y sobre el índice en t si se da); H (n, D, N)."""
    N = H.shape[2]
    x0, x1 = H[:, :H.shape[1] - l].reshape(-1, N), H[:, l:].reshape(-1, N)
    sxx = np.maximum((x0 ** 2).sum(0), 1e-12)
    if idx is None:
        phi, psi = (x1 * x0).sum(0) / sxx, np.zeros(N)
        e = x1 - phi * x0
    else:
        z0 = idx[:, :H.shape[1] - l].reshape(-1, N)
        szz, sxz = np.maximum((z0 ** 2).sum(0), 1e-12), (x0 * z0).sum(0)
        sxy, szy = (x1 * x0).sum(0), (x1 * z0).sum(0)
        det = np.maximum(sxx * szz - sxz ** 2, 1e-12)
        phi, psi = (sxy * szz - szy * sxz) / det, (szy * sxx - sxy * sxz) / det
        e = x1 - phi * x0 - psi * z0
    return phi, psi, e.T @ e / len(e)


def ajustar_pronostico(banco, lags: int = MARKET_DIAS_EPISODIO - 1, bloque: int = 64) -> ParametrosPronostico:
    """Estima del banco de entrenamiento los parámetros del pronóstico (por regresión y conteo; no se leen los del generador).

    `banco` trae `loads (n,D,N,N)`, `cuant (n,D,N,N,6)`, `indice (n,D,N)`, `dow (n,D)`, `n`, `dias`, `num_nodes`, `ruta`,
    `regimen` (un `BancoEscenarios` o igual); `loads` y `cuant` pueden ser memmap: se recorren por bloques de `bloque`
    escenarios. Dos pasadas: medias, presencia y forma de los cuantiles; luego los componentes y sus momentos."""
    n, D, N = int(banco.n), int(banco.dias), int(banco.num_nodes)
    lags = int(min(lags, D - 1))
    dow = np.asarray(banco.dow)
    bloques = [(a, min(a + bloque, n)) for a in range(0, n, bloque)]

    def leer(a, b):
        L = np.asarray(banco.loads[a:b], dtype=np.float64)
        C = np.asarray(banco.cuant[a:b], dtype=np.float64)
        z = L > 0
        zw = z & (C[..., 2] > 0)
        ok = z & (C > 0).all(axis=-1)
        y = np.log(np.where(z, L, 1.0))
        w = np.log(np.where(zw, C[..., 2], 1.0))
        s = np.log(np.where(ok[..., None], C[..., list(_K_FORMA)] / np.where(ok, C[..., 2], 1.0)[..., None], 1.0))
        return L, z, zw, ok, y, w, s

    # Pasada 1: medias por (día de la semana, lane), presencia, forma de los cuantiles.
    n_dias, n_pres, s_y, c_y, s_w, c_w, s_l = (np.zeros(7) if k == 0 else np.zeros((7, N, N)) for k in range(7))
    S_s, c_s, SS = np.zeros((N, N, 5)), np.zeros((N, N)), np.zeros((5, 5))
    for a, b in bloques:
        L, z, zw, ok, y, w, s = leer(a, b)
        for k in range(7):
            m = (dow[a:b] == k).astype(float)
            n_dias[k] += m.sum()
            n_pres[k] += np.einsum("bd,bdij->ij", m, z)
            s_y[k] += np.einsum("bd,bdij->ij", m, y * z)
            c_y[k] += np.einsum("bd,bdij->ij", m, z)
            s_w[k] += np.einsum("bd,bdij->ij", m, w * zw)
            c_w[k] += np.einsum("bd,bdij->ij", m, zw)
            s_l[k] += np.einsum("bd,bdij->ij", m, L)
        S_s += s.sum(axis=(0, 1))
        c_s += ok.sum(axis=(0, 1))
        SS += np.einsum("bdija,bdijc->ac", s, s)
    mu_y, mu_w = s_y / np.maximum(c_y, 1), s_w / np.maximum(c_w, 1)
    pi = n_pres / np.maximum(n_dias, 1)[:, None, None]
    media_cargas = s_l / np.maximum(n_dias, 1)[:, None, None]
    mu_s = S_s / np.maximum(c_s, 1)[..., None]
    cov_s = (SS - np.einsum("ija,ijc,ij->ac", S_s, S_s, 1.0 / np.maximum(c_s, 1))) / max(c_s.sum() - 1, 1)

    # Pasada 2: componentes (se guardan los de red, origen y destino: son pocos) y momentos de la presencia y de la parte propia.
    comp = {x: dict(n=np.zeros((n, D)), h=np.zeros((n, D, N)), g=np.zeros((n, D, N))) for x in _X}
    num_z, den_z = np.zeros(lags + 1), np.zeros(lags + 1)
    mom = {x: np.zeros((4, lags + 1)) for x in _X}      # Σ o'o, Σ o² , Σ o'², nº de lanes presentes en t y t + l
    for a, b in bloques:
        L, z, zw, ok, y, w, s = leer(a, b)
        dw = dow[a:b]
        zc = z - pi[dw]
        for l in range(1, lags + 1):
            num_z[l] += (zc[:, l:] * zc[:, :D - l]).sum()
            den_z[l] += (zc[:, :D - l] ** 2).sum()
        for x, valor, pres in (("y", y, z), ("w", w, zw)):
            E, _ = exceso(valor, pres, mu_y if x == "y" else mu_w, dw)
            c = descomponer(E, pres)
            for k in ("n", "h", "g"):
                comp[x][k][a:b] = c[k]
            for l in range(1, lags + 1):
                ambos = pres[:, l:] & pres[:, :D - l]
                o1, o0 = c["o"][:, l:], c["o"][:, :D - l]
                mom[x][:, l] += ((o1 * o0 * ambos).sum(), (o0 ** 2 * ambos).sum(), (o1 ** 2 * ambos).sum(), ambos.sum())
    lam = np.ones(lags + 1)
    lam[1:] = num_z[1:] / np.maximum(den_z[1:], 1e-12)

    idx = np.asarray(banco.indice, dtype=np.float64)
    P = {k: {x: (np.zeros(lags + 1) if k in _ESCALARES else np.zeros((lags + 1, N)) if k in _VECTORES
                 else np.zeros((lags + 1, N, N))) for x in _X} for k in _ESCALARES + _VECTORES + _COVARIANZAS}
    psi = np.zeros((lags + 1, N))
    for x in _X:
        for k in ("phi_n", "phi_o"):
            P[k][x][0] = 1.0
        P["phi_h"][x][0] = P["phi_g"][x][0] = 1.0
        for l in range(1, lags + 1):
            P["phi_n"][x][l], P["sd_n"][x][l] = _escalar(comp[x]["n"], l)
            P["phi_h"][x][l], p_idx, P["cov_h"][x][l] = _vectorial(comp[x]["h"], l, idx if x == "w" else None)
            if x == "w":
                psi[l] = p_idx
            P["phi_g"][x][l], _, P["cov_g"][x][l] = _vectorial(comp[x]["g"], l)
            num, den, den2, cuenta = mom[x][:, l]
            phi = num / max(den, 1e-12)
            P["phi_o"][x][l] = phi
            P["sd_o"][x][l] = np.sqrt(max(den2 - 2 * phi * num + phi ** 2 * den, 0.0) / max(cuenta, 1))
    return ParametrosPronostico(num_nodes=N, lags=lags, firma=firma_pronostico(banco, lags), mu_y=mu_y, mu_w=mu_w, pi=pi,
                                media_cargas=media_cargas, mu_s=mu_s, cov_s=cov_s, lam=lam, psi_h_w=psi, **P)


def guardar_pronostico(params: ParametrosPronostico, path: str) -> None:
    """Escribe el .npz con un archivo temporal y `os.replace` (no deja un archivo a medias)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=os.path.dirname(path))
    os.close(fd)
    np.savez(tmp, **params.a_arreglos())
    os.replace(tmp, path)


def cargar_o_ajustar_pronostico(market, path: str = None, verbose: bool = True) -> ParametrosPronostico:
    """El pronóstico guardado si su firma coincide con la del banco de entrenamiento del generador; si no, lo ajusta y lo guarda.
    Solo con las tablas del generador (`market.fuente_tablas`): con los días reales no hay banco del que estimarlo."""
    if market.fuente_tablas is None:
        raise ValueError("el pronóstico del mercado se estima del banco de entrenamiento del generador: "
                         "usa tablas = 'generador' (adjuntar_fuente)")
    from mercado.fuente_generador import BancoEscenarios, _ruta_existente
    from problem_data import orden_hubs
    banco = BancoEscenarios(_ruta_existente("entrenamiento", "train", market.num_nodes, market.fuente_tablas["carpeta"]),
                            nodos=orden_hubs()[:market.num_nodes], regimen="entrenamiento")
    path = path or pronostico_path(market.num_nodes)
    lags = MARKET_DIAS_EPISODIO - 1
    firma = firma_pronostico(banco, lags)
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            if str(z["firma"]) == firma:
                if verbose:
                    print(f"Pronóstico del mercado (B2 y B3): cargado de {path}")
                return ParametrosPronostico.de_arreglos(z)
        if verbose:
            print(f"Pronóstico del mercado (B2 y B3): {path} no coincide con el banco actual; se reajusta.")
    if verbose:
        print(f"Pronóstico del mercado (B2 y B3): ajustando del banco de entrenamiento ({market.num_nodes} nodos)...", flush=True)
    params = ajustar_pronostico(banco, lags)
    guardar_pronostico(params, path)
    return params


# ═════════════════════════════════════════════════════════════════════════════
# Muestreo: tableros de los días siguientes dado el tablero observado hoy
# ═════════════════════════════════════════════════════════════════════════════
#
# Cada día futuro se sortea condicionado en el estado observado HOY, con la memoria medida a ese rezago (los tableros de
# días distintos son independientes entre sí dado hoy). El rezago 0 es exactamente lo observado.

_TOPE_LOG = 15.0      # exp(15) ≈ 3,3 millones: solo evita desbordes si un sorteo se va muy lejos de la media


@dataclass
class TablerosPronostico:
    """Tableros sorteados para L días (rezagos 0 … L − 1) y S sorteos: lo que la DP promedia para armar su tabla. Tensores del
    dispositivo en que se sortearon."""
    loads: torch.Tensor     # (L, S, N, N) int32
    cuant: torch.Tensor     # (L, S, N, N, 6) float32, ordenados; la columna 2 es la mediana
    ltr: torch.Tensor       # (L, S, N) float64


def _raiz(cov) -> np.ndarray:
    """A con A @ A.T = cov (tolera covarianzas casi singulares): ruido = z @ A.T con z normal estándar."""
    w, V = np.linalg.eigh(np.asarray(cov, dtype=np.float64))
    return V * np.sqrt(np.maximum(w, 0.0))


def _a_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class ModeloPronostico:
    """Pronóstico del mercado de B2 y B3: `tableros(estado, fila, n_lags, S, semilla, device)` → `TablerosPronostico`.

    `params` son los `ParametrosPronostico` estimados del banco de entrenamiento y `tablas` las `TablasGenerador` (solo se
    usan `ltr (R, N)` y `dias_por_dow`: el LTR de otros nodos no es predecible y se sortea de los días de referencia)."""

    def __init__(self, params: ParametrosPronostico, tablas):
        self.params, self.tablas = params, tablas
        p = params
        peso = p.pi.sum(axis=0)                                             # (N, N) días-dow con cargas, por lane
        self._con_precio = peso > 0                                         # lanes con cargas en algún momento del banco
        self._w_medio = (p.pi * p.mu_w).sum(axis=0) / np.maximum(peso, 1e-12)
        self._A_forma = _raiz(p.cov_s)
        reposo = np.exp(self._w_medio)[..., None] * np.exp(self._con_mediana(p.mu_s))        # precio medio de la lane
        self._reposo = np.where(self._con_precio[..., None], reposo, 0.0).astype(np.float32)
        self._raices = {}
        self._tt = {}                                                       # parámetros como tensores, por dispositivo (`tableros`)

    @staticmethod
    def _con_mediana(forma5):
        """(..., 5) → (..., 6): inserta el 0 de la mediana en la columna 2."""
        return np.concatenate([forma5[..., :2], np.zeros(forma5.shape[:-1] + (1,)), forma5[..., 2:]], axis=-1)

    def firma(self) -> str:
        return self.params.firma

    def _A(self, campo, x, lag):
        k = (campo, x, lag)
        if k not in self._raices:
            self._raices[k] = _raiz(getattr(self.params, campo)[x][lag])
        return self._raices[k]

    # ── El muestreo, en el dispositivo ───────────────────────────────────────

    def _tensores(self, dev) -> dict:
        """Los parámetros del pronóstico como tensores de `dev` (float64; una vez por dispositivo)."""
        k = str(dev)
        if k not in self._tt:
            p = self.params
            T = lambda a, dt=torch.float64: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
            t = dict(mu_y=T(p.mu_y), mu_w=T(p.mu_w), pi=T(p.pi), w_medio=T(self._w_medio), con_precio=T(self._con_precio, torch.bool),
                     reposo=T(self._reposo, torch.float32), A_forma=T(self._A_forma), mu_s=T(p.mu_s), psi=T(p.psi_h_w),
                     ltr=T(self.tablas.ltr), dias=[T(a, torch.long) for a in self.tablas.dias_por_dow])
            for x in _X:
                for lag in range(p.lags + 1):
                    t[(x, lag)] = dict(phi_n=float(p.phi_n[x][lag]), sd_n=float(p.sd_n[x][lag]), phi_o=float(p.phi_o[x][lag]),
                                       sd_o=float(p.sd_o[x][lag]), phi_h=T(p.phi_h[x][lag]), phi_g=T(p.phi_g[x][lag]),
                                       A_h=T(self._A("cov_h", x, lag)), A_g=T(self._A("cov_g", x, lag)))
            self._tt[k] = t
        return self._tt[k]

    def tableros(self, estado, fila: int, n_lags: int, S: int, semilla: int, device) -> TablerosPronostico:
        """`n_lags` días (el rezago 0 es hoy) × `S` sorteos, condicionados en la fila `fila` del estado observado, sorteados en `device`
        con un `torch.Generator` propio sembrado con `semilla`: el mismo estado y la misma semilla dan los mismos tableros, sin
        importar qué más se calcule en `device`. Devuelve tensores de `device`: loads (L, S, N, N) int32, cuant (L, S, N, N, 6) float32 y
        ltr (L, S, N) float64. El estado observado de la fila (un solo tablero) se descompone en numpy."""
        p, N, dev = self.params, self.params.num_nodes, torch.device(device)
        t = self._tensores(dev)
        g = torch.Generator(device=dev)
        g.manual_seed(int(semilla))
        normal = lambda *forma: torch.randn(*forma, generator=g, device=dev, dtype=torch.float64)
        dow0 = int(_a_numpy(estado.dow)[fila])
        cargas = _a_numpy(estado.cargas)[fila].astype(np.int64)
        p50 = _a_numpy(estado.p50)[fila].astype(np.float64)
        indice = _a_numpy(estado.indice)[fila].astype(np.float64)
        z0 = cargas > 0
        zw0 = z0 & (p50 > 0)
        obs = {"y": descomponer(*exceso(np.log(np.where(z0, cargas, 1.0)), z0, p.mu_y, dow0)),
               "w": descomponer(*exceso(np.log(np.where(zw0, p50, 1.0)), zw0, p.mu_w, dow0))}
        obs = {x: {c: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev) for c, v in d.items()} for x, d in obs.items()}
        z0_t, cargas_t, p50_t = (torch.as_tensor(a, device=dev) for a in (z0, cargas.astype(np.float64), p50))
        indice_t = torch.as_tensor(indice, device=dev)
        tope = float(np.exp(_TOPE_LOG))

        def componentes(x, lag, o, con_indice=False):
            q = t[(x, lag)]
            n = q["phi_n"] * o["n"] + q["sd_n"] * normal(S)
            h = q["phi_h"] * o["h"] + normal(S, N) @ q["A_h"].T
            if con_indice:
                h = h + t["psi"][lag] * indice_t
            gg = q["phi_g"] * o["g"] + normal(S, N) @ q["A_g"].T
            oo = q["phi_o"] * o["o"] + q["sd_o"] * normal(S, N, N)
            return recomponer(n, h, gg, oo)

        loads = torch.zeros((n_lags, S, N, N), dtype=torch.int32, device=dev)
        cuant = torch.zeros((n_lags, S, N, N, 6), dtype=torch.float32, device=dev)
        ltr = torch.zeros((n_lags, S, N), dtype=torch.float64, device=dev)
        for l in range(n_lags):
            dow = (dow0 + l) % 7
            lag = min(l, p.lags)
            if l == 0:
                presente = z0_t.expand(S, N, N)
                carga = cargas_t.expand(S, N, N)
                mediana = p50_t.expand(S, N, N)
            else:
                prob = torch.clamp(t["pi"][dow] + (z0_t.double() - t["pi"][dow0]) * float(p.lam[lag]), 0.0, 1.0)
                presente = torch.rand((S, N, N), generator=g, device=dev, dtype=torch.float64) < prob
                y = t["mu_y"][dow] + componentes("y", lag, obs["y"])
                carga = torch.clamp(torch.round(torch.exp(torch.clamp(y, max=_TOPE_LOG))), min=1.0, max=tope)
                w_dow = torch.where(t["mu_w"][dow] != 0, t["mu_w"][dow], t["w_medio"])
                w = w_dow + componentes("w", lag, obs["w"], con_indice=True)
                mediana = torch.where(t["con_precio"], torch.exp(torch.clamp(w, max=_TOPE_LOG)), torch.zeros_like(w))
            loads[l] = torch.where(presente, carga, torch.zeros_like(carga)).to(torch.int32)
            forma = t["mu_s"] + normal(S, N, N, 5) @ t["A_forma"].T
            c5 = mediana[..., None] * torch.exp(forma)
            bajo = torch.sort(torch.minimum(c5[..., :2], mediana[..., None]), dim=-1).values
            alto = torch.sort(torch.maximum(c5[..., 2:], mediana[..., None]), dim=-1).values
            c6 = torch.cat([bajo, mediana[..., None], alto], dim=-1).float()
            if l > 0:
                c6 = torch.where(presente[..., None], c6, t["reposo"])
            cuant[l] = torch.where(t["con_precio"][..., None] | (l == 0), c6, torch.zeros_like(c6))
            dias = t["dias"][dow]
            ltr[l] = t["ltr"][dias[torch.randint(0, len(dias), (S,), generator=g, device=dev)]]
        return TablerosPronostico(loads=loads, cuant=cuant, ltr=ltr)


# ═════════════════════════════════════════════════════════════════════════════
# Calibración: el pronóstico frente a pares reales (t, t + l)
# ═════════════════════════════════════════════════════════════════════════════

def _corr(a, b) -> float:
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def estadisticos_de_pares(params: ParametrosPronostico, estado_t, loads_t_mas_l, cuant_t_mas_l, dow_t_mas_l, l: int) -> dict:
    """Estadísticos de la dependencia entre el tablero de t (`estado_t`, B filas) y el de t + l (`loads_t_mas_l (B,N,N)`,
    `cuant_t_mas_l (B,N,N,6)`, `dow_t_mas_l (B,)`), reales o sorteados del pronóstico: se calculan igual para poder compararlos.

    p_pres_dado_1 / p_pres_dado_0: P(lane con cargas en t + l | con / sin cargas en t) · autocorr_loglane: correlación del exceso de
    log-cargas de la lane entre t y t + l (lanes con cargas en ambos) · autocorr_regimen_red / autocorr_regimen_j: correlación del
    régimen (cargas del día frente a la media del mismo día de la semana, como lo calcula el encoder del DRL) de la red / de las
    salientes de cada hub · corr_indice_precio: índice del hub en t con el exceso medio de precio de sus lanes salientes en t + l ·
    media_y, sd_y, media_w, sd_w: log de cargas y log de la mediana de precio en t + l (lanes con cargas)."""
    c0 = _a_numpy(estado_t.cargas).astype(np.float64)
    ind0, d0 = _a_numpy(estado_t.indice).astype(np.float64), _a_numpy(estado_t.dow)
    c1, d1 = np.asarray(loads_t_mas_l, dtype=np.float64), np.asarray(dow_t_mas_l)
    p1 = np.asarray(cuant_t_mas_l, dtype=np.float64)[..., 2]
    z0, z1 = c0 > 0, c1 > 0
    zw1 = z1 & (p1 > 0)
    y0 = np.log(np.where(z0, c0, 1.0)) - params.mu_y[d0]
    y1_raw = np.log(np.where(z1, c1, 1.0))
    w1_raw = np.log(np.where(zw1, p1, 1.0))
    ambos = z0 & z1

    def regimen(c, dow, eje):      # mismas fórmulas que model/encoder.py (régimen de hoy); eje: lanes salientes de j o toda la red
        L = params.media_cargas[dow]
        return np.log((c.sum(axis=eje) + 1.0) / (L.sum(axis=eje) + 1.0)).clip(-2.0, 2.0)

    w_exc = np.where(zw1, w1_raw - params.mu_w[d1], 0.0)
    n_w = zw1.sum(axis=-1)
    precio_hub = w_exc.sum(axis=-1) / np.maximum(n_w, 1)
    return dict(
        p_pres_dado_1=float(z1[z0].mean()) if z0.any() else 0.0,
        p_pres_dado_0=float(z1[~z0].mean()) if (~z0).any() else 0.0,
        autocorr_loglane=_corr(y0[ambos], (y1_raw - params.mu_y[d1])[ambos]),
        autocorr_regimen_red=_corr(regimen(c0, d0, (-2, -1)), regimen(c1, d1, (-2, -1))),
        autocorr_regimen_j=_corr(regimen(c0, d0, -1), regimen(c1, d1, -1)),
        corr_indice_precio=_corr(ind0[n_w > 0], precio_hub[n_w > 0]),
        media_y=float(y1_raw[z1].mean()), sd_y=float(y1_raw[z1].std()),
        media_w=float(w1_raw[zw1].mean()), sd_w=float(w1_raw[zw1].std()))


_TOLERANCIA_ABS = ("p_pres_dado_1", "p_pres_dado_0", "autocorr_loglane", "autocorr_regimen_red", "autocorr_regimen_j",
                   "corr_indice_precio")      # ±0,05; las medias y desviaciones, ±10 %


def comparar_estadisticos(real: dict, pronostico: dict, l: int) -> list:
    """Una fila `(estadístico a l días, real, pronóstico, dentro_de_tolerancia)` por estadístico: ±0,05 en probabilidades y
    correlaciones, ±10 % (del valor real) en medias y desviaciones."""
    filas = []
    for k, r in real.items():
        v = pronostico[k]
        tol = 0.05 if k in _TOLERANCIA_ABS else 0.10 * abs(r)
        filas.append((f"{k} (l={l})", float(r), float(v), bool(abs(v - r) <= tol)))
    return filas
