"""Generador de mercado spot TL sintético a nivel lane-día.

Estructura (insumos estimados con entrenamiento en insumos_generador/):
  residuo de la lane en log = componente del hub de origen + componente del hub de destino + parte propia de la lane
    - componentes de hub: AR(1) con memoria por región y correlación entre hubs por (misma región o no, banda de distancia)
      (el «todo el país» de la lane sale de esa correlación; no hay un término aparte)
    - parte propia: AR(1) independiente por lane
  cargas   = max(1, round(exp(nivel de la lane + patrón semanal de la lane + residuo)))   (conteos enteros, como en los datos)
  tarifa q2 = exp(nivel de la lane + patrón semanal + residuo)
  forma de la tarifa: mínimo, q1, q3, p90, máximo y media como cociente respecto a q2 (nivel de la lane + coeficiente sobre el residuo de q2 +
             AR(1) propio correlacionado entre las seis formas); se ordenan al final (ver forma.py)
  presencia: cadena de Markov de dos estados por lane (persistencia por tamaño, nivel de presencia de la lane, efecto del día de la semana);
             cargas y tarifa solo existen donde la lane está presente
  LTR por hub = nivel del hub con ruido independiente; camiones = cargas del hub / LTR
No usa nada del simulador del DRL.

Por episodio se sortean tres cantidades uniformes e independientes:
  u_tarifa, u_cargas  memoria de un día de la parte propia de la lane (tarifa y cargas), entre un extremo bajo y uno alto (phi_propia.csv)
  u_nivel             cambio de nivel del volumen y de la tarifa (dos uniformes), entre el mínimo y el máximo observado en ventanas de 30 días (nivel_episodio.csv)
La memoria del hub y la correlación entre hubs son fijas: su variación entre ventanas reales es la misma que produce el muestreo de una réplica de 30 días.

Uso:  g = GeneradorMercado(); salida = g.simular(semilla=1)   # salida["lanes"], salida["hubs"]
"""
import numpy as np
import pandas as pd

from comun import SALIDA, cargar_distancias

INS = SALIDA / "insumos_generador"
TAMANOS = ["pequeñas", "medianas", "grandes"]
BANDAS_DIST = [0, 250, 500, 1000, 1500, 2000, np.inf]


def _logit(p):
    return np.log(p / (1 - p))


def _expit(x):
    return 1 / (1 + np.exp(-x))


def _leer(nombre):
    """DataFrame de insumos_generador/<nombre> o None si todavía no existe (los ajustes parten de los valores estimados)."""
    return pd.read_csv(INS / nombre) if (INS / nombre).exists() else None


def sigma_por_bandas(DP, misma, tabla, S_base):
    """Correlación latente entre hubs constante por (misma región o no, banda de distancia); donde `tabla` no tiene la celda se usa `S_base`.
    Se proyecta a semidefinida positiva (autovalores mínimos de 0,02) y se reescala a diagonal 1."""
    S = S_base.copy()
    b = np.digitize(DP, BANDAS_DIST[1:-1])            # 0..5, [0,250) es 0
    for (same, banda), v in tabla.items():
        S[((misma == same) & (b == banda))] = v
    np.fill_diagonal(S, 1.0)
    S = (S + S.T) / 2
    w, V = np.linalg.eigh(S)
    S = (V * np.clip(w, 0.02, None)) @ V.T
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


class GeneradorMercado:
    def __init__(self):
        hub = pd.read_csv(INS / "hub.csv").set_index("origen").sort_index()
        self.hubs = hub.index.to_numpy()                                   # 1..194
        self.region_hub = hub["region"].to_numpy()
        self.mu_ltr, self.sd_ltr = hub["mu_log_ltr"].to_numpy(), hub["sd_total_log_ltr"].to_numpy()
        nh = len(self.hubs)

        # Memoria de un día del componente de cada hub, por región (phi_hub.csv; si no existe, la memoria objetivo)
        ph = _leer("phi_hub.csv")
        if ph is None:
            mo = pd.read_csv(INS / "memoria_objetivo.csv").assign(region=lambda d: d["region"].str.upper()).set_index("region")
            ph = pd.DataFrame({"region": mo.index, "phi_cargas": mo["memoria_cargas"].to_numpy(), "phi_tarifa": mo["memoria_tarifa"].to_numpy()})
        self.fijar_phi_hub(dict(zip(ph["region"], ph["phi_cargas"])), dict(zip(ph["region"], ph["phi_tarifa"])))
        # Memoria de la parte propia de la lane: extremos (bajo, alto) entre los que se sortea cada episodio
        pp = _leer("phi_propia.csv")
        self.phi_propia = {"cargas": (0.40, 0.40), "tarifa": (0.57, 0.57)} if pp is None else {r.variable: (r.bajo, r.alto) for r in pp.itertuples()}
        # Cambio de nivel del episodio (volumen y tarifa, en log respecto al nivel promedio del entrenamiento): nivel_episodio.csv
        ne = _leer("nivel_episodio.csv")
        self.cambio_nivel = {"cargas": (0.0, 0.0), "tarifa": (0.0, 0.0)} if ne is None else {r.variable: (r.desde, r.hasta) for r in ne.itertuples()}
        self.fijar_episodio()

        # Correlación latente entre hubs: base paramétrica a + b·exp(-d/L) y, si existe, valores por (misma región, banda de distancia)
        D = cargar_distancias().reindex(index=range(1, 195), columns=range(1, 195)).to_numpy(dtype="float64")
        DP = ((D + D.T) / 2)[np.ix_(self.hubs - 1, self.hubs - 1)]
        dep = pd.read_csv(INS / "dependencia.csv").set_index("variable")
        self.DP_hub, self.misma_hub = DP, self.region_hub[:, None] == self.region_hub[None, :]
        self.S_param = {k: dep.loc[k, "a_nacional"] + dep.loc[k, "b_local"] * np.exp(-DP / dep.loc[k, "L_millas"]) for k in ("cargas", "tarifa")}
        self.L = {}
        db = _leer("dependencia_bandas.csv")
        for k in ("cargas", "tarifa"):
            S = self.S_param[k].copy()
            np.fill_diagonal(S, 1.0)
            if db is not None:
                tab = {(bool(r.misma), int(r.banda)): float(r.valor) for r in db[db["variable"] == k].itertuples()}
                S = sigma_por_bandas(DP, self.misma_hub, tab, S)
            self.fijar_sigma(k, S)

        # Universo de lanes y sus niveles
        u = pd.read_csv(INS / "lane_universo.csv").set_index("lane")
        self.lane = u.index.to_numpy()
        self.origin, self.destination = u["origin"].to_numpy(), u["destination"].to_numpy()
        self.oi, self.di = self.origin - 1, self.destination - 1
        self.region_lane = u["region"].to_numpy()
        self.mu_c, self.mu_t = u["mu_log_cargas"].to_numpy(), u["mu_log_q2"].to_numpy()
        tam = u["g_tam"].map({t: i for i, t in enumerate(TAMANOS)}).to_numpy()
        self._tam_idx = tam
        pat = pd.read_csv(INS / "lane_patron_semanal.csv")
        self.s_c, self.s_t = pat["log_patron_cargas"].to_numpy(), pat["log_patron_tarifa"].to_numpy()

        # Ajuste en lazo cerrado (calibrar_extras.py): escala de la desviación del residuo de la lane por tamaño
        self.ajustes = {}
        aj = _leer("ajustes.csv")
        if aj is not None:
            self.ajustes.update(aj.set_index("clave")["valor"].to_dict())

        # Desviación del residuo de la lane por tamaño y reparto de la varianza (estimados con todo el entrenamiento); `fijar_escala_sd` la reescala por tamaño
        esc = pd.read_csv(INS / "lane_escala.csv").set_index("tamano")
        pes = pd.read_csv(INS / "lane_pesos.csv").set_index("variable")
        self.sd, self._sd_tam, self._sd_base, self._w = {}, {}, {}, {}
        for k in ("cargas", "tarifa"):
            self._sd_base[k] = esc.loc[TAMANOS, f"sd_{k}"].to_numpy()
            self._w[k] = (pes.loc[k, "w_origen"], pes.loc[k, "w_destino"], pes.loc[k, "w_propia"])
            self.fijar_escala_sd(k, [self.ajustes.get(f"escala_sd_{k}_{t}", 1.0) for t in TAMANOS])
        # Escala del componente de origen por hub (calibrar_generador.py sd): la desviación del residuo de cada hub coincide con la real;
        # la parte propia se reduce para conservar la desviación de la lane por tamaño.
        he = _leer("hub_escala.csv")
        if he is not None:
            he = he.set_index("origen").reindex(self.hubs)
            for k in ("cargas", "tarifa"):
                self.fijar_sd_origen(k, he[f"sd_origen_{k}"].to_numpy())

        # Presencia: cadena de dos estados por lane. La presencia de la lane (p) fija el nivel y el valor propio rho = P(hoy|ayer) - P(hoy|no ayer)
        # es común por tamaño: b = p (1 - rho), a = b + rho. Así las lanes con muchas ausencias tienen una vuelta más baja, como en los datos.
        pc = _leer("presencia.csv")
        if pc is None:
            self.rho_tam = (esc.loc[TAMANOS, "p_si_ayer"] - esc.loc[TAMANOS, "p_si_no_ayer"]).to_numpy()
            self.delta_dow = pd.read_csv(INS / "presencia_dow.csv")["delta_logit"].to_numpy()
        else:
            self.rho_tam = pc[pc["tipo"] == "rho"].set_index("clave").loc[TAMANOS, "valor"].to_numpy()
            self.delta_dow = pc[pc["tipo"] == "dow"].sort_values("clave")["valor"].to_numpy()
        self._p_presencia = u["p_presencia"].to_numpy()
        self.fijar_presencia(self.delta_dow, self.rho_tam)
        self.forma = self._cargar_forma()

    # ───────── parámetros ─────────
    def fijar_episodio(self, u_tarifa=None, u_cargas=None, u_nivel=None):
        """Valores por omisión de `simular`: None = se sortea en cada episodio. `u_nivel` es None, un par de posiciones en [0, 1]
        (volumen, tarifa) o "ninguno" (sin cambio de nivel: el nivel promedio del entrenamiento, que usan los ajustes)."""
        self.u_tarifa, self.u_cargas, self.u_nivel = u_tarifa, u_cargas, u_nivel

    def fijar_episodio_tipico(self, u=0.5):
        """Episodio típico para los ajustes: memoria propia en la posición `u` (0,5: el centro del sorteo; 0 y 1: los extremos) y nivel en el centro del rango
        (la media de las ventanas de entrenamiento), de modo que lo ajustado sea lo que se mide en un episodio promedio."""
        self.fijar_episodio(u, u, (0.5, 0.5))

    def fijar_phi_hub(self, phi_cargas, phi_tarifa):
        """Memoria del componente de cada hub por región (dict región en mayúsculas -> valor)."""
        self.phi_c_hub = np.array([phi_cargas[r] for r in self.region_hub])
        self.phi_t_hub = np.array([phi_tarifa[r] for r in self.region_hub])

    def fijar_sigma(self, k, S):
        """Correlación latente entre hubs (matriz 194 x 194, diagonal 1) de `k` = cargas o tarifa."""
        self.L[k] = np.linalg.cholesky(S + 1e-9 * np.eye(len(S)))

    def fijar_escala_sd(self, k, factores):
        """Desviación total del residuo de la lane por tamaño: `factores` (pequeñas, medianas, grandes) multiplican la estimada en lane_escala.csv."""
        sd_t = (self._sd_base[k] * np.asarray(factores, dtype=float))[self._tam_idx]
        self._sd_tam[k], (wo, wd, wp) = sd_t, self._w[k]
        self.sd[k] = {"origen": sd_t * np.sqrt(wo), "destino": sd_t * np.sqrt(wd), "propia": sd_t * np.sqrt(wp)}
        if k in getattr(self, "sd_origen_hub", {}):
            self.fijar_sd_origen(k, self.sd_origen_hub[k])

    def fijar_sd_origen(self, k, sd_hub):
        """Desviación (en log) del componente de origen de cada hub (arreglo de 194) para `k` = cargas o tarifa."""
        self.sd_origen_hub = getattr(self, "sd_origen_hub", {})
        self.sd_origen_hub[k] = np.asarray(sd_hub, dtype=float)
        o = self.sd_origen_hub[k][self.oi]
        d = self.sd[k]["destino"]
        self.sd[k]["origen"] = o
        self.sd[k]["propia"] = np.sqrt(np.maximum(self._sd_tam[k] ** 2 - o ** 2 - d ** 2, 0.3 * self._sd_tam[k] ** 2))

    def fijar_presencia(self, delta_dow, rho_tam):
        """Efecto del día de la semana (7 valores, logit) y valor propio de la cadena por tamaño (3 valores)."""
        self.delta_dow, self.rho_tam = np.asarray(delta_dow, dtype=float), np.asarray(rho_tam, dtype=float)
        p = np.clip(self._p_presencia, 0.01, 0.999)
        rho = self.rho_tam[self._tam_idx]
        b = np.clip(p * (1 - rho), 0.01, 0.995)
        a = np.clip(b + rho, 0.01, 0.9995)
        self.p_pres, self.lg_a, self.lg_b = p, _logit(a), _logit(b)

    def _cargar_forma(self):
        """Forma de la tarifa (forma.py estimar y calibrar_forma.py): nivel por lane, coeficiente sobre el residuo de q2, memoria, escala por tamaño y correlación."""
        par = _leer("forma_param.csv")
        sd = pd.read_csv(INS / "forma_sd.csv").set_index("tamano").loc[TAMANOS]
        C = pd.read_csv(INS / "forma_corr.csv", index_col=0)
        niv = pd.read_csv(INS / "forma_lane.csv").set_index("lane").reindex(self.lane)
        ks = list(par["k"])
        return {"k": ks, "m": (niv[ks].to_numpy() + par["ajuste"].to_numpy()[None, :]).astype("float32"), "b": par["b"].to_numpy(dtype="float32"),
                "phi": par["phi"].to_numpy(dtype="float32"), "sd": (sd[ks].to_numpy() * par["escala"].to_numpy()[None, :]).astype("float32")[self._tam_idx],
                "Lc": np.linalg.cholesky(C.loc[ks, ks].to_numpy() + 1e-9 * np.eye(len(ks))).astype("float32")}

    # ───────── procesos ─────────
    @staticmethod
    def _ar(phi, innov):
        """AR(1) estacionario con varianza 1: z_t = phi·z_{t-1} + sqrt(1-phi²)·innov_t (innov: T x n, ya con la correlación deseada)."""
        z = np.empty_like(innov)
        z[0] = innov[0]
        s = np.sqrt(1 - phi ** 2)
        for t in range(1, len(z)):
            z[t] = phi * z[t - 1] + s * innov[t]
        return z

    def _hub_latente(self, rng, T, k, phi):
        return self._ar(phi, rng.standard_normal((T, len(phi))) @ self.L[k].T)

    def _forma(self, rng, T, r2):
        """d_k = log(q_k / q2) para todas las lane-días: nivel de la lane + b_k · r2 + escala · AR(1) correlacionado. Devuelve (T, lanes, 6)."""
        f = self.forma
        xi = rng.standard_normal((T, len(self.lane), len(f["k"])), dtype=np.float32) @ f["Lc"].T
        return f["m"][None] + f["b"][None, None, :] * r2[:, :, None].astype(np.float32) + f["sd"][None] * self._ar(f["phi"], xi)

    def _presencia(self, rng, T, dow):
        u = rng.random((T, len(self.lane)))
        pres = np.zeros((T, len(self.lane)), dtype=bool)
        pres[0] = u[0] < self.p_pres
        for t in range(1, T):
            d = self.delta_dow[dow[t]]
            prob = np.where(pres[t - 1], _expit(self.lg_a + d), _expit(self.lg_b + d))
            pres[t] = u[t] < prob
        return pres

    # ───────── simulación ─────────
    def simular(self, semilla, dias=30, calentamiento=20, fecha_inicio="2026-09-01", etiqueta="replica", con_lanes=True, u_tarifa=None, u_cargas=None, u_nivel=None):
        """Simula `calentamiento` + `dias` días que terminan en la ventana que empieza en `fecha_inicio`.
        Devuelve {"lanes": lane-día con cargas, "hubs": panel hub-día}. Los días de calentamiento llevan periodo "calentamiento"
        (el nivel regional reciente de metricas.py los necesita; hay que excluirlos al medir). Los parámetros del episodio que no se pasan
        (ni se fijaron con `fijar_episodio`) se sortean."""
        rng = np.random.default_rng(semilla)
        ut = u_tarifa if u_tarifa is not None else self.u_tarifa
        uc = u_cargas if u_cargas is not None else self.u_cargas
        un = u_nivel if u_nivel is not None else self.u_nivel
        if ut is None:
            ut = rng.random()
        if uc is None:
            uc = rng.random()
        if un is None:
            un = (rng.random(), rng.random())
        phi_own = {"tarifa": self.phi_propia["tarifa"][0] + ut * (self.phi_propia["tarifa"][1] - self.phi_propia["tarifa"][0]),
                   "cargas": self.phi_propia["cargas"][0] + uc * (self.phi_propia["cargas"][1] - self.phi_propia["cargas"][0])}
        T = dias + calentamiento
        fechas = pd.date_range(pd.Timestamp(fecha_inicio) - pd.Timedelta(days=calentamiento), periods=T)
        dow = fechas.dayofweek.to_numpy()
        NL, nh = len(self.lane), len(self.hubs)

        lat = {}
        for k, phi_hub, mu, s in [("cargas", self.phi_c_hub, self.mu_c, self.s_c), ("tarifa", self.phi_t_hub, self.mu_t, self.s_t)]:
            zo = self._hub_latente(rng, T, k, phi_hub)
            zd = self._hub_latente(rng, T, k, phi_hub)
            ein = rng.standard_normal((T, NL))
            own = self._ar(np.full(NL, phi_own[k]), ein)
            sd = self.sd[k]
            lat[k] = mu[None, :] + s[dow][:, None] + sd["origen"] * zo[:, self.oi] + sd["destino"] * zd[:, self.di] + sd["propia"] * own
        if not isinstance(un, str):          # un == "ninguno": sin cambio de nivel (nivel promedio del entrenamiento), para ajustar y comprobar
            lat["cargas"] = lat["cargas"] + self.cambio_nivel["cargas"][0] + un[0] * (self.cambio_nivel["cargas"][1] - self.cambio_nivel["cargas"][0])
            lat["tarifa"] = lat["tarifa"] + self.cambio_nivel["tarifa"][0] + un[1] * (self.cambio_nivel["tarifa"][1] - self.cambio_nivel["tarifa"][0])
        pres = self._presencia(rng, T, dow)
        cargas = np.maximum(1.0, np.rint(np.exp(lat["cargas"])))
        q2 = np.exp(lat["tarifa"])

        # panel de hubs: cargas salientes, tarifa ponderada por cargas, LTR (nivel + ruido) y camiones
        w = np.where(pres, cargas, 0.0)
        cs = np.stack([np.bincount(self.oi, weights=w[t], minlength=nh) for t in range(T)])
        qw = np.stack([np.bincount(self.oi, weights=w[t] * q2[t], minlength=nh) for t in range(T)])
        ltr = np.exp(self.mu_ltr + self.sd_ltr * rng.standard_normal((T, nh)))
        con = cs > 0
        H = pd.DataFrame({"fecha": np.repeat(fechas, nh), "origen": np.tile(self.hubs, T), "region_origen": np.tile(self.region_hub, T), "dow": np.repeat(dow, nh),
                          "cargas_salientes": cs.ravel(), "q2_pond": np.where(con, qw / np.where(con, cs, 1), np.nan).ravel(),
                          "ltr": ltr.ravel(), "camiones": np.where(con, cs / ltr, np.nan).ravel()})
        H["periodo"] = np.where(H["fecha"] < fechas[calentamiento], "calentamiento", etiqueta)
        H["log_cargas"] = np.log(H["cargas_salientes"].where(H["cargas_salientes"] > 0))
        H["log_ltr"] = np.log(H["ltr"])
        H["log_q2"] = np.log(H["q2_pond"])

        if not con_lanes:
            return {"lanes": None, "hubs": H}
        ti, li = np.nonzero(pres)
        d = self._forma(rng, T, lat["tarifa"] - self.mu_t[None, :])[ti, li].astype("float64")
        q2s = q2[ti, li]
        qs = q2s[:, None] * np.exp(d)          # columnas: mínimo, q1, q3, p90, máximo, media
        # orden mínimo <= q1 <= q2 <= q3 <= p90 <= máximo (la media no se ordena: en los datos puede quedar fuera)
        qs[:, 1] = np.minimum(qs[:, 1], q2s)
        qs[:, 2] = np.maximum(qs[:, 2], q2s)
        qs[:, 0] = np.minimum(qs[:, 0], qs[:, 1])
        qs[:, 3] = np.maximum(qs[:, 3], qs[:, 2])
        qs[:, 4] = np.maximum(qs[:, 4], qs[:, 3])
        Ld = pd.DataFrame({"fecha": fechas[ti], "lane": self.lane[li], "origin": self.origin[li], "destination": self.destination[li],
                           "region": self.region_lane[li], "dow": dow[ti], "load_availability": cargas[ti, li], "q2": q2s})
        for j, c in enumerate(self.forma["k"]):
            Ld[c] = qs[:, j]
        Ld["periodo"] = np.where(Ld["fecha"] < fechas[calentamiento], "calentamiento", etiqueta)
        Ld["x_car"] = np.log(Ld["load_availability"])
        Ld["y"] = np.log(Ld["q2"])
        return {"lanes": Ld, "hubs": H}


if __name__ == "__main__":
    # Comprobación rápida de que corre y de que la salida tiene sentido (no es la comprobación de fidelidad)
    import time
    import metricas as m
    t0 = time.time()
    g = GeneradorMercado()
    t1 = time.time()
    s = g.simular(semilla=1)
    print(f"construcción {t1 - t0:.1f} s; simulación de 50 días {time.time() - t1:.1f} s")
    L, H = s["lanes"], s["hubs"]
    v = L[L["periodo"] == "replica"]
    print("lane-días con cargas:", len(v), "| lanes:", v["lane"].nunique(), "| % lanes con cargas por día:", round(100 * len(v) / (30 * len(g.lane)), 1))
    print("cargas por lane-día: mediana", v["load_availability"].median(), "p90", v["load_availability"].quantile(0.9), "| q2 mediana", round(v["q2"].median(), 2))
    real = m.cargar_panel_hub()
    hr = H[H["periodo"] == "replica"].groupby("origen")["cargas_salientes"].mean()
    rr = real[real["periodo"] == "entrenamiento"].groupby("origen")["cargas_salientes"].mean()
    print("correlación (log) de cargas medias por hub, simulado frente a entrenamiento real:", round(np.corrcoef(np.log(hr.reindex(rr.index).clip(lower=1)), np.log(rr.clip(lower=1)))[0, 1], 3))
    print("nulos en el panel de hubs:", int(H[["cargas_salientes", "ltr"]].isna().sum().sum()))
