"""
tablas_generador.py
===================
Lo que el agente y las líneas base "saben" del mercado, con el generador en vez de los días reales de entrenamiento.

Con "datos", esas tablas se calculan promediando los días REALES de entrenamiento de cada día de la semana (MarketProcess
.estadisticas_dow, B2 y B3 sortean de ellos). Con "generador" se promedian DÍAS DE REFERENCIA: lane-días (escenario, día) del
banco de entrenamiento, `n_por_dow` por cada día de la semana, sorteados sin repetir con una semilla fija. Cada día de referencia
trae sus cargas, sus cuantiles de precio y el LTR de cada hub tal como los generó el escenario, así que el promedio sobre ellos
es la esperanza de la distribución del generador (la mezcla de todos los escenarios del banco), sin usar el índice ni el escenario.

Dos arreglos:
  · Las cargas y el LTR de un día de referencia ya son UN sorteo del generador: B3 usa el día tal cual como tablero (no vuelve a
    sortear una binomial negativa alrededor de una media) y no remuestrea sus precios (`variantes_precio` = 1).
  · El generador deja los cuantiles en cero en parte de las lane-días sin cargas (en los datos reales se usa el precio del día más
    cercano con cargas de la lane). Aquí, esas lane-días toman el precio medio de la lane en los días de referencia que sí tienen
    precio (cero si ninguno lo tiene: una lane que no mueve cargas).

La desviación del índice que normaliza la feature de índice del agente es la del banco de entrenamiento (`indice_std_194`: sobre los
194 hubs y los 30 días, la misma escala con la que se recorta el índice a N nodos), no la de los días reales.
"""
import os

import numpy as np

import config


def _tamano(ruta: str) -> int:
    if os.path.isdir(ruta):
        return sum(os.path.getsize(os.path.join(ruta, x)) for x in sorted(os.listdir(ruta)))
    return os.path.getsize(ruta) if os.path.exists(ruta) else 0


class TablasGenerador:
    """Días de referencia de un banco de entrenamiento (ver el módulo).

    Atributos (R = 7 · n_por_dow días de referencia, como mucho; N nodos):
      loads (R, N, N) int32 · cuant (R, N, N, 6) float32, sin ceros donde la lane tiene precio · ltr (R, N) float64
      dow (R,) · escenario (R,), dia (R,): de dónde salió cada día en el banco · dias_por_dow: 7 arreglos de índices en [0, R)
      indice_std: desviación del índice del banco · firma: huella (banco + sorteo) para los cachés
    """
    regimen = "entrenamiento"

    def __init__(self, banco, n_por_dow: int = None, semilla: int = None):
        n_por_dow = config.MARKET_REF_DIAS_POR_DOW if n_por_dow is None else int(n_por_dow)
        semilla = config.MARKET_REF_SEED if semilla is None else int(semilla)
        escenario, dia, dias_por_dow, ini = [], [], [], 0
        for k in range(7):
            s, d = np.nonzero(np.asarray(banco.dow) == k)
            if len(s) == 0:
                raise ValueError(f"{banco.ruta}: el banco no trae ningún día de la semana {k} (lunes = 0): no hay con qué "
                                 f"calcular las tablas de ese día de la semana")
            if len(s) > n_por_dow:
                sel = np.sort(np.random.default_rng((semilla, k)).choice(len(s), size=n_por_dow, replace=False))
                s, d = s[sel], d[sel]
            escenario.append(s), dia.append(d)
            dias_por_dow.append(np.arange(ini, ini + len(s)))
            ini += len(s)
        self.escenario, self.dia = np.concatenate(escenario), np.concatenate(dia)
        self.dias_por_dow = dias_por_dow
        self.dow = np.repeat(np.arange(7), [len(x) for x in dias_por_dow])
        self.loads = np.asarray(banco.loads[self.escenario, self.dia], dtype=np.int32)
        self.ltr = np.asarray(banco.ltr[self.escenario, self.dia], dtype=np.float64)
        self.cuant = self._con_precio(np.array(banco.cuant[self.escenario, self.dia], dtype=np.float32))
        self.indice_std = float(banco.indice_std_194 if banco.indice_std_194 is not None else np.std(np.asarray(banco.indice)))
        self.firma = repr(("tablas-generador-v1", banco.regimen, banco.n, _tamano(banco.ruta), n_por_dow, semilla))

    @staticmethod
    def _con_precio(cuant: np.ndarray) -> np.ndarray:
        """Las lane-días con los 6 cuantiles en cero toman el precio medio de la lane en los días con precio (0 si no tiene)."""
        con = (cuant > 0).any(axis=-1)                                        # (R, N, N)
        suma = np.zeros(cuant.shape[1:], dtype=np.float64)
        for a in range(0, len(cuant), 100):                                   # por bloques: a 194 nodos son GB
            suma += (cuant[a:a + 100] * con[a:a + 100, ..., None]).sum(axis=0, dtype=np.float64)
        medio = (suma / np.maximum(con.sum(axis=0), 1)[..., None]).astype(np.float32)
        for a in range(0, len(cuant), 100):
            bloque, falta = cuant[a:a + 100], ~con[a:a + 100]
            bloque[falta] = np.broadcast_to(medio, bloque.shape)[falta]
        return cuant

    @property
    def num_dias(self) -> int:
        return len(self.loads)


def cargar_tablas(num_nodes: int, carpeta=None) -> TablasGenerador:
    """Las tablas del banco de entrenamiento (régimen "entrenamiento") de `num_nodes` nodos en `carpeta` (config.BANCOS_DIR)."""
    from mercado.fuente_generador import BancoEscenarios, _ruta_existente
    from problem_data import orden_hubs
    banco = BancoEscenarios(_ruta_existente("entrenamiento", "train", num_nodes, carpeta),
                            nodos=orden_hubs()[:num_nodes], regimen="entrenamiento")
    return TablasGenerador(banco)
