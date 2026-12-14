"""
fuente_generador.py
===================
Fuente de mercado "generador" para los episodios del DRL: en vez de sortear el mercado de los días reales
(`MarketProcess.episodios`), cada episodio toma una ventana de días de un escenario de un BANCO generado con
mercado/generar_banco.py (en la GPU, con mercado/generador_gpu.py). Lo que sale del escenario: cargas,
cuantiles de precio, LTR, índice de mercado y día de la semana. La clave de los competidores se sortea aparte, con el
generador de torch del llamador, como en el modo "datos".

Hay UN banco por régimen y período, con los 194 hubs (mercado/generar_banco.py): una red de N nodos lee de él los primeros N
(`BancoEscenarios`), así que los bancos no dependen del tamaño de la red.

Qué banco usa cada período (config.BANCOS_DIR, `ruta_banco_unico`):
  train  escenarios de ENTRENAMIENTO (semillas 1 … K). Cada episodio sortea al azar un escenario del banco y un día de
         salida uniforme entre 0 y 30 − D (D = MARKET_DIAS_EPISODIO); toma los días salida … salida + D − 1.
  val    escenarios de validación (semillas desde 100001), uno por episodio, en orden, con el día de salida que trae el
         banco. Sin repetir: pedir más episodios que escenarios es un error.
  test   igual, con las semillas desde 200001.
La configuración "alterna" es una aproximación ajustada a septiembre y octubre (dentro de la muestra): solo se evalúa
con ella, nunca se entrena.

El `Escenarios` resultante usa los días de la ventana, no días absolutos: dia0 = 0, dia_max = D − 1, y trae `indice`
(B, D, N) y `dow` (B, D) del escenario. Solo lee el banco; no toca analisis_mercado/.

Uso (lo hace main.py):  adjuntar_fuente(market_process)   # lee config.FUENTE_MERCADO y config.REGIMEN_MERCADO
"""
import json
import os

import numpy as np
import torch

import config
from mercado.market_process import Escenarios
from problem_data import orden_hubs

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUENTES = ("datos", "generador")
REGIMENES = ("entrenamiento", "alterna")
PERIODOS = ("train", "val", "test")
_CLAVES = ("loads", "cuant", "ltr", "indice", "dow", "dia0")
RED_COMPLETA = 194                       # hubs de los bancos únicos
VERSION_BANCO = 4                        # 4: el generador en torch (mercado/generador_gpu.py); los bancos anteriores (numpy) se regeneran
_COMO_SE_GENERA = "python -m mercado.generar_banco --regimen {regimen} --periodo {periodo}   (deja {ruta} en el formato de carpeta)"


def ruta_banco(regimen: str, periodo: str, num_nodes: int, carpeta=None) -> str:
    """Ruta (.npz) del banco de ese régimen, período ("train", "val", "test") y número de nodos. El banco en carpeta
    (mercado/generar_banco.py) es la misma ruta sin la extensión y, si existe, es el que se usa."""
    carpeta = os.fspath(config.BANCOS_DIR if carpeta is None else carpeta)
    if not os.path.isabs(carpeta):
        carpeta = os.path.join(RAIZ, carpeta)
    return os.path.join(carpeta, f"banco_{regimen}_{periodo}_{num_nodes}nodos.npz")


def ruta_banco_unico(regimen: str, periodo: str, carpeta=None) -> str:
    """Ruta (.npz) del banco único de ese régimen y período, con los 194 hubs; el banco en carpeta es la misma ruta sin la extensión."""
    return ruta_banco(regimen, periodo, RED_COMPLETA, carpeta)


def _ruta_existente(regimen: str, periodo: str, num_nodes: int, carpeta=None) -> str:
    """El banco que lee una red de `num_nodes` nodos: el banco único de 194 nodos si existe; si no, uno de exactamente ese tamaño (en
    carpeta o .npz: el formato anterior y el de los tests). Si no hay ninguno, la ruta del banco único, que es el que hay que generar."""
    unico = ruta_banco_unico(regimen, periodo, carpeta)[:-len(".npz")]
    if os.path.isdir(unico):
        return unico
    npz = ruta_banco(regimen, periodo, num_nodes, carpeta)
    if os.path.isdir(npz[:-len(".npz")]):
        return npz[:-len(".npz")]
    return npz if os.path.exists(npz) else unico


class BancoEscenarios:
    """Un banco de escenarios (carpeta de mercado/generar_banco.py, o un .npz con las mismas claves) en memoria, listo para armar `Escenarios`.

    nodos   : los hub_id de los N nodos del DRL, en el orden de sus posiciones (problem_data.orden_hubs()[:N]). Un banco en carpeta
              puede tener más nodos (el banco único de 194): sus primeros N tienen que ser estos, y se leen solo esos. Un .npz tiene
              que tener exactamente estos.
    regimen : "entrenamiento" o "alterna"; el del banco tiene que coincidir.
    ram_max_gb : si `loads` y `cuant` recortados a N nodos caben en esos GB (por defecto config.BANCO_RAM_GB), se leen a la RAM una
              vez; si no, quedan como memmap y cada episodio lee del disco solo su ventana.
    """

    def __init__(self, ruta: str, nodos, regimen: str, ram_max_gb: float = None):
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"no existe el banco {ruta}. Se genera con: "
                                    + _COMO_SE_GENERA.format(regimen=regimen, ruta=ruta, nodos=len(nodos), periodo="<train|val|test>"))
        self.semilla, self.indice_std_194 = None, None
        grandes = {}
        if os.path.isdir(ruta):
            datos, grandes, self.semilla, self.indice_std_194 = self._abrir_carpeta(ruta, nodos, regimen)
        else:
            with np.load(ruta, allow_pickle=False) as z:
                falta = [k for k in (*_CLAVES, "nodos", "regimen") if k not in z.files]
                if falta:
                    raise ValueError(f"{ruta} no es un banco de escenarios (faltan {falta})")
                if str(z["regimen"]) != regimen:
                    raise ValueError(f"régimen: {ruta} es del régimen {str(z['regimen'])!r} y se pidió {regimen!r}")
                if not np.array_equal(z["nodos"], np.asarray(nodos)):
                    raise ValueError(f"nodos: {ruta} se generó con otros nodos u otro orden que los N = {len(nodos)} del DRL "
                                     f"(problem_data.orden_hubs()[:N])")
                datos = {k: z[k] for k in _CLAVES}
                if "semilla" in z.files:
                    self.semilla = z["semilla"]
        ram_max = config.BANCO_RAM_GB if ram_max_gb is None else ram_max_gb
        if grandes and sum(datos[k].size * datos[k].dtype.itemsize for k in grandes) <= ram_max * 1e9:
            for k in grandes:
                datos[k] = self._a_ram(datos[k])
            grandes = {}
        n, D, N = datos["loads"].shape[:3]
        esperado = {"loads": (n, D, N, N), "cuant": (n, D, N, N, 6), "ltr": (n, D, N), "indice": (n, D, N),
                    "dow": (n, D), "dia0": (n,)}
        for k, forma in esperado.items():
            if datos[k].shape != forma:
                raise ValueError(f"{ruta}: {k} tiene forma {datos[k].shape} y debía ser {forma}")
        # El banco en carpeta se validó al generarlo (cada escenario antes de escribirse): aquí no se lee entero (puede ser de decenas de GB).
        for ini in range(0, n if not grandes else 0, 256):       # por bloques: el banco .npz puede ser de varios GB
            if (datos["loads"][ini:ini + 256] < 0).any():
                raise ValueError(f"{ruta}: hay cargas negativas")
            if (np.diff(datos["cuant"][ini:ini + 256], axis=-1) < 0).any():
                raise ValueError(f"{ruta}: los cuantiles no están ordenados")
        self.ruta, self.regimen, self.n, self.dias, self.num_nodes = ruta, regimen, n, D, N
        self.nodos = np.asarray(nodos)
        # numpy (para inspeccionarlo) y torch comparten memoria; el banco vive en la CPU y solo la ventana pasa al dispositivo.
        # Con el banco en carpeta, loads y cuant son memmap (se leen del disco solo las ventanas de cada episodio).
        self.loads, self.ltr, self.indice, self.dow, self.dia0 = (datos[k] for k in ("loads", "ltr", "indice", "dow", "dia0"))
        self.cuant = datos["cuant"]
        self._t = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in datos.items() if k not in grandes}
        self._tg = {}                                          # copia de `_t` en cada dispositivo CUDA que lo pide (ver `_tensores`)

    @staticmethod
    def _a_ram(v: np.ndarray, bloque: int = 16) -> np.ndarray:
        """Copia en la RAM (por bloques de escenarios) un arreglo, p. ej. el recorte a N nodos de un memmap."""
        out = np.empty(v.shape, dtype=v.dtype)
        for a in range(0, len(v), bloque):
            out[a:a + bloque] = v[a:a + bloque]
        return out

    @staticmethod
    def _abrir_carpeta(ruta: str, nodos, regimen: str) -> tuple:
        """(datos, claves leídas con memmap, semillas, desviación del índice de la red completa) de un banco en carpeta, recortado a
        los primeros len(nodos) nodos: `loads` y `cuant` son vistas del memmap; el resto se lee entero."""
        meta = json.load(open(os.path.join(ruta, "meta.json")))
        if meta.get("version", 0) != VERSION_BANCO:
            raise ValueError(f"{ruta} es de la versión {meta.get('version', 0)} del banco y esta es la {VERSION_BANCO} (generador en torch): "
                             f"bórralo y vuelve a generarlo con `python -m mercado.generar_banco`")
        if meta["regimen"] != regimen:
            raise ValueError(f"régimen: {ruta} es del régimen {meta['regimen']!r} y se pidió {regimen!r}")
        N = len(nodos)
        if meta["nodos"][:N] != [int(x) for x in nodos] or len(meta["nodos"]) < N:
            raise ValueError(f"nodos: {ruta} se generó con otros nodos u otro orden que los primeros N = {N} del DRL "
                             f"(problem_data.orden_hubs()[:N])")
        grandes = ("loads", "cuant")
        datos = {}
        for k in _CLAVES:
            a = np.load(os.path.join(ruta, f"{k}.npy"), mmap_mode="r" if k in grandes else None)
            datos[k] = a[:, :, :N, :N] if k in grandes else a[..., :N] if k in ("ltr", "indice") else a
        return datos, {k: True for k in grandes}, np.load(os.path.join(ruta, "semilla.npy")), float(meta["indice_std_194"])

    def _tensores(self, dev: torch.device) -> dict:
        """Los arreglos del banco que se leen con tensores, en el dispositivo del sorteo: en la GPU, si el banco entero está en la RAM y cabe
        en config.BANCO_GPU_GB, una copia en la GPU (una vez), y la ventana de cada update se arma allí, sin pasar por la CPU; si no, `_t` (CPU)."""
        if dev.type != "cuda" or "loads" not in self._t or "cuant" not in self._t:
            return self._t
        if dev not in self._tg:
            pesa = sum(v.numel() * v.element_size() for v in self._t.values())
            self._tg[dev] = {k: v.to(dev) for k, v in self._t.items()} if pesa <= config.BANCO_GPU_GB * 1e9 else self._t
        return self._tg[dev]

    def _ventana(self, k: str, e: torch.Tensor, d0: torch.Tensor, num_dias: int, tt: dict = None) -> torch.Tensor:
        """(B, num_dias, ...) del arreglo `k`: los días d0 … d0 + num_dias − 1 del escenario e de cada episodio (`e` y `d0` en el
        dispositivo de `tt`, los arreglos del banco: `_t` o su copia en la GPU)."""
        tt = self._t if tt is None else tt
        if k in tt:
            return tt[k][e[:, None], d0[:, None] + torch.arange(num_dias, device=e.device)[None, :]]
        mm = getattr(self, k)                                      # memmap: se leen solo las ventanas pedidas
        out = np.empty((len(e), num_dias) + mm.shape[2:], dtype=mm.dtype)
        for b, (s, d) in enumerate(zip(e.tolist(), d0.tolist())):
            out[b] = mm[s, d:d + num_dias]
        return torch.from_numpy(out)

    def escenarios(self, B: int, num_dias: int, generator: torch.Generator, salida: Escenarios = None,
                   orden: bool = False) -> Escenarios:
        """`Escenarios` de B episodios en el dispositivo de `generator`, cada uno una ventana de `num_dias` días seguidos de
        un escenario del banco.

        orden=False (entrenamiento): escenario uniforme entre los del banco y día de salida uniforme entre 0 y
                 dias − num_dias, sorteados con `generator`.
        orden=True  (validación y prueba): el episodio b es el escenario b, con el día de salida que trae el banco
                 (recortado para que quepan los `num_dias`); no se repite ninguno.
        La clave de los competidores se sortea al final con `generator`, igual que `MarketProcess.sortear_escenarios` (días reales).
        salida : un Escenarios de la misma forma, de esta fuente, cuyos tensores se sobrescriben (y se devuelve él mismo);
                 el sorteo es el mismo con y sin `salida`."""
        dev = generator.device
        if num_dias > self.dias:
            raise ValueError(f"se piden {num_dias} días por episodio y los escenarios del banco tienen {self.dias} (los bancos de "
                             f"validación y prueba guardan solo config.MARKET_DIAS_EPISODIO días: si cambió, regenéralos)")
        tt = self._tensores(dev)
        donde = dev if tt is not self._t else torch.device("cpu")       # dónde se indexa: la GPU con el banco allí, si no la CPU
        if orden:
            if B > self.n:
                raise ValueError(f"se piden {B} episodios y el banco {self.ruta} tiene {self.n} escenarios (sin repetir); "
                                 f"genera más escenarios o pide menos episodios")
            e = torch.arange(B, device=donde)
            d0 = torch.clamp(tt["dia0"][:B], max=self.dias - num_dias)
        else:
            e = torch.randint(0, self.n, (B,), generator=generator, device=dev).to(donde)
            d0 = torch.randint(0, self.dias - num_dias + 1, (B,), generator=generator, device=dev).to(donde)
        ventana = {k: self._ventana(k, e, d0, num_dias, tt) for k in ("loads", "cuant", "ltr", "indice", "dow")}   # días d0 … d0 + D − 1
        if salida is None:
            clave = torch.randint(0, 2 ** 32, (B, 2), generator=generator, device=dev, dtype=torch.long)
            return Escenarios(**{k: v.to(dev) for k, v in ventana.items()}, clave=clave,
                              dia0=torch.zeros(B, dtype=torch.long, device=dev), dia_max=num_dias - 1)
        if salida.indice is None or salida.loads.shape != ventana["loads"].shape or salida.dia_max != num_dias - 1:
            raise ValueError(f"`salida` es de {tuple(salida.loads.shape)} hasta el día {salida.dia_max}"
                             f"{' (de la fuente de datos)' if salida.indice is None else ''}, no de "
                             f"{tuple(ventana['loads'].shape)} del banco")
        for k, v in ventana.items():
            getattr(salida, k).copy_(v)
        torch.randint(0, 2 ** 32, (B, 2), generator=generator, out=salida.clave)
        salida.dia0.zero_()
        return salida


def adjuntar_fuente(market, fuente: str = None, regimen: str = None, carpeta=None, tablas: str = None) -> None:
    """Fija de dónde salen los episodios de `market` (un MarketProcess): "datos" (los días reales, sin cambios) o "generador"
    (bancos de escenarios del régimen indicado). Por defecto, config.FUENTE_MERCADO y config.REGIMEN_MERCADO. Los bancos se
    leen del disco la primera vez que se usa cada período.

    tablas: de dónde salen las tablas que el agente y las líneas base saben del mercado (mercado/tablas_generador.py): "datos" (los
    días reales de entrenamiento) o "generador" (días de referencia del banco de entrenamiento del régimen "entrenamiento", también
    cuando los episodios son del régimen "alterna": el agente se entrena y se evalúa con lo mismo). Por defecto, config.TABLAS_MERCADO
    y, si está vacío, la misma que `fuente`. Para evaluar en días reales un agente entrenado con el generador: fuente="datos",
    tablas="generador"."""
    fuente = config.FUENTE_MERCADO if fuente is None else fuente
    regimen = config.REGIMEN_MERCADO if regimen is None else regimen
    if fuente not in FUENTES:
        raise ValueError(f"fuente de mercado desconocida: {fuente!r} (usa {' o '.join(FUENTES)})")
    if regimen not in REGIMENES:
        raise ValueError(f"régimen desconocido: {regimen!r} (usa {' o '.join(REGIMENES)})")
    tablas = (config.TABLAS_MERCADO or fuente) if tablas is None else tablas
    if tablas not in FUENTES:
        raise ValueError(f"tablas de mercado desconocidas: {tablas!r} (usa {' o '.join(FUENTES)})")
    market.fuente = None if fuente == "datos" else dict(regimen=regimen, carpeta=carpeta, bancos={})
    market.fuente_tablas = None if tablas == "datos" else dict(carpeta=carpeta, ref=None)       # las tablas se leen al usarlas


def banco_del_periodo(market, periodo: str) -> BancoEscenarios:
    """El banco del período con la fuente "generador" de `market` (lo lee la primera vez)."""
    if periodo not in PERIODOS:
        raise ValueError(f"período desconocido: {periodo!r} (usa {', '.join(PERIODOS)})")
    f = market.fuente
    if f["regimen"] == "alterna" and periodo == "train":
        raise ValueError("la configuración alterna es solo para evaluar (val, test): no se entrena con ella")
    if periodo not in f["bancos"]:
        f["bancos"][periodo] = BancoEscenarios(_ruta_existente(f["regimen"], periodo, market.num_nodes, f["carpeta"]),
                                               nodos=orden_hubs()[:market.num_nodes], regimen=f["regimen"])
    return f["bancos"][periodo]


def firma_fuente(market) -> tuple:
    """Lo que identifica la fuente "generador" de `market` para los cachés de evaluación: el régimen y el tamaño en disco
    de cada banco (crece si se amplía el banco)."""
    f = market.fuente
    def tam(p):
        r = _ruta_existente(f["regimen"], p, market.num_nodes, f["carpeta"])
        if os.path.isdir(r):
            return sum(os.path.getsize(os.path.join(r, x)) for x in sorted(os.listdir(r)))
        return os.path.getsize(r) if os.path.exists(r) else None

    return ("generador", f["regimen"], tuple((p, tam(p)) for p in PERIODOS))


def bancos_necesarios(fuente: str, regimen: str, tablas: str, periodos) -> list:
    """[(régimen, período)] de los bancos que necesita una corrida: los `periodos` de la fuente "generador" y, con las tablas del
    generador, el banco de entrenamiento del régimen "entrenamiento" (de ahí salen los días de referencia, también cuando se evalúa
    en "alterna" o en días reales)."""
    pares = [(regimen, p) for p in periodos] if fuente == "generador" else []
    if tablas == "generador":
        pares.append(("entrenamiento", "train"))
    return list(dict.fromkeys(pares))


def verificar_bancos(num_nodos, fuente: str = None, regimen: str = None, tablas: str = None, carpeta=None,
                     entrenar: bool = True, periodos=None, generar: bool = False) -> None:
    """Comprueba, ANTES de borrar o entrenar nada, que están los bancos que la corrida va a leer, para cada tamaño de `num_nodos` (un
    entero o una lista): FileNotFoundError con todos los que faltan y cómo generarlos; ValueError si un banco en carpeta está
    incompleto o es de otros nodos, o si se pide el período "train" de la configuración "alterna" (solo evalúa). Los valores por
    defecto son los de config (como `adjuntar_fuente`). Con "datos" y sin tablas del generador no se necesita ningún banco.

    periodos: los períodos de `fuente` que se leen. Por defecto, los de entrenar (entrenamiento, validación y prueba) o los de evaluar
    solo la prueba (entrenar=False).
    generar: en vez de fallar, genera los bancos únicos (194 nodos, tamaños de config.BANCO_ESCENARIOS) que faltan, todos en una sola
    pasada (en la GPU) y sirven a todos los tamaños de `num_nodos`.
    Uno completo de otro régimen, período o número de escenarios sigue siendo un error (no se sobrescribe)."""
    fuente = config.FUENTE_MERCADO if fuente is None else fuente
    regimen = config.REGIMEN_MERCADO if regimen is None else regimen
    tablas = (config.TABLAS_MERCADO or fuente) if tablas is None else tablas
    periodos = tuple(periodos) if periodos is not None else (("train", "val", "test") if entrenar else ("test",))
    if fuente == "generador" and regimen == "alterna" and "train" in periodos:
        raise ValueError("la configuración alterna es solo para evaluar: no se entrena con ella (REGIMEN_MERCADO=entrenamiento)")
    tamanos = [int(num_nodos)] if isinstance(num_nodos, (int, np.integer)) else [int(n) for n in num_nodos]
    pares = bancos_necesarios(fuente, regimen, tablas, periodos)
    if generar:        # el banco único de cada (régimen, período) que falta para alguno de los tamaños, en una sola pasada
        from mercado import generar_banco as gb            # import aquí: generar_banco importa este módulo
        lote = [(reg, periodo, None) for reg, periodo in pares
                if not all(os.path.exists(_ruta_existente(reg, periodo, N, carpeta)) for N in tamanos)]
        if lote:
            print(f"[bancos] a generar: {len(lote)}", flush=True)
            gb.generar_bancos(lote, carpeta=carpeta)
    faltan = {}
    for N in tamanos:
        for reg, periodo in pares:
            ruta = _ruta_existente(reg, periodo, N, carpeta)
            if not os.path.exists(ruta):
                faltan[ruta] = (reg, periodo)
            elif os.path.isdir(ruta):                              # incompleto o de otros hubs: se dice ahora, no al entrenar
                BancoEscenarios._abrir_carpeta(ruta, orden_hubs()[:N], reg)
    if faltan:
        detalle = "\n".join(f"  {os.path.basename(r)}   →   python -m mercado.generar_banco --regimen {reg} --periodo {p}"
                            for r, (reg, p) in faltan.items())
        raise FileNotFoundError(f"faltan bancos de escenarios (config.BANCOS_DIR):\n{detalle}")
