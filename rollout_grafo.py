"""
rollout_grafo.py
================
Rollout de entrenamiento (muestreado + greedy del self-critical, 2B filas) con CADA PASO capturado en un CUDA graph
(config.ROLLOUT_GRAFO). Mismo resultado que am_training._rollout; lo que cambia es cuánto trabajo hace la CPU.

Por qué
-------
El rollout con solo el tronco compilado (am_training._AceleradorRollout) queda lejos de su piso de cómputo: cada paso
del loop sincroniza para saber qué filas siguen activas y después lanza desde Python ~150 kernels (gathers, muestreo,
cabeza de precio, escrituras de las transiciones, dos funciones compiladas con sus guardas), con la GPU parada mientras
tanto; y la mitad de los pasos son de la cola (menos de 128 filas activas), que cuestan lo mismo que uno lleno.

Cómo
----
El paso entero —compactación de las filas activas, features, red del actor, muestreo, cabeza de precio, env.step, escritura
de las transiciones en buffers fijos y el conteo de activas— se graba una vez por cubeta (múltiplos de CUBETA_ROLLOUT filas) y en
cada paso se relanza con una sola llamada. A la CPU solo vuelve el número de filas activas (para elegir la cubeta del
paso siguiente); como ese número no crece, la cubeta siempre alcanza.

  · Compactación sin sincronizar: argsort estable de ~activa ⇒ las activas primero, en orden de fila (las muestreadas,
    filas < B, antes que las greedy). Se toman las primeras `cubeta` filas; las que sobran están inactivas y su acción
    no se aplica (el entorno ya les da una opción ficticia válida, así que la red no ve filas sin opciones).
  · Estado del entorno en direcciones fijas: el entorno es una copia propia (la validación reinicia el compartido con otro
    número de filas). Tras cada reset, sus tensores se copian a buffers fijos, y el paso grabado termina copiando el
    estado nuevo a esos mismos buffers. Los escenarios del update también van en tensores fijos: una copia propia o, con
    copiar_escenarios=False (el entrenamiento), los mismos del llamador, que sortea siempre en ellos. Las filas del greedy
    comparten el escenario de su episodio (env.reset con copias=2).
  · El crítico no está en el paso: V(s) no decide nada y se calcula al terminar el rollout (am_training._valores).
  · Transiciones: se escriben en buffers planos de `cap` filas (+1 de descarte) en la posición offset + rango, con el
    offset en la GPU. El orden es el de _rollout (paso, después episodio), así que da lo mismo. Si un update tiene más
    transiciones que `cap`, se agrandan los buffers, se vuelve a grabar y se repite el rollout de ese update.
  · Muestreo: Gumbel-max (argmax(logits + G), con G = −log E y E ~ Exp(1)), la misma distribución que Categorical.sample.
    Es otra secuencia del RNG que la de _rollout, así que la trayectoria muestreada no es la misma con la misma semilla
    (sí la distribución). `ruido` = 0 vuelve todo argmax (la verificación y los tests lo usan).
  · Verificación al grabar (solo GPU): con ruido 0 corre el rollout sin grabar y después con los grafos sobre el mismo
    estado inicial, y los compara episodio por episodio (episodios_distintos): mismas acciones, pasos y banderas, y los
    mismos flotantes salvo redondeo. Acepta hasta VERIF_MAX_FRAC_EPISODIOS (5 %) de episodios distintos, porque un
    casi-empate del argmax en fp16 cambia un episodio entero sin que la grabación esté mal. Si se pasa (o la captura
    falla), lanza un error, am_training libera la memoria del intento (liberar) y sigue con el rollout sin grabar.

Sin GPU (`capturar=False`, los tests en CPU) corre el mismo paso sin grabar: misma lógica, mismos buffers.
"""

import copy
from dataclasses import replace

import numpy as np
import torch

from config import CUBETA_ROLLOUT
from model.encoder import COT_COLS
from routing_env import OPCION_VACIO
from greedy_rollout import construir_features

_CAMPOS_ENV = ("reward", "raw", "done", "time_violation", "viajo", "cotizo", "gano")
_CAMPOS_ESC = ("loads", "clave", "ltr", "cuant", "dia0")


def _campos_esc(escenarios) -> tuple:
    """Los campos tensor del Escenarios que se copian a los buffers fijos: los de siempre y, con la fuente "generador"
    (que trae el índice y el día de la semana del escenario), también `indice` y `dow`."""
    return _CAMPOS_ESC + tuple(c for c in ("indice", "dow") if getattr(escenarios, c) is not None)
_SALIDAS_RED = ("log_prob", "value")

# Grafos descartados (verificación fallida, captura a medias o regrabación por desborde): se mantienen vivos hasta el
# final del proceso para que su pool de memoria no se libere. cuBLAS guarda su workspace por (handle, stream) y la
# primera captura que hace un matmul lo crea DENTRO del pool de esa captura; las capturas siguientes (en el mismo stream
# de captura) graban el puntero a ese workspace. Si el pool del primer grafo se liberara y torch.compile
# (reduce-overhead) vaciara después los workspaces de cuBLAS, los grafos nuevos leerían memoria desmapeada (CUDA error:
# unspecified launch failure en el replay). Costo: la memoria de esos grafos (una vez por corrida, solo si fallan).
_GRAFOS_DESCARTADOS = []


# Verificación al grabar: fracción máxima de episodios que pueden diferir del rollout sin grabar. Con ruido 0 todo es
# argmax, y la red en fp16 dentro y fuera de la captura puede redondear distinto (ver episodios_distintos): un casi-empate entre dos
# destinos o niveles que cambia de lado cambia ESE episodio entero (su largo, y con él el total de transiciones), sin que
# la grabación esté mal. Una grabación rota (estado que no se copia, buffer equivocado) cambia casi todos los episodios.
VERIF_MAX_FRAC_EPISODIOS = 0.05


def episodios_distintos(ref: dict, tr: dict, n_ep: int, largo: int, rg_ref=None, rg=None,
                        bloque: int = 1024) -> tuple:
    """Compara dos rollouts episodio por episodio (cada transición está en (ep, t), único por episodio). Devuelve
    (episodios distintos, filas greedy distintas, claves con alguna diferencia). Un episodio es distinto si tiene otros
    pasos o algún valor distinto: enteros y booleanos (acciones, pasos, banderas) idénticos; flotantes iguales salvo
    redondeo (un kernel con atómicos o cuBLAS en el stream de la captura pueden redondear distinto sin que la grabación
    esté mal); las salidas de la red (log π y V) con la tolerancia de fp16, porque la red compilada dentro y fuera de
    la captura puede elegir otro algoritmo de cuBLAS y mover log π en ~1e-2 con las mismas acciones.

    Memoria: solo un índice (n_ep, largo) de la fila de cada (ep, t) en cada rollout; los valores se comparan de a
    `bloque` pares de filas. Con 75 nodos un arreglo denso (n_ep × largo filas por clave) no cabría en la GPU (las
    aristas solas: 700 × 95 × 75 × 75 × 6 valores)."""
    if set(ref) != set(tr):
        return n_ep, (0 if rg_ref is None else n_ep), sorted(set(ref) ^ set(tr))

    def indice(d):
        pos = d["ep"].long() * largo + d["t"].long()
        fila = torch.full((n_ep * largo,), -1, dtype=torch.long, device=pos.device)
        fila[pos] = torch.arange(pos.numel(), device=pos.device)
        return fila.view(n_ep, largo)

    ia, ib = indice(ref), indice(tr)
    malo = ((ia >= 0) != (ib >= 0)).any(1)
    ambos = (ia >= 0) & (ib >= 0)         # los valores se comparan donde los dos rollouts tienen ese paso
    ep_par = ambos.nonzero()[:, 0]        # episodio de cada par de filas
    fa, fb = ia[ambos], ib[ambos]
    claves = []
    for k in ref:
        x, y = ref[k], tr[k]
        if x.shape[1:] != y.shape[1:] or x.dtype != y.dtype:
            claves.append(k)
            malo[:] = True
            continue
        dif = torch.zeros(fa.numel(), dtype=torch.bool, device=fa.device)
        for ini in range(0, fa.numel(), bloque):
            u, v = x[fa[ini:ini + bloque]], y[fb[ini:ini + bloque]]
            if u.dtype.is_floating_point:
                rtol, atol = (2e-2, 2e-2) if k in _SALIDAS_RED else (1e-3, 1e-4)
                d = ~torch.isclose(u, v, rtol=rtol, atol=atol, equal_nan=True)
            else:
                d = u != v
            dif[ini:ini + bloque] = d.reshape(d.shape[0], -1).any(1)
        if bool(dif.any()):
            claves.append(k)
            malo[ep_par[dif]] = True
    n_rg = 0
    if rg_ref is not None:
        n_rg = int((~torch.isclose(rg_ref, rg, rtol=1e-3, atol=1e-4, equal_nan=True)).sum())
    return int(malo.sum()), n_rg, claves


class DesbordeTransiciones(Exception):
    """El update tuvo más transiciones que los buffers (se agrandan y se repite el rollout)."""


def _gumbel(x: torch.Tensor) -> torch.Tensor:
    """Ruido de Gumbel de la forma de `x` (float32): argmax(logits + G) ~ Categorical(logits). E se acota lejos de 0
    para que G sea finito (con ruido 0 el producto da 0, no NaN)."""
    return -torch.log(torch.empty_like(x).exponential_().clamp_min(1e-30))


def decidir(decoder, h_t, glimpse, emb, logits, opciones, cot, es_muestra, ruido) -> tuple:
    """(destino, opción, log π(j, o)) de cada fila: las filas con es_muestra samplean (Gumbel-max, escalado por `ruido`)
    y las demás toman el argmax, como decoder.muestrear_mixto; log π se calcula para todas (se guarda el de las
    muestreadas). Sin sincronizaciones ni formas que dependan de los datos: se puede grabar."""
    c = logits.shape[0]
    filas = torch.arange(c, device=logits.device)
    lg = logits.float()
    destino = torch.where(es_muestra, (lg + ruido * _gumbel(lg)).argmax(-1), lg.argmax(-1))
    validas = opciones[filas, destino]
    lo = decoder.precio(h_t, glimpse, emb[filas, destino], cot[filas, destino]).float()
    lo = lo.masked_fill(~validas, float("-inf"))
    opcion = torch.where(es_muestra, (lo + ruido * _gumbel(lo)).argmax(-1), lo.argmax(-1))
    log_prob = lg.log_softmax(-1)[filas, destino] + lo.log_softmax(-1)[filas, opcion]
    return destino, opcion, log_prob


class RolloutGrafo:
    """Rollout de entrenamiento de B episodios (+ B greedy con `con_greedy`) con el paso grabado en CUDA graphs.

    env      : VectorRoutingEnv del entrenamiento (se usa una copia propia).
    entradas : EntradasAgente de ese entorno.
    B        : episodios muestreados por update (fijo: las grabaciones dependen de las formas).
    capturar : None ⇒ graba si el entorno está en CUDA. False ⇒ corre el mismo paso sin grabar (CPU, tests).
    compilar : torch.compile (inductor, sin CUDA graphs propios) de las features, env.step y el tronco de la red, que
               después quedan dentro de la grabación. backend: el de torch.compile (los tests usan "aot_eager").
    cap      : filas de los buffers de transiciones (None ⇒ B × min(max_steps, 24); crece sola si no alcanza).
    ruido    : escala del ruido de Gumbel de las filas muestreadas (1 = muestrear; 0 = argmax, para los tests).
    copiar_escenarios : True ⇒ los escenarios de cada rollout se copian a tensores propios. False ⇒ las grabaciones leen
               los del primer rollout y los siguientes tienen que llegar en esos mismos tensores
               (market_process.sortear_escenarios(..., salida=...)): sin la segunda copia en memoria.
    """

    def __init__(self, env, entradas, B: int, con_greedy: bool = True, capturar: bool = None, compilar: bool = True,
                 backend: str = "inductor", cubeta: int = CUBETA_ROLLOUT, cap: int = None, ruido: float = 1.0,
                 copiar_escenarios: bool = True):
        from am_training import _FEATS, _a_guardar, _autocast, _tronco_politica, _valores
        self._autocast, self._a_guardar, self._valores = _autocast, _a_guardar, _valores
        self.copiar_escenarios = bool(copiar_escenarios)
        self.env = copy.copy(env)
        self.entradas = entradas
        self.B, self.con_greedy = int(B), bool(con_greedy)
        self.n = 2 * self.B if con_greedy else self.B
        self.dev = env.device
        self.capturar = (self.dev.type == "cuda") if capturar is None else bool(capturar)
        if self.capturar and self.dev.type != "cuda":
            raise ValueError("capturar=True necesita el entorno en CUDA")
        self.cubeta = int(cubeta)
        self.cap = int(cap) if cap is not None else self.B * min(self.env.max_steps, 24)
        self.claves = _FEATS + ("opciones", "current_node")
        self.escala_ruido = float(ruido)
        self.compilar = bool(compilar)
        if compilar:
            op = {} if backend == "inductor" else {"backend": backend}
            self.features = torch.compile(construir_features, dynamic=False, **op)
            self.paso_env = torch.compile(self.env.step, dynamic=False, **op)
            self.tronco = torch.compile(_tronco_politica, **op)        # forma fija y después batch simbólico
        else:
            self.features, self.paso_env, self.tronco = construir_features, self.env.step, _tronco_politica
        self.estado = None          # nombre del atributo del entorno → buffer fijo
        self.buf = {}               # transiciones: clave → (cap + 1, ...)
        self.grafos = {}            # cubeta → torch.cuda.CUDAGraph
        self._modelo = None         # (agent, critic, amp) con que se grabaron los grafos
        self._pool = None
        self.verificado = False

    # ── Tamaños ───────────────────────────────────────────────────────────────

    def _cubeta_de(self, n_activas: int) -> int:
        return min(self.n, -(-n_activas // self.cubeta) * self.cubeta)

    def cubetas(self) -> list:
        return sorted({self._cubeta_de(k) for k in range(1, self.n + 1)}, reverse=True)

    # ── Estado fijo ───────────────────────────────────────────────────────────

    def _reset(self, escenarios, start_nodes) -> tuple:
        copias = 2 if self.con_greedy else 1
        if self.con_greedy:
            start_nodes = np.concatenate([np.asarray(start_nodes), np.asarray(start_nodes)])
        args = (escenarios, start_nodes, copias)
        return self.env.reset(*args), args

    def _inicializar(self, args_reset) -> torch.Tensor:
        """Identifica el estado por episodio del entorno (los tensores que un reset reemplaza) y crea sus buffers fijos,
        el Escenarios fijo y los contadores. Las referencias del primer reset se conservan hasta comparar (si se liberaran,
        un tensor nuevo podría reusar su id). Devuelve las máscaras del segundo reset."""
        env = self.env
        antes = {k: v for k, v in vars(env).items() if isinstance(v, torch.Tensor)}
        masks = env.reset(*args_reset)
        nombres = [k for k, v in vars(env).items() if isinstance(v, torch.Tensor) and antes.get(k) is not v]
        del antes
        self.estado = {k: getattr(env, k).clone() for k in nombres}
        self._constantes = {k: v for k, v in vars(env).items() if isinstance(v, torch.Tensor) and k not in self.estado}
        m = args_reset[0]
        c = (lambda x: x.clone()) if self.copiar_escenarios else (lambda x: x)
        self.escenarios = replace(m, **{campo: c(getattr(m, campo)) for campo in _campos_esc(m)})
        self.masks = masks.clone()
        z = lambda *s, dtype=torch.long: torch.zeros(*s, dtype=dtype, device=self.dev)
        self.t, self.offset = z(1), z(1)
        self.r_greedy = z(self.B, dtype=torch.float32)
        self.ruido = torch.full((1,), self.escala_ruido, dtype=torch.float32, device=self.dev)
        self.n_host = torch.zeros(1, dtype=torch.long, pin_memory=self.dev.type == "cuda")
        return masks

    def _revisar_atributos(self) -> None:
        """Tras pasos sin grabar: todo tensor del entorno es un buffer fijo del estado o una constante de siempre. Un
        atributo nuevo que env.step reasignara sin estar en el estado quedaría, al grabar, en la memoria del grafo."""
        for k, v in vars(self.env).items():
            if isinstance(v, torch.Tensor) and v is not self.estado.get(k, self._constantes.get(k)):
                raise RuntimeError(f"RolloutGrafo: el atributo {k} del entorno no está en los buffers fijos")

    def _cargar(self, masks, escenarios) -> None:
        """Copia el estado recién reiniciado (y los escenarios del update) a los buffers fijos y deja el entorno apuntando a
        ellos; pone en cero los contadores."""
        env = self.env
        for k, b in self.estado.items():
            b.copy_(getattr(env, k))
            setattr(env, k, b)
        if escenarios.dia_max != self.escenarios.dia_max or escenarios.loads.shape != self.escenarios.loads.shape:
            raise ValueError("RolloutGrafo: los escenarios cambiaron de forma o de último día (las grabaciones son fijas)")
        if (self.escenarios.indice is None) != (escenarios.indice is None):
            raise ValueError("RolloutGrafo: los escenarios cambiaron de fuente (datos / generador)")
        for c in _campos_esc(self.escenarios):
            fijo, nuevo = getattr(self.escenarios, c), getattr(escenarios, c)
            if nuevo is fijo:
                continue
            if not self.copiar_escenarios:
                raise ValueError(f"RolloutGrafo(copiar_escenarios=False): los escenarios ({c}) llegaron en otros "
                                 "tensores; sortéalos con sortear_escenarios(..., salida=los del primer rollout)")
            fijo.copy_(nuevo)
        env._escenarios = self.escenarios
        self.masks.copy_(masks)
        self._contadores_a_cero()

    def _contadores_a_cero(self) -> None:
        self.t.zero_()
        self.offset.zero_()
        self.r_greedy.zero_()

    def _foto(self) -> dict:
        return {"estado": {k: b.clone() for k, b in self.estado.items()}, "masks": self.masks.clone()}

    def _restaurar(self, foto: dict) -> None:
        for k, b in self.estado.items():
            b.copy_(foto["estado"][k])
            setattr(self.env, k, b)
        self.masks.copy_(foto["masks"])
        self._contadores_a_cero()

    # ── El paso (lo que se graba) ─────────────────────────────────────────────

    def _escribir(self, clave: str, pos: torch.Tensor, x: torch.Tensor) -> None:
        b = self.buf.get(clave)
        if b is None:                     # se crean en el primer paso, que nunca se graba (corre sin grabar antes)
            b = self.buf[clave] = torch.zeros((self.cap + 1, *x.shape[1:]), dtype=x.dtype, device=self.dev)
        b[pos] = x

    @torch.no_grad()
    def _paso(self, c: int, agent, amp) -> None:
        env, B, n = self.env, self.B, self.n
        act = env._active                                                   # buffer fijo: estado ANTES del paso
        sel = torch.argsort((~act).to(torch.uint8), stable=True)[:c]        # activas primero, en orden de fila
        valido = act[sel]
        es_m = sel < (B if self.con_greedy else n)
        f = {k: x[sel] for k, x in self.features(env, self.entradas).items()}
        m = self.masks[sel]
        emb, h_t, logits, glimpse = self.tronco(agent, f, m, amp, False)
        with self._autocast(self.dev, amp, cache=False):
            destino, opcion, lp = decidir(agent.decoder, h_t, glimpse, emb, logits, f["opciones"],
                                          f["node_feats"][..., COT_COLS], es_m, self.ruido)
        acciones = torch.zeros(n, dtype=torch.long, device=self.dev)        # inactivas: acción ficticia válida
        opciones = torch.full((n,), OPCION_VACIO, dtype=torch.long, device=self.dev)
        acciones[sel] = torch.where(valido, destino, torch.zeros_like(destino))
        opciones[sel] = torch.where(valido, opcion, torch.full_like(opcion, OPCION_VACIO))
        rewards, terminated, next_masks = self.paso_env(acciones, opciones)

        # Transiciones de las filas muestreadas activas: posición offset + rango (el resto, a la fila de descarte).
        w = valido & es_m
        pos = self.offset + torch.cumsum(w, 0) - 1
        pos = torch.where(w & (pos < self.cap), pos, torch.full_like(pos, self.cap))
        for k in self.claves:
            self._escribir(k, pos, self._a_guardar(k, f[k], amp))
        for k, x in (("mask", m), ("action", destino), ("opcion", opcion), ("log_prob", lp)):
            self._escribir(k, pos, x)
        viajo = ~(env.last_cotizo & ~env.last_gano)
        for k, x in zip(_CAMPOS_ENV, (rewards, env.last_raw_reward, terminated, env.last_time_violation, viajo,
                                      env.last_cotizo, env.last_gano)):
            self._escribir(k, pos, x[sel])
        self._escribir("ep", pos, sel)
        self._escribir("t", pos, self.t.expand(c))
        self.offset += w.sum()
        if self.con_greedy:
            self.r_greedy += torch.where(act[B:], rewards[B:], torch.zeros_like(self.r_greedy))
        self.masks.copy_(next_masks)
        self.t += 1
        # Estado nuevo del entorno a los buffers fijos (env.step reasigna sus atributos).
        for k, b in self.estado.items():
            v = getattr(env, k)
            if v is not b:
                b.copy_(v)
                setattr(env, k, b)
        self.n_host.copy_(env._active.sum().reshape(1), non_blocking=True)

    # ── Loop ──────────────────────────────────────────────────────────────────

    def _correr(self, agent, amp, grabado: bool) -> tuple:
        n_act = int(self.env._active.sum())
        for _ in range(self.env.max_steps):
            if n_act == 0:
                break
            c = self._cubeta_de(n_act)
            if grabado:
                self.grafos[c].replay()
            else:
                self._paso(c, agent, amp)
            if self.dev.type == "cuda":
                torch.cuda.current_stream().synchronize()
            n_act = int(self.n_host[0])
        if n_act:
            # max_pasos_cotizacion bastan para cerrar cualquier ciclo: un episodio activo aquí sería un bug.
            raise RuntimeError(f"{n_act} episodios no terminaron dentro del techo de {self.env.max_steps} pasos")
        if not grabado:
            self._revisar_atributos()
        n_tr = int(self.offset[0])
        if n_tr > self.cap:
            raise DesbordeTransiciones(n_tr)
        tr = {k: b[:n_tr] for k, b in self.buf.items()}
        return tr, (self.r_greedy if self.con_greedy else None)

    def _grabar(self, agent, amp) -> None:
        """Graba un grafo por cubeta (con dos pasos de calentamiento sin grabar antes de cada uno, sobre el estado
        inicial) y verifica: con ruido 0, el rollout grabado da exactamente las transiciones del rollout sin grabar."""
        foto = self._foto()
        self.ruido.fill_(0.0)
        self.descartar()
        ref, rg_ref = self._correr(agent, amp, grabado=False)                # también compila y crea los buffers
        ref = {k: v.clone() for k, v in ref.items()}
        rg_ref = None if rg_ref is None else rg_ref.clone()
        self._pool = torch.cuda.graph_pool_handle()
        lado = torch.cuda.Stream()
        for c in self.cubetas():
            self._restaurar(foto)
            lado.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(lado):
                for _ in range(2):
                    self._paso(c, agent, amp)
            torch.cuda.current_stream().wait_stream(lado)
            self._restaurar(foto)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                self._paso(c, agent, amp)
            self.grafos[c] = g
        self._restaurar(foto)
        tr, rg = self._correr(agent, amp, grabado=True)
        n_ep, n_rg, claves = episodios_distintos(ref, tr, self.B, self.env.max_steps, rg_ref, rg)
        tope = int(VERIF_MAX_FRAC_EPISODIOS * self.B)
        if n_ep > tope or n_rg > tope:
            self.descartar()
            raise RuntimeError(f"el rollout grabado no reproduce al rollout sin grabar: {n_ep} de {self.B} episodios "
                               f"muestreados y {n_rg} greedy distintos (tope {tope}; claves: {claves})")
        if n_ep or n_rg:
            print(f"Rollout grabado: {n_ep} de {self.B} episodios muestreados y {n_rg} greedy difieren del rollout sin "
                  f"grabar (casi-empates del argmax por redondeo; tope {tope}): se acepta.")
        self._restaurar(foto)
        self.ruido.fill_(self.escala_ruido)
        self._modelo = (agent, amp)
        self.verificado = True

    def descartar(self) -> None:
        """Deja de usar los grafos grabados sin liberarlos (ver _GRAFOS_DESCARTADOS)."""
        if self.grafos:
            _GRAFOS_DESCARTADOS.append(self.grafos)
        self.grafos = {}

    def liberar(self) -> None:
        """Tras un fallo, antes de pasar al respaldo: descarta los grafos (su pool se queda, ver _GRAFOS_DESCARTADOS) y
        suelta todo lo demás que ocupa la GPU (buffers de transiciones y del estado, Escenarios fijo, la copia del entorno y
        las funciones compiladas que la referencian). Estos tensores se crearon fuera de las capturas, y un grafo
        descartado no se vuelve a ejecutar, así que liberarlos es seguro. El objeto queda inservible."""
        self.descartar()
        self.buf, self.estado, self._constantes, self._modelo = {}, None, {}, None
        self.escenarios = self.masks = self.r_greedy = None
        self.features = self.paso_env = self.tronco = self.env = None

    def rollout(self, agent, critic, escenarios, start_nodes, amp=None) -> tuple:
        """Como am_training._rollout(agent, critic, env, escenarios, start_nodes, entradas, con_greedy, amp):
        (transiciones, r_greedy). Las transiciones son vistas de los buffers fijos: valen hasta el rollout siguiente."""
        masks, args = self._reset(escenarios, start_nodes)
        if self.estado is None:
            masks = self._inicializar(args)
        self._cargar(masks, escenarios)
        try:
            if self.capturar and (not self.grafos or self._modelo is None or self._modelo[0] is not agent
                                  or self._modelo[1] != amp):
                try:
                    self._grabar(agent, amp)
                except DesbordeTransiciones:
                    raise
                except Exception:
                    self.descartar()          # captura a medias: sus grafos tampoco se liberan
                    raise
            tr, r_greedy = self._correr(agent, amp, grabado=self.capturar)
            tr["value"] = self._valores(critic, tr, amp)        # tr es un dict de vistas: no toca los buffers
            return tr, r_greedy
        except DesbordeTransiciones as e:
            # Buffers más grandes (con margen), grabación nueva y el mismo update otra vez desde el reset.
            self.cap = max(int(e.args[0]) * 3 // 2, self.cap * 2)
            print(f"RolloutGrafo: {e.args[0]} transiciones no cabían; buffers de {self.cap} filas y se vuelve a grabar.")
            self.descartar()
            self.buf, self._modelo = {}, None
            return self.rollout(agent, critic, escenarios, start_nodes, amp)
