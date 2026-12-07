"""
algoritmos.py - Los 4 algoritmos y las 3 variantes del Proyecto Oraculo.
Todos hablan con un 'Evaluador' (simulado o real) que cuenta las consultas.

  Alg 1  backtracking con poda por cota superior      -> backtracking()
  Alg 2  eliminacion sucesiva (successive halving)    -> eliminacion_sucesiva()   [+ variante TEMPERATURA]
  Alg 3  busqueda local por coordenadas               -> coordenadas()            [+ variante RECOCIDO SIMULADO]
  Alg 4  reparto uniforme                             -> uniforme()               [+ variante UCB1]
"""
import math
import numpy as np


# ----------------------------------------------------------------------
# Formulas teoricas (se contrastan con lo medido)
# ----------------------------------------------------------------------
def consumo_sh(C, n0, n):
    """Consumo EXACTO de la eliminacion sucesiva: R = floor(log2 C) rondas,
    ronda r: c_r = ceil(C/2^r) candidatos, n_r = min(n0*2^r, n) instancias."""
    R, c, tot = int(math.floor(math.log2(C))), C, 0
    for r in range(R):
        tot += c * min(n0 * 2 ** r, n)
        c = math.ceil(c / 2)
    return tot


def nodos_arbol(k, S):
    """Nodos del arbol completo: sum_{l=0}^{S} k^l  (<= 2|C| si k>=2)."""
    return sum(k ** l for l in range(S + 1))


# ----------------------------------------------------------------------
# ALGORITMO 1 - Backtracking con poda por cota superior (exacto / referencia)
# ----------------------------------------------------------------------
def backtracking(modelo, ev, poda=True, cota="resolubles"):
    """Explora el arbol de 5 niveles (una ranura por nivel).
    Cota superior en un nodo = # de instancias que NINGUNA opcion ya fijada rompe
    (y, si cota='resolubles', que ademas el modelo base puede resolver).
    Es admisible: el acierto de cualquier hoja del subarbol no la supera.
    Poda: si cota <= mejor actual, se corta la rama. Cada hoja gasta n consultas.
    Devuelve (aciertos, digitos, estadisticas)."""
    S, k, n = modelo.S, modelo.k, modelo.n
    todas = np.arange(n)
    vivo0 = modelo.resolubles.copy() if cota == "resolubles" else np.ones(n, bool)
    est = dict(nodos=0, cotas=0, hojas=0)
    mejor = [-1, None]

    def dfs(s, vivo, pref):
        est["nodos"] += 1
        if s == S:
            est["hojas"] += 1
            v = ev.consulta(modelo.plano(pref), todas)
            if v > mejor[0]:
                mejor[0], mejor[1] = v, pref
            return
        hijos = []
        for o in range(k):
            v = vivo & ~modelo.M[s][o]
            est["cotas"] += 1
            hijos.append((int(v.sum()), o, v))
        hijos.sort(key=lambda h: -h[0])           # primero los mas prometedores
        for ub, o, v in hijos:
            if poda and ub <= mejor[0]:
                break                              # ordenados: los demas tampoco sirven
            dfs(s + 1, v, pref + (o,))

    dfs(0, vivo0, ())
    return mejor[0], mejor[1], est


# ----------------------------------------------------------------------
# ALGORITMO 2 - Eliminacion sucesiva (+ variante temperatura: pasar nt=3 al modelo)
# ----------------------------------------------------------------------

def eliminacion_sucesiva(ev, candidatos, n, n0, rng, perm=None):
    C = len(candidatos)
    perm = rng.permutation(n) if perm is None else perm
    R = int(math.floor(math.log2(C)))
    cand = np.asarray(candidatos)
    for r in range(R):
        nr = min(n0 * 2 ** r, n)
        sc = ev.consulta_lote(cand, perm[:nr])
        orden = np.lexsort((rng.random(len(cand)), -sc))
        keep = 1 if r == R - 1 else math.ceil(len(cand) / 2)
        cand = cand[orden[:keep]]

    # Regla 1: mejora local de 1 ranura sobre las n instancias
    mejor = int(cand[0])
    todas = np.arange(n)
    mejor_sc = ev.consulta(mejor, todas)
    k, S = 8, 5
    t, rem = divmod(mejor, k ** S)
    cfg = []
    for p in range(S - 1, -1, -1):
        d, rem = divmod(rem, k ** p)
        cfg.append(d)
    while True:
        mejoro = False
        for s in range(S):
            for o in range(k):
                if o == cfg[s]:
                    continue
                c2 = cfg.copy(); c2[s] = o
                plano = t * (k ** S) + sum(c2[i] * (k ** (S - 1 - i)) for i in range(S))
                sc = ev.consulta(plano, todas)
                if sc > mejor_sc:
                    cfg, mejor, mejor_sc, mejoro = c2, plano, sc, True
        if not mejoro:
            break
    return mejor


# ----------------------------------------------------------------------
# ALGORITMO 3 - Busqueda local por coordenadas (+ variante recocido simulado)
# ----------------------------------------------------------------------
def coordenadas(modelo, ev, n0, rng, inicio=None, max_pasadas=50, t=0, perm=None):
    S, k = modelo.S, modelo.k
    idx = (rng.permutation(modelo.n) if perm is None else perm)[:n0]
    cfg = list(rng.integers(0, k, S)) if inicio is None else list(inicio)
    score = ev.consulta(modelo.plano(cfg, t), idx)
    pasadas = 0
    for _ in range(max_pasadas):
        pasadas += 1
        mejoro = False
        for s in range(S):
            mejor_o, mejor_sc = cfg[s], score
            for o in range(k):
                if o == cfg[s]:
                    continue
                c2 = cfg.copy(); c2[s] = o
                sc = ev.consulta(modelo.plano(c2, t), idx)
                if sc > mejor_sc:
                    mejor_o, mejor_sc = o, sc
            if mejor_sc > score:
                cfg[s], score, mejoro = mejor_o, mejor_sc, True

        # Regla 1: al terminar la pasada prueba un indice nuevo en cualquier ranura
        mejor_global = (score, None)
        for s in range(S):
            for o in range(k):
                if o == cfg[s]:
                    continue
                c2 = cfg.copy(); c2[s] = o
                sc = ev.consulta(modelo.plano(c2, t), idx)
                if sc > mejor_global[0]:
                    mejor_global = (sc, c2)
        if mejor_global[1] is not None:
            cfg, score, mejoro = mejor_global[1], mejor_global[0], True

        if not mejoro:
            break
    return tuple(cfg), score, pasadas


def recocido(modelo, ev, n0, presupuesto, rng, T0=2.0, Tf=0.05, t=0, inicio=None, perm=None):
    """Variante metaheuristica. Vecino: cambia UNA ranura a otra opcion al azar.
    Acepta empeoramientos con prob. exp(delta/T); enfriamiento geometrico T0->Tf.
    presupuesto = consultas totales (cada evaluacion cuesta n0)."""
    S, k = modelo.S, modelo.k
    idx = (rng.permutation(modelo.n) if perm is None else perm)[:n0]
    evals = max(1, presupuesto // n0)
    cfg = list(rng.integers(0, k, S)) if inicio is None else list(inicio)
    score = ev.consulta(modelo.plano(cfg, t), idx)
    mejor, mejor_cfg = score, tuple(cfg)
    alpha = (Tf / T0) ** (1 / max(1, evals - 1))
    T = T0
    for _ in range(evals - 1):
        s = int(rng.integers(S))
        o = int(rng.integers(k - 1)); o = o + 1 if o >= cfg[s] else o
        c2 = cfg.copy(); c2[s] = o
        sc = ev.consulta(modelo.plano(c2, t), idx)
        d = sc - score
        if d >= 0 or rng.random() < math.exp(d / T):
            cfg, score = c2, sc
            if score > mejor:
                mejor, mejor_cfg = score, tuple(cfg)
        T *= alpha
    return mejor_cfg, mejor


# ----------------------------------------------------------------------
# ALGORITMO 4 - Reparto uniforme (+ variante UCB1)
# ----------------------------------------------------------------------
def uniforme(ev, C, n, B, rng, cand=None, perm=None):
    """m = floor(B/|C|) instancias (tope n) para CADA configuracion; gana la de
    mas aciertos (desempate aleatorio). T = O(|C|*m)."""
    planos = np.arange(C) if cand is None else np.asarray(cand)
    m = min(B // C, n)
    if m == 0:
        return int(planos[rng.integers(C)])
    perm = rng.permutation(n) if perm is None else perm
    sc = ev.consulta_lote(planos, perm[:m])
    return int(planos[np.lexsort((rng.random(C), -sc))[0]])


def ucb1(ev, C, n, B, rng, lote=512, cand=None, perm=None, paso=1):
    """UCB1 por lotes (se recalcula el indice cada 'lote' tiradas; lote=1 es el
    UCB1 clasico). Inicializacion: 1 tirada por brazo (|C| consultas). Una 'tirada'
    del brazo j evalua la config j en su siguiente instancia (sin reemplazo, tope n).
    Recomendacion final: el brazo mas tirado."""
    planos = np.arange(C) if cand is None else np.asarray(cand)
    if B < C * paso:
        return int(planos[rng.integers(C)])
    perm = rng.permutation(n) if perm is None else perm
    if paso > 1:                       # UCB1 clasico sobre BLOQUES de 'paso' instancias
        P = math.ceil(n / paso)        # tiradas maximas por brazo
        pulls = np.zeros(C); succ = np.zeros(C)
        def tirar_bloque(j):
            cols = perm[int(pulls[j]) * paso:(int(pulls[j]) + 1) * paso]
            succ[j] += ev.consulta(planos[j], cols) / len(cols)   # recompensa en [0,1]
            pulls[j] += 1
            return len(cols)
        gastado = sum(tirar_bloque(j) for j in range(C))
        t = C
        while gastado < B:
            ind = succ / pulls + np.sqrt(2 * math.log(t) / pulls)
            ind[pulls >= P] = -np.inf
            if not np.isfinite(ind).any():
                break
            gastado += tirar_bloque(int(np.argmax(ind))); t += 1
        return int(planos[np.lexsort((succ / pulls, pulls))[-1]])
    pulls = np.ones(C, dtype=np.int64)
    succ = ev.tirar(planos, np.full(C, perm[0]))
    gastado, t = C, C
    while gastado < B:
        b = min(lote, B - gastado)
        ind = succ / pulls + np.sqrt(2 * math.log(t) / pulls)
        ind[pulls >= n] = -np.inf
        b = min(b, int((pulls < n).sum()))
        if b <= 0:
            break
        arms = np.argpartition(-ind, b - 1)[:b]
        succ[arms] += ev.tirar(planos[arms], perm[pulls[arms]])
        pulls[arms] += 1
        gastado += b
        t += b
    return int(planos[np.lexsort((succ / pulls, pulls))[-1]])
