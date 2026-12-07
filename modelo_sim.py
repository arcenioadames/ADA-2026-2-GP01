"""
modelo_sim.py - Sustituto (simulador) del oraculo real, con la misma forma:
5 ranuras x k opciones (+ temperatura), instancias con familias de restricciones,
puntaje todo-o-nada.

ES UNA SIMULACION: sirve para probar y medir los algoritmos sin GPU. Estructura:
  - cada familia de restriccion pertenece a UNA ranura (la que "ataca" esa parte
    de la respuesta);
  - en cada ranura hay una opcion limpia (no rompe nada) y las demas rompen
    algunas familias de esa ranura;
  - una instancia se acierta si ninguna familia suya queda rota Y el modelo base
    puede con ella (base_ok, oculto);
  - con temperatura > 0 un acierto se pierde con prob. 0.5*T (ruido, fijado por semilla).
Las instancias (y sus familias) son las REALES de datos_visibles.json.
"""
import json
import numpy as np


class ModeloSim:
    def __init__(self, datos="datos_visibles.json", n=None, k=8, S=5,
                 temps=(0.0,), seed=0, p_base=0.25, p_rompe=0.6):
        self.k, self.S, self.temps = k, S, tuple(temps)
        self.nt = len(self.temps)
        self.C_base = k ** S              # configuraciones por temperatura
        self.C = self.nt * self.C_base    # tamano total del espacio
        rng = np.random.default_rng(seed)

        todos = json.load(open(datos))
        # mismo formato que datos_visibles.json; si el archivo no trae 'split',
        # se usan todas las instancias que no esten marcadas 'descartada'
        busq = [x for x in todos if x.get("split") == "busqueda"] or \
               [x for x in todos if x.get("split") != "descartada"]
        if n is None:
            n = len(busq)
        self.n = n
        if n == len(busq):
            pool = busq
        elif n < len(busq):
            pool = [busq[j] for j in rng.choice(len(busq), n, replace=False)]
        else:                              # n grande: remuestreo de las reales
            pool = [busq[j] for j in rng.integers(0, len(busq), n)]
        fams = sorted({f for x in busq for f in x["ids"]})
        fid = {f: i for i, f in enumerate(fams)}
        F = len(fams)
        A = np.zeros((n, F), dtype=bool)   # instancia x familia
        for i, x in enumerate(pool):
            for f in x["ids"]:
                A[i, fid[f]] = True
        self.A, self.n_fam = A, F

        slot_de = rng.permutation(F) % S   # cada familia -> una ranura
        clean = rng.integers(0, k, S)
        self.limpia = clean
        R = np.zeros((S, k, F), dtype=bool)  # R[s,o,f]: la opcion o de s rompe f
        for s in range(S):
            fs = np.where(slot_de == s)[0]
            for o in range(k):
                if o == clean[s] or len(fs) == 0:
                    continue
                m = rng.random(len(fs)) < p_rompe
                if not m.any():
                    m[rng.integers(0, len(fs))] = True
                R[s, o, fs[m]] = True
        # M[s][o,i] = la opcion o de la ranura s rompe la instancia i
        self.M = [(R[s].astype(np.int32) @ A.T.astype(np.int32)) > 0 for s in range(S)]
        self.base_ok = rng.random(n) < p_base   # instancias resolubles
        self.resolubles = self.base_ok.copy()

        ok = self.base_ok.reshape([1] * S + [n])
        for s in range(S):
            sh = [1] * S + [n]
            sh[s] = k
            ok = ok & ~self.M[s].reshape(sh)
        self.tabla0 = np.broadcast_to(ok, (k,) * S + (n,)).reshape(self.C_base, n)
        self._cache = {}

    # ---- tabla de aciertos (nt*k^S, n) para una semilla de generacion ----
    def tabla(self, semilla=1):
        if semilla in self._cache:
            return self._cache[semilla]
        partes = []
        for ti, t in enumerate(self.temps):
            if t == 0.0:
                partes.append(self.tabla0)
            else:
                rng = np.random.default_rng([semilla, ti, 12345])
                keep = rng.random(self.tabla0.shape) < (1 - 0.5 * t)
                partes.append(self.tabla0 & keep)
        T = np.concatenate(partes, axis=0)
        self._cache[semilla] = T
        return T

    def exacto(self, semilla=1):
        """Aciertos reales de cada config sobre las n instancias (no gasta consultas)."""
        return self.tabla(semilla).sum(1)

    # ---- indices ----
    def plano(self, digitos, t=0):
        f = 0
        for d in digitos:
            f = f * self.k + int(d)
        return t * self.C_base + f

    def digitos(self, plano):
        t, r = divmod(int(plano), self.C_base)
        d = []
        for _ in range(self.S):
            r, x = divmod(r, self.k)
            d.append(x)
        return tuple(reversed(d)), t


class Evaluador:
    """Contador de consultas: una consulta = (config, instancia). Cuenta SIEMPRE,
    aunque haya cache (el consumo se define por la formula de cada algoritmo)."""
    def __init__(self, modelo, semilla=1):
        self.m, self.T, self.consumo = modelo, modelo.tabla(semilla), 0

    def consulta(self, plano, idx):
        self.consumo += len(idx)
        return int(self.T[plano, idx].sum())

    def consulta_lote(self, planos, idx):
        self.consumo += len(planos) * len(idx)
        return self.T[np.ix_(planos, idx)].sum(1)

    def tirar(self, planos, cols):
        """Una consulta por par (config planos[j], instancia cols[j]); devuelve 0/1."""
        self.consumo += len(planos)
        return self.T[planos, cols].astype(np.float64)


class Espacio:
    """Descripcion del espacio (para usar con el oraculo real): k, S, n y plano()."""
    def __init__(self, k=8, S=5, n=100, temps=(0.0,)):
        self.k, self.S, self.n, self.temps = k, S, n, tuple(temps)
        self.nt, self.C_base = len(temps), k ** S
        self.C = self.nt * self.C_base

    plano = ModeloSim.plano
    digitos = ModeloSim.digitos


class EvaluadorReal:
    """ADAPTADOR al oraculo real del curso (sin probar: requiere GPU/Colab).
    Uso:  ev = EvaluadorReal(oraculo, busqueda, k=8, S=5, temps=(0.0,))"""
    NOMBRES = ["rol", "estrategia", "formato", "estilo", "cierre"]

    def __init__(self, oraculo, instancias, k=8, S=5, temps=(0.0,), semilla=1):
        self.o, self.inst, self.k, self.S, self.temps = oraculo, instancias, k, S, temps
        self.semilla, self.consumo = semilla, 0
        self.n, self.nt, self.C_base = len(instancias), len(temps), k ** S

    def _cfg(self, plano):
        t, r = divmod(int(plano), self.C_base)
        d = []
        for _ in range(self.S):
            r, x = divmod(r, self.k)
            d.append(x)
        cfg = dict(zip(self.NOMBRES, reversed(d)))
        cfg["temperatura"] = self.temps[t]
        return cfg

    def consulta(self, plano, idx):
        self.consumo += len(idx)
        r = self.o.evaluar(self._cfg(plano), [self.inst[j] for j in idx], self.semilla)
        return int(round(r.precision * len(idx)))

    def consulta_lote(self, planos, idx):
        return np.array([self.consulta(p, idx) for p in planos])

    def tirar(self, planos, cols):
        return np.array([self.consulta(p, [c]) for p, c in zip(planos, cols)], dtype=np.float64)
