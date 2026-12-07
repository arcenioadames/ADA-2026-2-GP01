"""
ejecutar.py - Corre UN algoritmo sobre el simulador con cualquier archivo de datos
(mismo formato que datos_visibles.json) y deja el historial en logs/ejecuciones.log.

  python ejecutar.py --alg bt                       # Alg 1 backtracking (referencia exacta)
  python ejecutar.py --alg sh   --n0 1              # Alg 2 eliminacion sucesiva
  python ejecutar.py --alg sh   --temps 0.0 0.3 0.7 # Alg 2 + variante TEMPERATURA (|C|=98304)
  python ejecutar.py --alg coord                    # Alg 3 busqueda local
  python ejecutar.py --alg sa                       # Alg 3 + variante RECOCIDO SIMULADO
  python ejecutar.py --alg unif --B 280376          # Alg 4 reparto uniforme
  python ejecutar.py --alg ucb1 --B 280376          # Alg 4 + variante UCB1
  python ejecutar.py --alg sh --datos otros_datos.json --semilla 7
"""
import argparse, json, os, time, datetime
import numpy as np
from modelo_sim import ModeloSim, Evaluador
from algoritmos import *

ap = argparse.ArgumentParser()
ap.add_argument("--alg", required=True, choices=["bt", "sh", "coord", "sa", "unif", "ucb1"])
ap.add_argument("--datos", default="datos_visibles.json")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--temps", type=float, nargs="+", default=[0.0])
ap.add_argument("--n0", type=int, default=1, help="instancias iniciales (sh) / por evaluacion (coord, sa)")
ap.add_argument("--B", type=int, default=280376, help="presupuesto de consultas (unif, ucb1, sa)")
ap.add_argument("--semilla", type=int, default=0)
a = ap.parse_args()

t0 = time.perf_counter()
m = ModeloSim(datos=a.datos, k=a.k, temps=tuple(a.temps), seed=0)
ev, rng = Evaluador(m), np.random.default_rng(a.semilla)
aciertos = m.exacto()
extra = {}
if a.alg == "bt":
    v, d, est = backtracking(m, ev, cota="estructura"); plano = m.plano(d); extra = est
elif a.alg == "sh":
    plano = eliminacion_sucesiva(ev, np.arange(m.C), m.n, a.n0, rng)
    extra = dict(consumo_formula=consumo_sh(m.C, a.n0, m.n))
elif a.alg == "coord":
    n0 = a.n0 if a.n0 > 1 else m.n
    d, sc, I = coordenadas(m, ev, n0, rng); plano = m.plano(d); extra = dict(pasadas=I, n0=n0)
elif a.alg == "sa":
    n0 = a.n0 if a.n0 > 1 else m.n
    d, sc = recocido(m, ev, n0, a.B, rng); plano = m.plano(d); extra = dict(n0=n0)
elif a.alg == "unif":
    plano = uniforme(ev, m.C, m.n, a.B, rng)
elif a.alg == "ucb1":
    plano = ucb1(ev, m.C, m.n, a.B, rng, lote=max(512, a.B // 200))
dig, t = m.digitos(plano)
res = dict(fecha=datetime.datetime.now().isoformat(timespec="seconds"), alg=a.alg, datos=a.datos, n=m.n, C=m.C,
           semilla=a.semilla, config=dict(zip(["rol", "estrategia", "formato", "estilo", "cierre"], map(int, dig)),
                                          temperatura=m.temps[t]),
           aciertos_config=int(aciertos[plano]), optimo=int(aciertos.max()), consultas=int(ev.consumo),
           tiempo_s=round(time.perf_counter() - t0, 3), **{k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in extra.items()})
os.makedirs("logs", exist_ok=True)
open("logs/ejecuciones.log", "a").write(json.dumps(res, ensure_ascii=False) + "\n")
print(json.dumps(res, ensure_ascii=False, indent=1))
