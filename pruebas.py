"""pruebas.py - Casos de control. Ejecutar:  python pruebas.py"""
import numpy as np, time
from modelo_sim import ModeloSim, Evaluador
from algoritmos import *

ok = True
def check(nombre, cond, detalle=""):
    global ok; ok &= bool(cond)
    print(("OK   " if cond else "FALLA"), nombre, detalle)

# --- Control A: consumo de la eliminacion sucesiva (guia G1) ---
check("SH formula 32768, n0=1, n=100 -> 280376", consumo_sh(32768, 1, 100) == 280376, consumo_sh(32768, 1, 100))
check("SH formula 98304, n0=1, n=100 -> 841428", consumo_sh(98304, 1, 100) == 841428, consumo_sh(98304, 1, 100))
check("SH formula ideal (sin tope) 32768,n0=2 -> 983040", 32768 * 2 * 15 == 983040)

m = ModeloSim(); ev = Evaluador(m); rng = np.random.default_rng(0)
w = eliminacion_sucesiva(ev, np.arange(m.C), m.n, 1, rng)
check("SH medido (contador) = 280376", ev.consumo == 280376, ev.consumo)
m3 = ModeloSim(temps=(0.0, 0.3, 0.7)); ev3 = Evaluador(m3)
w3 = eliminacion_sucesiva(ev3, np.arange(m3.C), m3.n, 1, np.random.default_rng(0))
check("SH con temperatura: |C|=98304, medido = 841428", m3.C == 98304 and ev3.consumo == 841428, (m3.C, ev3.consumo))

# --- Control B: backtracking = fuerza bruta (optimo exacto) ---
ac = m.exacto(); opt = int(ac.max())
for cota in ("resolubles", "estructura"):
    ev1 = Evaluador(m); v, d, est = backtracking(m, ev1, True, cota)
    check(f"Backtracking(cota={cota}) halla el optimo exacto", v == opt and ac[m.plano(d)] == opt, f"{v}/{opt} {est}")
ev1 = Evaluador(m); v, d, est = backtracking(m, ev1, poda=False)
check("Sin poda: hojas = |C| y consultas = |C|*n (peor caso)", est["hojas"] == m.C and ev1.consumo == m.C * m.n, (est, ev1.consumo))
check("Nodos del arbol completo = sum k^l", est["nodos"] == nodos_arbol(8, 5), est["nodos"])
for k in (2, 3, 4):
    mk = ModeloSim(k=k, seed=3); a = mk.exacto(); v, d, _ = backtracking(mk, Evaluador(mk))
    check(f"Backtracking = fuerza bruta en k={k} (|C|={mk.C})", v == a.max())

# --- Control C: contraejemplo de la busqueda local (optimo local) ---
class Toy:                      # 2 ranuras, 3 opciones, 3 instancias
    S, k, n, C_base = 2, 3, 3, 9
    def plano(self, d, t=0): return d[0] * 3 + d[1]
class EvToy:
    consumo = 0
    # i0 solo con (0,0);  i1 e i2 solo con (2,2)
    def consulta(self, p, idx):
        self.consumo += len(idx)
        sol = {0: [0], 8: [1, 2]}.get(p, [])
        return sum(1 for j in idx if j in sol)
toy = Toy(); r = np.random.default_rng(0)
cfg, sc, I = coordenadas(toy, EvToy(), 3, r, inicio=(0, 0))
check("Contraejemplo propio: desde (A1,B1) [=(0,0)] la busqueda local se queda en 1 (optimo=2 en (A3,B3))", sc == 1 and cfg == (0, 0), (cfg, sc))

# recocido simulado sobre el MISMO contraejemplo: parte de (A1,B1) y si puede salir del optimo local
hits = sum(recocido(toy, EvToy(), 3, 180, np.random.default_rng(s), T0=1.0, Tf=0.05, inicio=(0, 0))[1] == 2 for s in range(100))
check("Recocido desde (A1,B1) llega al optimo (A3,B3)=2 en la mayoria de 100 semillas (60 evaluaciones)", hits >= 50, f"{hits}/100")

# --- Control D: coordenadas termina y cuesta lo previsto ---
evc = Evaluador(m); cfg, sc, I = coordenadas(m, evc, 100, np.random.default_rng(1))
check("Coordenadas: I <= n0+1 y consumo = (1 + I*S*(k-1))*n0 como maximo", I <= 101 and evc.consumo <= (1 + I * 5 * 7) * 100, (I, evc.consumo))

print("\nTODOS LOS CONTROLES OK" if ok else "\nHAY FALLAS")
