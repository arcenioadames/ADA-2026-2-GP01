"""
experimentos.py - Mediciones contra la teoria (>=5 tamanos por pieza), semilla fija.
Uso:  python experimentos.py e1|e2|e3|e4      (resultados en resultados/)
"""
import sys, time, os, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from modelo_sim import ModeloSim, Evaluador
from algoritmos import *

OUT = "resultados"; os.makedirs(OUT, exist_ok=True)

def mediana_tiempo(f, rep=3):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), r

def guardar(nombre, filas):
    with open(f"{OUT}/{nombre}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)

def pendiente(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])

# ---------------------------------------------------------------- E1: Alg 1
def e1():
    filas = []
    for k in (2, 3, 4, 5, 6, 8):                       # barrido de |C|, n=100
        m = ModeloSim(k=k, seed=0)
        for modo, kw in (("sin_poda", dict(poda=False)), ("cota_estructura", dict(cota="estructura")),
                         ("cota_resolubles", dict(cota="resolubles"))):
            ev = Evaluador(m)
            t, (v, d, est) = mediana_tiempo(lambda: backtracking(m, Evaluador(m), **kw))
            ev = Evaluador(m); backtracking(m, ev, **kw)
            filas.append(dict(barrido="C", k=k, C=m.C, n=m.n, modo=modo, tiempo_s=t, consultas=ev.consumo,
                              hojas=est["hojas"], nodos=est["nodos"], optimo=m.exacto().max(), hallado=v))
    for n in (100, 400, 1600, 6400, 25600, 102400):     # barrido de n (k=4, |C|=1024: el tiempo por instancia domina)
        m = ModeloSim(n=n, k=4, seed=0)
        for modo, kw in (("sin_poda", dict(poda=False)), ("cota_estructura", dict(cota="estructura"))):
            t, (v, d, est) = mediana_tiempo(lambda: backtracking(m, Evaluador(m), **kw))
            ev = Evaluador(m); backtracking(m, ev, **kw)
            filas.append(dict(barrido="n", k=4, C=m.C, n=n, modo=modo, tiempo_s=t, consultas=ev.consumo,
                              hojas=est["hojas"], nodos=est["nodos"], optimo=m.exacto().max(), hallado=v))
    guardar("e1_backtracking", filas)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for modo, mk in (("sin_poda", "o-"), ("cota_estructura", "s-"), ("cota_resolubles", "^-")):
        F = [f for f in filas if f["barrido"] == "C" and f["modo"] == modo]
        ax[0].loglog([f["C"] * f["n"] for f in F], [f["consultas"] for f in F], mk, label=modo)
        ax[1].loglog([f["C"] for f in F], [f["tiempo_s"] for f in F], mk, label=modo)
    x = np.array([f["C"] for f in filas if f["barrido"] == "C" and f["modo"] == "sin_poda"])
    ax[0].loglog(x * 100, x * 100, "k--", label="y = |C|·n (peor caso)")
    ax[0].set_xlabel("|C|·n"); ax[0].set_ylabel("consultas"); ax[0].set_title("Alg 1: consultas vs |C|·n"); ax[0].legend()
    ax[1].set_xlabel("|C|"); ax[1].set_ylabel("tiempo (s)"); ax[1].set_title("Alg 1: tiempo vs |C| (n=100)"); ax[1].legend()
    for modo, mk in (("sin_poda", "o-"), ("cota_estructura", "s-")):
        F = [f for f in filas if f["barrido"] == "n" and f["modo"] == modo]
        ax[2].loglog([f["n"] for f in F], [f["tiempo_s"] for f in F], mk, label=modo)
    ax[2].set_xlabel("n"); ax[2].set_ylabel("tiempo (s)"); ax[2].set_title("Alg 1: tiempo vs n (|C|=1024)"); ax[2].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/e1_backtracking.png", dpi=130)
    for modo in ("sin_poda", "cota_estructura", "cota_resolubles"):
        F = [f for f in filas if f["barrido"] == "C" and f["modo"] == modo]
        print(modo, "| pendiente consultas~|C|: %.3f" % pendiente([f["C"] for f in F], [f["consultas"] for f in F]),
              "| pendiente tiempo~|C|: %.3f" % pendiente([f["C"] for f in F], [f["tiempo_s"] for f in F]),
              "| hojas/|C| (k=8): %.4f" % (F[-1]["hojas"] / F[-1]["C"]))
    for modo in ("sin_poda", "cota_estructura"):
        F = [f for f in filas if f["barrido"] == "n" and f["modo"] == modo]
        print(modo, "| pendiente tiempo~n: %.3f" % pendiente([f["n"] for f in F], [f["tiempo_s"] for f in F]))

# ---------------------------------------------------------------- E2: Alg 2
def e2():
    m = ModeloSim(); ac = m.exacto(); opt = ac.max(); filas = []
    for j in range(9, 16):                              # |C| = 2^9 ... 2^15
        C = 2 ** j; cand = np.arange(C)
        def run():
            ev = Evaluador(m); eliminacion_sucesiva(ev, cand, m.n, 1, np.random.default_rng(0)); return ev.consumo
        t, cons = mediana_tiempo(run, 5)
        filas.append(dict(C=C, consumo_medido=cons, consumo_formula=consumo_sh(C, 1, 100),
                          ideal_sin_tope=C * 1 * j, tiempo_s=t))
    guardar("e2_sh_tamanos", filas)
    q = []
    for n0 in (1, 2, 4, 8):                              # calidad vs n0 (100 repeticiones)
        res = []
        for rep in range(100):
            ev = Evaluador(m); w = eliminacion_sucesiva(ev, np.arange(m.C), m.n, n0, np.random.default_rng(1000 + rep))
            res.append(ac[w])
        res = np.array(res)
        q.append(dict(n0=n0, consumo=consumo_sh(m.C, n0, 100), aciertos_medios=res.mean(), P_optimo=(res == opt).mean(),
                      mejor=res.max(), optimo=opt))
    guardar("e2_sh_n0", q)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    C = np.array([f["C"] for f in filas])
    ax[0].loglog(C, [f["consumo_medido"] for f in filas], "o-", label="medido (contador)")
    ax[0].loglog(C, [f["ideal_sin_tope"] for f in filas], "k--", label="|C|·n0·log2|C| (sin tope)")
    ax[0].set_xlabel("|C|"); ax[0].set_ylabel("consultas"); ax[0].set_title("Eliminación sucesiva: consumo"); ax[0].legend()
    ax[1].loglog(C, [f["tiempo_s"] for f in filas], "o-", label="tiempo")
    ax[1].loglog(C, [f["tiempo_s"] for f in filas][0] * np.array([f["consumo_formula"] for f in filas]) / filas[0]["consumo_formula"],
                 "k--", label="∝ T(|C|) teórico")
    ax[1].set_xlabel("|C|"); ax[1].set_ylabel("tiempo (s)"); ax[1].set_title("Tiempo vs T(|C|)"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/e2_sh.png", dpi=130)
    print("consumo medido == formula en todos los tamanos:", all(f["consumo_medido"] == f["consumo_formula"] for f in filas))
    print("pendiente tiempo ~ T(|C|): %.3f" % pendiente([f["consumo_formula"] for f in filas], [f["tiempo_s"] for f in filas]))
    for r in q: print(r)

# ---------------------------------------------------------------- E3: Alg 3
def e3():
    filas = []
    for k in (2, 3, 4, 5, 6, 8):
        m = ModeloSim(k=k, seed=0); ac = m.exacto(); opt = ac.max()
        I, cons, pred, res, res_sa, res_rs = [], [], [], [], [], []
        for rep in range(100):
            ev = Evaluador(m); cfg, sc, p = coordenadas(m, ev, 100, np.random.default_rng(rep))
            I.append(p); cons.append(ev.consumo); pred.append((1 + p * m.S * (k - 1)) * 100)   # el ultimo pase no mejora igual cuesta
            res.append(ac[m.plano(cfg)])
            ev2 = Evaluador(m); d, _ = recocido(m, ev2, 100, ev.consumo, np.random.default_rng(10_000 + rep)); res_sa.append(ac[m.plano(d)])
            r = np.random.default_rng(20_000 + rep); best = 0
            for _ in range(ev.consumo // 100):
                best = max(best, ac[m.plano(list(r.integers(0, k, m.S)))])
            res_rs.append(best)
        filas.append(dict(k=k, C=m.C, I_medio=np.mean(I), I_max=max(I), consumo_medio=np.mean(cons),
                          consumo_igual_formula=bool(np.all(np.array(cons) == np.array(pred))),
                          coord_aciertos=np.mean(res), coord_P_opt=np.mean(np.array(res) == opt),
                          sa_aciertos=np.mean(res_sa), sa_P_opt=np.mean(np.array(res_sa) == opt),
                          rand_aciertos=np.mean(res_rs), rand_P_opt=np.mean(np.array(res_rs) == opt), optimo=opt))
    guardar("e3_coordenadas", filas)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    kk = [f["k"] for f in filas]
    ax[0].plot(kk, [f["consumo_medio"] for f in filas], "o-", label="medido")
    ax[0].plot(kk, [(1 + f["I_medio"] * 5 * (f["k"] - 1)) * 100 for f in filas], "k--", label="(1+I·S·(k-1))·n0")
    ax[0].set_xlabel("k (opciones por ranura)"); ax[0].set_ylabel("consultas"); ax[0].set_title("Coordenadas: costo"); ax[0].legend()
    ax[1].plot(kk, [f["coord_P_opt"] for f in filas], "o-", label="coordenadas")
    ax[1].plot(kk, [f["sa_P_opt"] for f in filas], "s-", label="recocido (mismo presupuesto)")
    ax[1].plot(kk, [f["rand_P_opt"] for f in filas], "^-", label="aleatoria (mismo presupuesto)")
    ax[1].set_xlabel("k"); ax[1].set_ylabel("P(hallar el óptimo)"); ax[1].set_title("Calidad (100 repeticiones)"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/e3_coordenadas.png", dpi=130)
    for f in filas: print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in f.items()})

# ---------------------------------------------------------------- E4: Alg 4
def e4():
    m = ModeloSim(); ac = m.exacto(); opt = ac.max(); C = m.C; filas = []
    for B in (C, 2 * C, 4 * C, 280376, 16 * C, 30 * C):   # 280376 = consumo de la elim. sucesiva
        razon = B / C; ru, rb = [], []
        for rep in range(100):
            ev = Evaluador(m); ru.append(ac[uniforme(ev, C, m.n, B, np.random.default_rng(rep))])
            ev = Evaluador(m); rb.append(ac[ucb1(ev, C, m.n, B, np.random.default_rng(rep), lote=max(512, B // 200))])
        ru, rb = np.array(ru), np.array(rb)
        ic = lambda x: 1.96 * x.std(ddof=1) / math.sqrt(len(x))
        filas.append(dict(B=B, B_sobre_C=razon, unif_aciertos=ru.mean(), unif_ic=ic(ru), unif_P_opt=(ru == opt).mean(),
                          ucb_aciertos=rb.mean(), ucb_ic=ic(rb), ucb_P_opt=(rb == opt).mean(), optimo=opt, reps=100))
        print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in filas[-1].items()})
    guardar("e4_uniforme_vs_ucb1", filas)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); B = [f["B"] for f in filas]
    ax[0].errorbar(B, [f["unif_aciertos"] for f in filas], [f["unif_ic"] for f in filas], fmt="o-", label="uniforme", capsize=3)
    ax[0].errorbar(B, [f["ucb_aciertos"] for f in filas], [f["ucb_ic"] for f in filas], fmt="s-", label="UCB1", capsize=3)
    ax[0].axhline(opt, color="k", ls="--", label="óptimo"); ax[0].set_xscale("log")
    ax[0].set_xlabel("presupuesto B (consultas)"); ax[0].set_ylabel("aciertos reales de la config elegida (de 100)")
    ax[0].set_title("Uniforme vs UCB1 (100 repeticiones, IC 95%)"); ax[0].legend()
    ax[1].plot(B, [f["unif_P_opt"] for f in filas], "o-", label="uniforme"); ax[1].plot(B, [f["ucb_P_opt"] for f in filas], "s-", label="UCB1")
    ax[1].set_xscale("log"); ax[1].set_xlabel("B"); ax[1].set_ylabel("P(elegir una config óptima)"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/e4_uniforme_vs_ucb1.png", dpi=130)

if __name__ == "__main__":
    {"e1": e1, "e2": e2, "e3": e3, "e4": e4}[sys.argv[1]]()
