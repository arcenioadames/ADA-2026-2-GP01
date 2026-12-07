"""
correr_real.py - Corre TODO con el oraculo REAL (Colab) respetando el costo medido en la T4:
cada LOTE de 16 instancias cuesta ~25 s (aunque lleve 1 sola instancia).

  import correr_real
  correr_real.correr(oraculo, busqueda, perfil="rapido", grupo="G01", semana=3)

Decisiones (todas por ese costo por lote):
  * todos los algoritmos usan el MISMO orden de instancias -> la cache del oraculo se reutiliza;
  * eliminacion sucesiva con n0 = 16 (una llamada con 1 instancia cuesta lo mismo que con 16);
  * UCB1 tira en BLOQUES de 16 instancias (recompensa = fraccion de aciertos del bloque);
  * eliminacion sucesiva / uniforme / UCB1 corren sobre un SUBESPACIO: la configuracion hallada
    por busqueda local y sus vecinas (cambiar 1 ranura);
  * se guarda entrega.json y historial_ejecucion.json tras cada paso importante.
"""
import json, math, time
import numpy as np
from modelo_sim import EvaluadorReal, Espacio
from algoritmos import *

K, S = 8, 5
NOMBRES = ["rol", "estrategia", "formato", "estilo", "cierre"]
PERFILES = {
    "rapido":   dict(N0_COORD=32, PASADAS=1, SA_EVALS=20, NC_SUB=8,  N0_SH=16, PASO=16, TEMP=True),
    "completo": dict(N0_COORD=32, PASADAS=2, SA_EVALS=35, NC_SUB=16, N0_SH=16, PASO=16, TEMP=True),
}


def correr(oraculo, busqueda, perfil="rapido", grupo="G01", semana=3, semilla=0,
           t_lote=25, exportar=True, validar=True):
    P, N = PERFILES[perfil], len(busqueda)
    lotes = lambda n: math.ceil(n / 16)
    evals_coord = 1 + P["PASADAS"] * S * (K - 1)
    est = evals_coord * lotes(P["N0_COORD"]) * t_lote + P["SA_EVALS"] * lotes(P["N0_COORD"]) * t_lote \
        + 3 * P["NC_SUB"] * 4 * t_lote
    print(f"perfil '{perfil}': estimacion ~{est/3600:.1f} h de GPU (peor caso, sin contar la cache)")

    esp = Espacio(K, S, N)
    ev = EvaluadorReal(oraculo, busqueda, k=K, S=S)
    rng = np.random.default_rng(semilla)
    perm = rng.permutation(N)                       # orden COMPARTIDO de instancias
    hist, finalistas, t_ini = [], [], time.time()

    def registrar(alg, cfg, consumo, **extra):
        hist.append(dict(alg=alg, config=[int(x) for x in cfg], consultas=int(consumo),
                         minutos=round((time.time() - t_ini) / 60, 1), **extra))
        json.dump(hist, open("historial_ejecucion.json", "w"), indent=1)
        print(f"  [{(time.time()-t_ini)/60:5.1f} min] {alg}: {tuple(int(x) for x in cfg)}  consultas={consumo} {extra}")

    def elegir_y_exportar():
        mejor = None
        for d in dict.fromkeys(finalistas):
            sc = ev.consulta(esp.plano(d), np.arange(N))        # sobre las 100 de BUSQUEDA (nunca validacion)
            print("   finalista", d, f"{sc}/{N}")
            if mejor is None or sc > mejor[0]:
                mejor = (sc, d)
        config = {n: int(v) for n, v in zip(NOMBRES, mejor[1])}; config["temperatura"] = 0.0
        print("GANADORA:", config, f"({mejor[0]}/{N} en busqueda)")
        if exportar:
            try:
                from ayudas import entrega
                entrega(grupo=grupo, config=config, semana=semana)
                from google.colab import files
                files.download("entrega.json"); files.download("historial_ejecucion.json")
            except Exception as e:
                print("   (!) no se pudo exportar entrega.json automaticamente:", repr(e), "-> revise help(entrega)")
        return config, mejor[0]

    print("== Algoritmo 3: busqueda local por coordenadas ==")
    ev.consumo = 0
    cfg_c, sc, I = coordenadas(esp, ev, P["N0_COORD"], rng, max_pasadas=P["PASADAS"], perm=perm)
    registrar("coordenadas", cfg_c, ev.consumo, pasadas=I, aciertos_muestra=int(sc))
    finalistas.append(tuple(int(x) for x in cfg_c))
    config, _ = elegir_y_exportar()                 # <- entrega.json valido desde temprano

    print("== Variante: recocido simulado (mismo numero de evaluaciones que se indica) ==")
    ev.consumo = 0
    cfg_sa, sc_sa = recocido(esp, ev, P["N0_COORD"], P["SA_EVALS"] * P["N0_COORD"], rng, T0=1.0, Tf=0.1, perm=perm)
    registrar("recocido", cfg_sa, ev.consumo, aciertos_muestra=int(sc_sa))
    finalistas.append(tuple(int(x) for x in cfg_sa))

    print("== Subespacio: configuracion de coordenadas + vecinas (cambio de 1 ranura) ==")
    base, vistos, cands = tuple(int(x) for x in cfg_c), set(), []
    cands.append(base); vistos.add(base)
    while len(cands) < P["NC_SUB"]:
        s, o = int(rng.integers(S)), int(rng.integers(K))
        c = list(base); c[s] = o; c = tuple(c)
        if c not in vistos:
            vistos.add(c); cands.append(c)
    cand = np.array([esp.plano(c) for c in cands])
    B = consumo_sh(P["NC_SUB"], P["N0_SH"], N)
    print(f"  {len(cand)} candidatas; presupuesto B = {B} consultas (formula de la elim. sucesiva)")

    print("== Algoritmo 2: eliminacion sucesiva (n0 = 16) ==")
    ev.consumo = 0
    w = eliminacion_sucesiva(ev, cand, N, P["N0_SH"], rng, perm=perm)
    registrar("eliminacion_sucesiva", esp.digitos(w)[0], ev.consumo, formula=int(B))
    finalistas.append(esp.digitos(w)[0])

    print("== Algoritmo 4: reparto uniforme ==")
    ev.consumo = 0
    u = uniforme(ev, len(cand), N, B, rng, cand=cand, perm=perm)
    registrar("uniforme", esp.digitos(u)[0], ev.consumo)
    finalistas.append(esp.digitos(u)[0])

    print("== Variante: UCB1 por bloques de 16 instancias ==")
    ev.consumo = 0
    b = ucb1(ev, len(cand), N, B, rng, cand=cand, perm=perm, paso=P["PASO"])
    registrar("ucb1", esp.digitos(b)[0], ev.consumo)
    finalistas.append(esp.digitos(b)[0])

    if P["TEMP"]:
        print("== Variante: temperatura {0.0, 0.3, 0.7} sobre la eliminacion sucesiva ==")
        temps = (0.0, 0.3, 0.7)
        esp3 = Espacio(K, S, N, temps=temps)
        ev3 = EvaluadorReal(oraculo, busqueda, k=K, S=S, temps=temps)
        cand3 = np.array([esp3.plano(esp.digitos(p)[0], i % 3) for i, p in enumerate(cand)])
        w3 = eliminacion_sucesiva(ev3, cand3, N, P["N0_SH"], rng, perm=perm)
        d3, t3 = esp3.digitos(w3)
        registrar("eliminacion_sucesiva_temperatura", d3, ev3.consumo, temperatura=temps[t3])

    print("== Eleccion final ==")
    config, sc = elegir_y_exportar()
    if validar:
        try:
            r = oraculo.validar(config, n=30)
            print(f"busqueda: {sc/N:.1%} | validacion: {r.precision:.1%}")
        except Exception as e:
            print("   (!) validar fallo:", repr(e))
    print(f"TOTAL: {(time.time()-t_ini)/60:.1f} min")
    return config
