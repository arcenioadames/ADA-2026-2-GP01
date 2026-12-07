# Proyecto Oráculo - ADA 2026-2 (Grupo Oráculo)

Algoritmos: 1 backtracking con poda (referencia exacta) · 2 eliminación sucesiva · 3 búsqueda local por coordenadas · 4 reparto uniforme.
Variantes (cada algoritmo recibe exactamente una): eliminación sucesiva ← **temperatura** (|C|=98 304) · búsqueda local ← **recocido simulado** · uniforme ← **UCB1**.

## Contenido
| Archivo | Para qué |
|---|---|
| `algoritmos.py` | Los 4 algoritmos y las 3 variantes (docstrings con la teoría de cada una) |
| `modelo_sim.py` | Simulador del oráculo + `Evaluador` (cuenta consultas) + `EvaluadorReal` (adaptador al oráculo del curso) |
| `correr_real.py` | Corre todo con el oráculo REAL (Colab) con perfiles `rapido` / `completo` según el costo por lote medido |
| `ejecutar.py` | Corre un algoritmo con cualquier archivo de datos y guarda el historial en `logs/ejecuciones.log` |
| `pruebas.py` | Casos de control (280 376 y 841 428 consultas, backtracking = fuerza bruta, contraejemplo) |
| `experimentos.py` | Mediciones contra la teoría en ≥5 tamaños → `resultados/` (CSV + PNG) |
| `entrega_oraculo.ipynb` | Notebook de Colab con el oráculo REAL: corre todo y exporta `entrega.json` |
| `probar_entrega.ipynb` | Ejecuta un `entrega.json` sobre búsqueda y validación |
| `logs/` | Historial de ejecución (con semilla fija) |

## Comandos
```
python pruebas.py                          # controles
python experimentos.py e1|e2|e3|e4         # mediciones (e1 Alg1, e2 Alg2, e3 Alg3, e4 Alg4)
python ejecutar.py --alg bt|sh|coord|sa|unif|ucb1 [--datos otro.json] [--semilla 7] [--B 280376] [--temps 0.0 0.3 0.7]
```
Dependencias: `numpy`, `matplotlib` (Python ≥ 3.9). Con el oráculo real, ver el notebook (T4 GPU).

## Honestidad sobre lo medido
* `modelo_sim.py` es un **simulador**: usa las instancias y familias reales de `datos_visibles.json`, pero la estructura
  (qué opción rompe qué familia) es inventada y **separable**. Los resultados de `logs/` y `resultados/` son de ese simulador.
* Con el oráculo real la eliminación sucesiva completa (280 376 consultas) es inviable en una T4; el notebook la corre sobre
  un **subespacio** de configuraciones y declara el consumo exacto con la fórmula `consumo_sh`.
* UCB1 es "por lotes" (recalcula el índice cada `lote` tiradas). `lote=1` es el UCB1 clásico.
* El contraejemplo de la búsqueda local es **propio** (no se entregó uno oficial): 2 ranuras A y B con 3 opciones;
  desde (A1,B1) ninguna mejora de una sola ranura existe (se queda en 1) y el óptimo (A3,B3) vale 2.

* Costo medido en la T4 con el oráculo real: ~25 s por **lote de 16 instancias** (aunque lleve 1). De ahí `correr_real.py`: n0 = 16, UCB1 por bloques de 16, orden de instancias compartido (caché) y subespacio.

## Resultado con el oraculo real (Colab T4, Qwen3-1.7B, perfil "rapido", 59 min, semilla 0)
Configuracion entregada (`entrega.json`): rol 4, estrategia 7, formato 3, estilo 7, cierre 6, temperatura 0.0
(la hallada por el recocido simulado): **10/100 en busqueda**, 16.7% en validacion (30 instancias; con ese n la
diferencia con busqueda es ruido). Coordenadas: 8/100. Eliminacion sucesiva, uniforme y UCB1 (sobre las 8 configuraciones
vecinas, con el mismo orden de instancias, por eso coinciden) eligieron una config que vale 7/100: el submuestreo de
16 a 64 instancias se equivoco. Historial: `historial_ejecucion.json`; consola completa: `logs/colab_corrida_real.log`
y `entrega_oraculo_ejecutado.ipynb`.
