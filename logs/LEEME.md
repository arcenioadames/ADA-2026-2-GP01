# Indice de logs

| Archivo | Origen | Contenido |
|---|---|---|
| `colab_corrida_real.log` | **Oraculo REAL** (Colab T4) | Corrida completa de los 4 algoritmos y 3 variantes (59 min) |
| `calibracion_oraculo_real.log` | **Oraculo REAL** | Costo medido: ~25 s por lote de 16 instancias |
| `historial_ejecucion.json` | **Oraculo REAL** | Mismo historial, en formato JSON, con minutos y consultas por paso |
| `pruebas.log` | Simulador | Casos de control: 280 376 y 841 428 consultas, backtracking = fuerza bruta, contraejemplo (A1,B1) |
| `ejecuciones.log` | Simulador | Una corrida de cada algoritmo/variante con datos_visibles.json (semilla fija) |
| `e1.log` a `e4.log` | Simulador | Mediciones contra la teoria en >=5 tamanos (backtracking, elim. sucesiva, coordenadas, uniforme vs UCB1) |

El simulador (`modelo_sim.py`) usa las instancias reales pero una estructura inventada; sirve para medir T(n) a tamanos
que el oraculo real no permite. Lo medido con el oraculo real esta en los tres primeros archivos.
