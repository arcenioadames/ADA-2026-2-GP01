# Guía de sustentación (etapa grupal e individual)

**Etapa grupal:** ejecutar el código con datos del profesor, mandar logs y resultados.
→ `python ejecutar.py --alg sh --datos DATOS_NUEVOS.json` (simulador) o el notebook con `cargar_datos("DATOS_NUEVOS.json")` (oráculo real).
El historial queda en `logs/ejecuciones.log`.

**Etapa individual:** un cambio específico que se revela ahí mismo. Dónde tocar cada cosa:

| Si piden... | Se cambia en `algoritmos.py` |
|---|---|
| otro n0 / otro tamaño de muestra | parámetro `n0` (`eliminacion_sucesiva`, `coordenadas`, `recocido`) |
| otra regla de parada o desempate de la eliminación sucesiva | `R = floor(log2 C)` y `np.lexsort((rng.random(...), -sc))` |
| otro punto de partida de la búsqueda local | parámetro `inicio` de `coordenadas` |
| límite de pasadas / aceptar empates | `max_pasadas`; condición `sc > mejor_sc` |
| otro enfriamiento del recocido | `T0`, `Tf`, `alpha` en `recocido` |
| otro vecino en el recocido (dos ranuras) | bloque que elige `s` y `o` |
| otro presupuesto B o m | `uniforme(..., B)`; `m = B // C` |
| UCB1 clásico en vez de por lotes | `lote=1` |
| otro índice de confianza | línea `ind = succ / pulls + np.sqrt(2 * math.log(t) / pulls)` |
| otra cota del backtracking | `vivo & ~modelo.M[s][o]` en `backtracking` |

**Para defender sin notas (45% de la nota):** (1) la reducción de NP-dureza desde Max Coverage;
(2) T(n) del algoritmo exacto: nodos ≤ 2|C|, hojas = |C|, consultas = hojas·n;
(3) 280 376 = 7·32 768 + 100·510; (4) por qué con d=5 fijo el problema es polinomial y la dureza es para d general.
