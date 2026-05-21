# Ablación capítulo 8 — run `ablation_full_v1`

Las cinco tablas siguientes resumen las hipótesis H4–H7 del capítulo. La categoría `ambiguous` se excluye de cualquier macro SQL porque no tiene SQL gold por diseño (la respuesta correcta es rehusar).

## Tabla A — Comparativa SQL (`sql_macro` con `parse_ok` inline)

Cada celda muestra el macro y, entre paréntesis, los parses exitosos sobre el total.

| Modelo | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL | Δ(8.4b−8.4) | Δ(8.4b−8.5) |
|---|---|---|---|---|---|
| llama3.1 | 26.31% (17/34) | 30.54% (18/34) | 51.22% (24/34) | +20.7pp | +24.9pp |
| llama3.2 | 36.60% (21/34) | 19.12% (13/34) | 22.88% (14/34) | +3.8pp | -13.7pp |
| gemma4 | 31.21% (17/34) | 51.72% (30/34) | 66.99% (28/34) | +15.3pp | +35.8pp |
| qwen3 | 64.79% (28/34) | 59.64% (28/34) | 70.91% (28/34) | +11.3pp | +6.1pp |

**Lectura.** Δ(8.4b−8.4) cuantifica la pérdida que aporta el extractor (H4). Δ(8.4b−8.5) cuantifica el valor neto de la capa ADaS sobre el baseline directo (H5).

## Tabla B — `sql_macro` por categoría (modelos bandera)

### Tabla B — `llama3.2` — `sql_macro` por categoría

| Categoría | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL |
|---|---|---|---|
| complex | 0.00% | 6.67% | 6.67% |
| multi-catalog | 14.45% | 6.67% | 20.00% |
| simple | 45.83% | 39.58% | 40.97% |
| summarizability | 100.00% | 0.00% | 0.00% |
| temporal | 63.33% | 23.33% | 21.67% |

### Tabla B — `qwen3` — `sql_macro` por categoría

| Categoría | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL |
|---|---|---|---|
| complex | 53.33% | 20.00% | 46.67% |
| multi-catalog | 55.28% | 56.11% | 56.11% |
| simple | 87.50% | 91.67% | 91.67% |
| summarizability | 100.00% | 83.33% | 83.33% |
| temporal | 58.33% | 55.00% | 80.00% |

## Tabla C — Latencias y eficiencia

| Modelo | lat 8.5 (s) | lat 8.4 (s) | lat 8.4b (s) | ratio 8.4 / 8.5 |
|---|---|---|---|---|
| llama3.1 | 24.00 | 70.58 | 18.59 | 2.94× |
| llama3.2 | 4.50 | 24.16 | 5.66 | 5.37× |
| gemma4 | 48.39 | 54.85 | 35.03 | 1.13× |
| qwen3 | 236.20 | 214.44 | 241.16 | 0.91× |

**Lectura.** H6 predice ratio 8.4/8.5 ≤ 2.0× (dos llamadas LLM en lugar de una). Si se mantiene, la capa ADaS no compromete la viabilidad en tiempo real.

## Tabla D — Calidad del intent (NL→ADaS), subcomponentes

| Modelo | explicit_f1 | implicit_f1 | summary_f1 | catalogs_f1 | agg_type_acc | join_acc |
|---|---|---|---|---|---|---|
| llama3.1 | 34.88% | 58.14% | 9.30% | 81.01% | 11.63% | 83.72% |
| llama3.2 | 23.26% | 74.42% | 23.26% | 65.89% | 20.93% | 81.40% |
| gemma4 | 27.91% | 74.42% | 16.28% | 84.50% | 37.21% | 93.02% |
| qwen3 | 39.53% | 74.42% | 48.06% | 85.27% | 79.07% | 95.35% |

## Tabla E — `parse_ok` rate (capacidad de emitir SQL parseable)

| Modelo | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL |
|---|---|---|---|
| llama3.1 | 17/34 (50%) | 18/34 (53%) | 24/34 (71%) |
| llama3.2 | 21/34 (62%) | 13/34 (38%) | 14/34 (41%) |
| gemma4 | 17/34 (50%) | 30/34 (88%) | 28/34 (82%) |
| qwen3 | 28/34 (82%) | 28/34 (82%) | 28/34 (82%) |

**Lectura.** Separa *capacidad de seguir el formato* (esta tabla) de *calidad semántica del SQL* (Tabla A). Un modelo con `parse_ok` bajo necesita ajustes de infraestructura (grammar, tool_calling, num_ctx); uno con `parse_ok` alto y macro bajo necesita mejoras de razonamiento (RAG, ejemplos, fine-tuning).