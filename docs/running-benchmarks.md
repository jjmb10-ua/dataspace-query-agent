# Cómo ejecutar las pruebas (Capítulo 8)

Referencia rápida de comandos para reproducir las corridas del capítulo 8 del TFG. El razonamiento de diseño de cada benchmark se documenta en [`evaluation.md`](evaluation.md).

## Setup mínimo

```bash
# 1. Ollama corriendo en local con los 4 modelos
ollama pull llama3.1                  # alias :latest, 8B
ollama pull llama3.2:3b
ollama pull gemma4:e2b
ollama pull qwen3:8b

# 2. Comprobar que el factory los resuelve
python -c "from utils.llm_factory import build_llm; [build_llm(m).invoke('hola').content for m in ['llama3.1','llama3.2','gemma4','qwen3']]"
```

## Flags comunes a todos los benches LLM-dependent (8.3, 8.4, 8.5)

| Flag | Qué hace |
|---|---|
| `--model <id>` | Modelo del `eval/models.yaml`. Por defecto `llama3.2`. |
| `--output <ruta>` | Dónde escribir el JSON del informe. Sin él, no se persiste. |
| `--limit N` | Procesa solo las primeras N entradas del corpus. Útil para smoke tests. |
| `--debug` | Imprime DEBUG en consola (incluye el dump del contexto de catálogos). El fichero `logs/run_<timestamp>.log` siempre captura DEBUG completo. |

## Bench 8.1 — Tipos de columna (determinista)

```bash
python -m eval.benchmarks.bench_types
```

No tiene flags relevantes. Corre los 50 casos del corpus, devuelve accuracy y F1 macro. Pasa al 100 % desde el último fix del detector.

## Bench 8.2 — Motor ODRL (determinista)

```bash
python -m eval.benchmarks.bench_odrl
```

Igual que el anterior. 30 casos, sin LLM, pasa al 100 %.

## Bench 8.3 — DCAT vs dadesobertes.gva.es

```bash
# Run completo (10 datasets) sobre el modelo por defecto
python -m eval.benchmarks.bench_dcat --output eval/results/dcat_solo/dcat.json

# Smoke test con un solo dataset y modelo concreto
python -m eval.benchmarks.bench_dcat --model qwen3 --limit 1

# Subset por nombre (en lugar de los N primeros)
python -m eval.benchmarks.bench_dcat --model gemma4 --package-ids tra-hyr-atmv-horaris-i-rutes san-pub-ev-esperanza-vida

# Con DEBUG en consola para depurar
python -m eval.benchmarks.bench_dcat --model gemma4 --limit 1 --debug
```

**Refrescar el corpus desde el portal** (solo cuando dadesobertes cambia datasets):

```bash
python -m eval.tools.scrape_dadesobertes
```

## Bench 8.4 — NL → ADaS → SQL

```bash
# Run completo (50 queries) sobre llama3.2
python -m eval.benchmarks.bench_extraction --output eval/results/extr_llama32/extraction.json

# Smoke test rápido (5 queries)
python -m eval.benchmarks.bench_extraction --model llama3.2 --limit 5

# Probar otro modelo
python -m eval.benchmarks.bench_extraction --model qwen3 --output eval/results/extr_qwen3/extraction.json
```

## Bench 8.5 — Ablación NL → SQL directo

```bash
# Run completo (31 queries con SQL gold) sobre llama3.2
python -m eval.benchmarks.bench_sql_direct --output eval/results/sql_llama32/sql_direct.json

# Smoke test rápido (5 queries)
python -m eval.benchmarks.bench_sql_direct --model llama3.2 --limit 5
```

## Comparativas multi-modelo (runner unificado)

El runner ejecuta varios benches sobre varios modelos en una sola corrida y deja un `manifest.json` por run.

```bash
# Solo 8.3 sobre los 4 modelos
python -m eval.runner --benchmarks dcat \
  --models llama3.1 llama3.2 gemma4 qwen3 \
  --run-id dcat_multi

# 8.4 + 8.5 sobre los 4 modelos (overnight, ~9-10h)
python -m eval.runner --benchmarks extraction sql_direct \
  --models llama3.1 llama3.2 gemma4 qwen3 \
  --run-id query_multi

# Todo (incluye los deterministas 8.1 y 8.2)
python -m eval.runner --benchmarks all \
  --models llama3.1 llama3.2 gemma4 qwen3 \
  --run-id full_multi
```

> Nota: el runner **no acepta `--limit`** directamente. Para smoke tests usa los benches individuales.

## Tablas y figuras a partir de un run

```bash
# Tabla Markdown comparativa (un fichero por bench)
python -m eval.report --run-ids dcat_multi --markdown eval/results/dcat_multi/comparativa.md

# Figuras PNG (matriz de confusión 8.1, barras 8.2/8.3/8.4/8.5, ablación 8.4 vs 8.5)
python -m eval.plots --run-ids dcat_multi

# Combinar varios runs en una sola tabla/figuras
python -m eval.plots --run-ids dcat_multi query_multi
```

## Estructura de salida

```
eval/results/<run-id>/
├── manifest.json                 ← lista de qué corrió y dónde acabó
├── <model_id>/<bench>.json       ← informe completo por (modelo, bench)
├── _model_agnostic_/<bench>.json ← para 8.1 y 8.2
├── comparativa.md                ← si pasas --markdown a report.py
└── _plots/*.png                  ← si lanzas plots.py
```

Los logs detallados con DEBUG siempre caen en `utils/logs/run_<timestamp>.log`, independientemente del flag `--debug`.
