# Evaluación

El marco de evaluación implementa los seis benchmarks del capítulo 8 de
la memoria. Está organizado en cuatro piezas que se combinan vía un
runner común:

```
   eval/
   ├── runner.py           Orquestador (modelo × bench)
   ├── report.py           Genera tablas descriptivas y de ablación en Markdown
   ├── plots.py            Genera figuras PNG
   ├── models.yaml         Registro declarativo de modelos
   ├── benchmarks/         Implementación de los 6 benches
   ├── corpora/            Corpus curados (versionados en git)
   ├── judges/             Jueces (comparan predicción contra gold)
   └── tools/              Scripts auxiliares (scraper, probes)
```

Cada bench expone `run_bench(model_id, output_path, ...)` y produce un
JSON con `meta`, `aggregate` y `records`. El runner los descubre, los
ejecuta sobre el conjunto de modelos solicitado y agrega los manifiestos.

## Los seis benchmarks

| ID | Sección | Tipo | Mide |
|---|---|---|---|
| `types` | 8.1 | model-agnostic | Inferencia determinista de tipos de columna (50 casos, mayoría temporales en castellano) |
| `odrl` | 8.2 | model-agnostic | Motor de evaluación ODRL contra 30 casos × 9 patrones |
| `dcat` | 8.3 | per-modelo | Conformidad DCAT: BERTScore semántico + LLM-judge + anotación humana + Cohen κ |
| `extraction` | 8.4 | per-modelo | Cadena completa NL → ADaS intent → SQL (53 consultas, 5 categorías de complejidad) |
| `sql_from_gold` | 8.4b | per-modelo | Ablación: gold ADaS → SQL (techo del planificador) |
| `sql_direct` | 8.5 | per-modelo | Ablación: NL → SQL directo, sin la capa ADaS |

Los dos primeros son deterministas: no dependen del LLM y deben pasar
al 100 % en cualquier configuración. Los cuatro siguientes son
per-modelo: producen una corrida distinta por cada modelo del registro.

## Los jueces

Comparan una predicción contra una referencia (gold) y devuelven un
diccionario de métricas.

| Juez | Compara | Métrica principal |
|---|---|---|
| `eval/judges/adas_diff.py` | dos `ADaSIntent` | Macro F1 por componente (explicit_categories, implicit_categories, summary_attributes, catalogs_involved) + acierto binario sobre `aggregation_type` y `requires_join` |
| `eval/judges/sql_diff.py` | dos cadenas SQL | Signatura AST con `sqlglot` (tablas, columnas SELECT, agregaciones, GROUP BY, presencia de JOIN y WHERE) |
| `eval/judges/dcat_diff_v2.py` | dos catálogos JSON-LD | BERTScore F1 sobre `title` y `description` + F1 exacto sobre columnas + accuracy sobre tipos |
| `eval/judges/compute_kappa.py` | anotación humana vs LLM-judge | Cohen κ por criterio |

El juez DCAT v2 reemplaza al juez anterior basado en Jaccard léxico,
que penalizaba paráfrasis semánticamente correctas. La justificación
metodológica está en la sección 8.3 de la memoria.

## El runner

`eval/runner.py` orquesta la ejecución del subconjunto de benches y
modelos solicitado:

```bash
PYTHONIOENCODING=utf-8 uv run python -m eval.runner \
  --benchmarks extraction sql_from_gold sql_direct \
  --models llama3.1 llama3.2 gemma4 qwen3 \
  --run-id ablation_full_v1
```

Genera la estructura:

```
eval/results/ablation_full_v1/
├── manifest.json
├── llama3.1/
│   ├── extraction.json
│   ├── sql_from_gold.json
│   └── sql_direct.json
├── llama3.2/...
├── gemma4/...
└── qwen3/...
```

Para benches model-agnostic, el subdirectorio se llama
`_model_agnostic_` en lugar del id de modelo.

Comandos comunes:

```bash
# Listar benches disponibles
uv run python -m eval.runner --list

# Solo los deterministas (rápido, sin LLM)
uv run python -m eval.runner --benchmarks odrl types --run-id _quick

# Ejecutar un bench concreto sobre un solo modelo
uv run python -m eval.benchmarks.bench_dcat_v2 --model qwen3 --limit 1
```

Para comandos completos del capítulo 8 ver
[`running-benchmarks.md`](running-benchmarks.md).

## El generador de tablas

`eval/report.py` lee los JSON de un run y produce dos artefactos
Markdown listos para pegar en la memoria:

```bash
uv run python -m eval.report --run-ids ablation_full_v1 \
  --markdown eval/results/ablation_full_v1/descriptivas.md \
  --ablation eval/results/ablation_full_v1/ablacion.md
```

- `descriptivas.md` — una tabla por bench con los modelos en columnas
  (cobertura de los hallazgos puramente cuantitativos).
- `ablacion.md` — las cinco tablas de ablación que defienden las
  hipótesis H4–H7 del capítulo 8 (Tabla A: comparativa SQL en los tres
  regímenes; Tabla B: por categoría sobre dos modelos bandera; Tabla C:
  latencias; Tabla D: subcomponentes del intent; Tabla E: `parse_ok`).

## El generador de figuras

`eval/plots.py` produce las figuras PNG del capítulo 8 a partir de los
mismos JSON:

```bash
uv run python -m eval.plots --run-ids ablation_full_v1
```

Las figuras se escriben en `eval/results/<run-id>/_plots/`.

## El registro de modelos

`eval/models.yaml` declara cada modelo con su backend, tag del modelo,
temperatura y metadatos informativos (capacidad de structured output,
notas para la memoria). El factory `utils/llm_factory.py` consume ese
registro y aplica los parámetros transversales (`num_ctx`,
`repeat_penalty`, timeout) a todas las instancias.

Para añadir un modelo nuevo basta con declararlo en `models.yaml` y
pullearlo con `ollama pull <tag>`; el bench lo acepta inmediatamente
mediante `--model <id>` sin tocar código.

## Reproducibilidad

Los dos runs citados en la memoria (`ablation_full_v1` para los
benches NL→SQL y `dcat_v2_run` para el de catalogación) están
versionados en `eval/results/` como excepción al `.gitignore` general
que ignora el resto de runs. Cualquier persona puede regenerar las
tablas de la memoria ejecutando `eval/report.py` sobre esos
directorios.

Los corpus (`eval/corpora/`) son ficheros JSON estáticos versionados
en git: el bench es completamente reproducible sin acceso a la red
salvo el caso del benchmark DCAT, que requiere los CSV originales de
`eval/corpora/dcat_downloads/` (también versionados).

## Anotación humana y juez LLM (DCAT v2)

El bench DCAT v2 combina tres anotaciones independientes sobre los
mismos 40 catálogos generados (4 modelos × 10 datasets):

1. **Automática objetiva** (BERTScore, field_f1, type_accuracy) —
   se calcula durante el bench.
2. **LLM-as-a-judge** — la rúbrica está en
   `eval/judges/prompt_dcat_judge.md`. Evalúa `correct` y `concise`
   sobre `title` y `description` siguiendo cuatro reglas explícitas
   (idioma, sin provenance alucinada, scope geográfico exacto,
   abreviaciones aceptadas).
3. **Anotación humana** — el operador rellena
   `eval/results/<run-id>/human_annotation_sheet.csv` siguiendo la
   misma rúbrica. Los scripts `csv_to_jsonl.py` y `template_to_csv.py`
   facilitan la conversión entre formatos.

Una vez ambas anotaciones están listas:

```bash
uv run python -m eval.judges.compute_kappa \
  --human eval/results/dcat_v2_run/human_annotations.jsonl \
  --llm eval/results/dcat_v2_run/judge_outputs.jsonl \
  --output eval/results/dcat_v2_run/kappa.json
```

Devuelve Cohen κ por criterio y un κ global, con la interpretación
según Landis y Koch (1977).
