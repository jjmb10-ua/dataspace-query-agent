# Arquitectura del sistema

El sistema **DataSpace Query Agent** (DSQA) se compone de tres agentes
basados en LangGraph que cubren el ciclo completo desde la publicación
de un conjunto de datos hasta su consulta con control de acceso. Los
tres comparten infraestructura (catálogos JSON-LD, modelo ADaS, motor
ODRL, factory de LLMs) pero son independientes en ejecución.

## Visión general

```
                        ┌────────────────────────────┐
                        │ Datos crudos (CSV)         │
                        └─────────────┬──────────────┘
                                      │
                                      ▼
                        ┌────────────────────────────┐
                        │    catalog_agent.py        │   ◄── Agente 1: catalogación
                        │  CSV → JSON-LD             │
                        │  (HITL para gobernanza)    │
                        └─────────────┬──────────────┘
                                      │ escribe
                                      ▼
                        ┌────────────────────────────┐
                        │  schemas/catalogs/*.json   │
                        └─────────────┬──────────────┘
                                      │ carga
                                      ▼
                        ┌────────────────────────────┐
                        │    extract_agent.py        │   ◄── Agente 2: consulta
                        │  NL → ADaS intent          │
                        │  (HITL si ambigüedad o     │
                        │   restricciones ODRL)      │
                        └─────────────┬──────────────┘
                                      │ delega
                                      ▼
                        ┌────────────────────────────┐
                        │    table_qa_agent.py       │   ◄── Subagente: ejecución
                        │  ADaS → SQL → resultados   │
                        └────────────────────────────┘
```

## Agente 1 — Catalogación (`catalog_agent.py`)

Lee un fichero tabular y genera un catálogo JSON-LD que cumple
DCAT v3, Dublin Core Terms (`dct:`), Common Business Model (`cbm:`)
y ODRL 2.2. Soporta tres modos:

- **Interactivo** (`python catalog_agent.py <fichero>`): genera
  metadatos con el LLM, los muestra al usuario y permite iteración
  por feedback (HITL). Después solicita campos de gobernanza
  (`participantId`, `license`, `accessRights`, `isSampleOf`) y
  finalmente define la política ODRL.
- **Headless** (`--skip-review`): salta la revisión humana y los
  campos de gobernanza. Pensado para benchmarks reproducibles.
- **Batch** (`--batch`): procesa toda una carpeta. Mantiene una caché
  de hashes SHA-256 (`schemas/.dataset_hash_cache.json`) para saltar
  ficheros ya catalogados sin cambios.

Para más detalle ver [`catalog_agent.md`](catalog_agent.md).

## Agente 2 — Consulta (`extract_agent.py`)

Carga los catálogos y abre un REPL interactivo. El flujo LangGraph del
agente tiene cuatro nodos:

```
START → analyze_query ─┬─→ ask_clarification (HITL si ambigüedad)
                       ├─→ negotiate         (HITL si restricciones ODRL)
                       └─→ ask_confirmation  (HITL siempre)
                              │
                              ▼
                          compute → END (delegando en table_qa_agent)
```

El nodo `analyze_query` invoca `extract_query_intent()` (en
`utils/refine_intent.py`), que extrae un `ADaSIntent` —la 6-tupla
de Rafanelli— bajo un schema dinámicamente restringido a los
*slugs* de catálogo disponibles. La restricción `Literal[*slugs]`
viaja al JSON Schema que Ollama usa como gramática de decodificación,
de modo que el LLM no puede alucinar identificadores de catálogo.

Para más detalle ver [`extract_agent.md`](extract_agent.md).

## Subagente — Table-QA (`table_qa_agent.py`)

Recibe un `ADaSIntent` ya resuelto y los términos de la negociación
ODRL (transformaciones obligatorias, columnas redactadas) y planifica
la SQL. Ejecuta validación sintáctica con `sqlglot` antes de simular
los resultados. Las consultas no se ejecutan contra un motor real en
esta versión; queda recogido en el capítulo de trabajo futuro de la
memoria.

Para más detalle ver [`table_qa_agent.md`](table_qa_agent.md).

## Infraestructura compartida

### Modelo ADaS

`utils/adas_model.py` implementa la 6-tupla ADaS (`phenomenon`,
`explicit_categories`, `implicit_categories`, `summary_attributes`,
`aggregation_type`, `catalogs_involved`) y la matriz de
*summarizability* de Rafanelli (qué funciones de agregación son
semánticamente válidas para cada tipo de medida). Para más detalle
ver [`adas_model.md`](adas_model.md).

### Factory de LLMs

`utils/llm_factory.py` construye instancias de `ChatOllama` desde el
registro declarativo en `eval/models.yaml`. Configura por defecto los
parámetros que el sistema necesita para que el grammar mode de Ollama
funcione de forma estable:

| Parámetro | Valor | Razón |
|---|---|---|
| `num_ctx` | `8192` | El contexto efectivo del prompt llega a ~5500 tokens (catálogos + reglas + ejemplo). El valor por defecto de Ollama (2048) trunca silenciosamente el prompt desde el inicio. |
| `repeat_penalty` | `1.3` | Rompe los bucles de repetición que afectan a Gemma 4 Edge dentro de strings JSON largos. |
| `repeat_last_n` | `256` | Ventana sobre la que aplica `repeat_penalty`. |
| `num_predict` | `2048` | Cota superior de tokens generados por llamada, como red de seguridad. |
| `disable_streaming` | `True` | Necesario para que el timeout HTTP se aplique al tiempo total y no se renueve a cada token. |
| `client_kwargs.timeout` | `180` | Tres minutos por llamada. Si Ollama cuelga, el cliente corta. |

### Salida estructurada

`utils/llm_structured.py` expone `invoke_structured(llm, schema, prompt)`,
el único punto del proyecto donde se invoca al LLM con un schema
Pydantic. Construye una variante del cliente con
`llm.bind(format=schema_json)` —el atajo que activa el grammar mode de
Ollama vía JSON Schema— y valida la respuesta contra el schema. Si la
primera invocación falla (timeout, schema rechazado), cae a un patrón
de respaldo (`invoke + clean + json.loads`) para no perder casos en
modelos con backend inestable.

### Slug canónico

Cada JSON-LD de catálogo declara un campo `dspace:slug` corto y
estable (`kiosks`, `taxi`, `sewage`, …) que es el identificador que el
LLM ve en los prompts, emite en SQL, y compara el juez del bench.
El campo `@id` mantiene el UUID original para trazabilidad
documental. La normalización ocurre en `models/catalog.py:_normalize_dataset`.

## Sistema de evaluación

El marco de evaluación es independiente de los agentes pero comparte
las mismas utilidades de LLM. Vive en `eval/` y se documenta en
[`evaluation.md`](evaluation.md).
