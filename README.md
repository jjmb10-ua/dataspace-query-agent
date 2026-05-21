# DataSpace Query Agent (DSQA)

Sistema multiagente sobre **LangGraph** y **Ollama** que cubre la
gestión federada de datos en espacios de datos soberanos: genera
catálogos JSON-LD conformes a DCAT v3 + CBM + ODRL 2.2 sobre conjuntos
de datos tabulares y permite consultarlos en lenguaje natural con
control de acceso ODRL evaluado en tiempo de consulta. La interacción
humana (HITL) está integrada como pieza explícita del flujo, no como
mecanismo de respaldo.

Proyecto desarrollado como Trabajo de Fin de Grado.

> Este TFG se ha desarrollado en el marco del proyecto CLIO (Descubrimiento
> de datos basado en CatáLogos Inteligentes para espacios de datOs),
> financiado por el Ministerio para la Transformación Digital y de la
> Función Pública de España con fondos NextGenEU (TSI-100130-2024-69).

## Inicio rápido

```bash
# 1. Dependencias
uv sync

# 2. Modelos (Ollama en local en http://127.0.0.1:11434)
ollama pull llama3.1
ollama pull llama3.2:3b
ollama pull gemma4:e2b
ollama pull qwen3:8b

# 3. Verificar la instalación con los benches deterministas
PYTHONIOENCODING=utf-8 uv run python -m eval.runner \
  --benchmarks odrl types --run-id _verify
```

Para detalles completos de instalación, variables de entorno y solución
de problemas comunes, ver [`docs/installation.md`](docs/installation.md).

## Documentación

Toda la documentación del proyecto vive en [`docs/`](docs/):

**Para empezar**
- [`installation.md`](docs/installation.md) — Requisitos, instalación con `uv`, configuración de Ollama y de variables de entorno.
- [`guia-ejecucion.md`](docs/guia-ejecucion.md) — Uso interactivo de los dos agentes desde terminal.

**Arquitectura**
- [`architecture.md`](docs/architecture.md) — Visión global del sistema y la infraestructura compartida.
- [`catalog_agent.md`](docs/catalog_agent.md) — Agente de catalogación (CSV → JSON-LD).
- [`extract_agent.md`](docs/extract_agent.md) — Agente de extracción de intención (NL → ADaS) con HITL y ODRL.
- [`table_qa_agent.md`](docs/table_qa_agent.md) — Subagente Table-QA (ADaS → SQL).
- [`adas_model.md`](docs/adas_model.md) — Modelo ADaS de Rafanelli.
- [`negotiation_and_odrl.md`](docs/negotiation_and_odrl.md) — Motor ODRL 2.2 y flujo de negociación HITL.
- [`diff-json.md`](docs/diff-json.md) — Anatomía de los catálogos JSON-LD.

**Evaluación**
- [`evaluation.md`](docs/evaluation.md) — Visión general del sistema de benchmarks.
- [`running-benchmarks.md`](docs/running-benchmarks.md) — Comandos concretos para reproducir las corridas del capítulo 8.

## Arquitectura

Tres agentes encadenados por LangGraph que comparten infraestructura
(catálogos JSON-LD, modelo ADaS, motor ODRL, factory de LLMs):

```
┌─────────────────────┐
│  catalog_agent.py   │  Genera catálogos a partir de CSV
│  (interactivo /     │  (DCAT v3 + CBM + ODRL 2.2)
│   batch / headless) │
└─────────┬───────────┘
          │ escribe JSON-LD
          ▼
┌─────────────────────┐
│ schemas/catalogs/   │  Almacén de catálogos
└─────────┬───────────┘
          │ carga
          ▼
┌─────────────────────┐
│  extract_agent.py   │  REPL conversacional (NL → ADaS intent)
│  (HITL: clarif.,    │  con evaluación ODRL y negociación
│   confirm., negot.) │
└─────────┬───────────┘
          │ delega
          ▼
┌─────────────────────┐
│  table_qa_agent.py  │  Subagente: planifica SQL y simula ejecución
└─────────────────────┘
```

Para una explicación detallada de cada agente, los grafos LangGraph,
la infraestructura LLM compartida y el sistema de slugs canónicos ver
[`docs/architecture.md`](docs/architecture.md).

## Sistema de evaluación

`eval/` contiene un marco de evaluación reproducible con seis
benchmarks complementarios:

| ID | Sección | Mide |
|---|---|---|
| `types` | 8.1 | Inferencia determinista de tipos de columna |
| `odrl` | 8.2 | Motor de evaluación ODRL (30 casos × 9 patrones) |
| `dcat` | 8.3 | Conformidad DCAT con BERTScore + LLM-judge + κ de Cohen |
| `extraction` | 8.4 | NL → ADaS → SQL extremo a extremo |
| `sql_from_gold` | 8.4b | Ablación: gold ADaS → SQL (techo del planner) |
| `sql_direct` | 8.5 | Ablación: NL → SQL directo, sin la capa ADaS |

Los corpus están versionados en `eval/corpora/`, los jueces en
`eval/judges/` y un runner común orquesta `modelo × bench`. Las dos
corridas citadas en la memoria (`ablation_full_v1` y `dcat_v2_run`)
están versionadas en `eval/results/`.

Documentación del marco de evaluación:
[`docs/evaluation.md`](docs/evaluation.md). Comandos concretos para
reproducir las corridas: [`docs/running-benchmarks.md`](docs/running-benchmarks.md).

## Estructura del repositorio

```
.
├── catalog_agent.py         Agente 1 — generación de catálogos
├── extract_agent.py         Agente 2 — consultas interactivas
├── table_qa_agent.py        Subagente — planificación SQL
├── pyproject.toml           Dependencias del proyecto (uv)
├── uv.lock                  Lockfile reproducible
├── .env.example             Plantilla de variables de entorno
├── docs/                    Documentación del proyecto
│   ├── README.md            Índice
│   ├── installation.md      Instalación y configuración
│   ├── architecture.md      Visión global del sistema
│   ├── evaluation.md        Sistema de benchmarks
│   ├── catalog_agent.md     Documentación del agente 1
│   ├── extract_agent.md     Documentación del agente 2
│   ├── table_qa_agent.md    Documentación del subagente
│   ├── adas_model.md        Modelo ADaS de Rafanelli
│   ├── negotiation_and_odrl.md   Motor ODRL 2.2
│   ├── diff-json.md         Anatomía de los catálogos JSON-LD
│   ├── guia-ejecucion.md    Uso interactivo de los agentes
│   └── running-benchmarks.md     Comandos de los benches
├── eval/                    Marco de evaluación
│   ├── runner.py            Orquestador (modelo × bench)
│   ├── report.py            Tablas Markdown descriptivas + ablación
│   ├── plots.py             Figuras PNG
│   ├── models.yaml          Registro declarativo de modelos
│   ├── benchmarks/          Implementación de los 6 benches
│   ├── corpora/             Corpus curados (versionados en git)
│   ├── judges/              Jueces (ADaS-diff, SQL-diff, DCAT-diff, kappa)
│   ├── results/             Reportes JSON por corrida
│   └── tools/               Scripts auxiliares (scraper, probe)
├── models/                  Modelos de dominio
│   ├── catalog.py           Carga y normalización de catálogos
│   └── access_claim.py      Claims de identidad y propósito
├── schemas/
│   └── catalogs/            Catálogos JSON-LD generados
├── utils/                   Utilidades del sistema
│   ├── adas_model.py        Modelo ADaS (intent, summarizability)
│   ├── batch_catalog.py     Orquestación batch con caché SHA-256
│   ├── llm_factory.py       Construcción centralizada de LLMs
│   ├── llm_schemas.py       Pydantic schemas para structured output
│   ├── llm_structured.py    Punto único de invocación con grammar mode
│   ├── refine_intent.py     Extracción NL → ADaS (HITL-aware)
│   ├── temporal_helpers.py  Filtros temporales en lenguaje natural
│   ├── type_inference.py    Detector determinista de tipos
│   ├── logging_config.py    Configuración del logging estándar
│   ├── nodes/               Nodos LangGraph del agente de consulta
│   └── odrl/                Motor ODRL 2.2 completo
└── datasets/raw-data/       Ficheros CSV de ejemplo (servicios de agua, Alicante)
```

## Modelos soportados

El registro `eval/models.yaml` declara los cuatro modelos del banco de
evaluación. Cualquiera puede invocarse con `--model <id>` en los benches
o vía la variable de entorno `AGENT_MODEL`:

| ID | Backend | Proveedor | Parámetros |
|---|---|---|---|
| `llama3.1` | Ollama | Meta | 8 B densos |
| `llama3.2` | Ollama | Meta | 3 B densos |
| `gemma4` | Ollama | Google (Edge) | ~2.3 B activos |
| `qwen3` | Ollama | Alibaba | 8 B densos |

El factory aplica de forma transparente `num_ctx=8192`, anti-loop
penalty, timeout y otros parámetros que el grammar mode de Ollama
necesita para emitir JSON válido de forma estable. Detalles en
[`docs/architecture.md`](docs/architecture.md).

## Licencia

Este proyecto se publica con fines académicos en el marco del TFG
correspondiente. Ver `LICENSE` para los términos exactos.
