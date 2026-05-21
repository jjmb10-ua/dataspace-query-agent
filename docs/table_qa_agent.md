# Table-QA Agent (`table_qa_agent.py`)

Subgrafo especializado en planificación, validación y ejecución de queries SQL. Recibe un `ADaSIntent` ya resuelto y devuelve los resultados al agente principal.

## Estado (`TableQAState`)

```python
class TableQAState(TypedDict):
    # Input
    catalogs: List[Dict[str, Any]]       # Catálogos con metadatos y esquemas
    user_intent: ADaSIntent              # Intención refinada del usuario
    negotiation_terms: Dict[str, Any]   # Restricciones ODRL acordadas

    # Fase 1: Planificación
    query_plan: Optional[Dict[str, Any]]
    # {
    #   "sql": str,
    #   "catalogs_used": [str],
    #   "joins": [{left, right, on, type}],
    #   "columns_selected": [str],
    #   "skipped_columns": [str],
    #   "filters_applied": [str],
    #   "explanation": str,
    #   "estimated_rows": int
    # }

    # Fase 2: Validación
    validation_passed: bool
    validation_issues: List[str]

    # Fase 3: Ejecución
    execution_results: Dict[str, Any]
    # {
    #   "rows": [...], "columns": [...], "aggregates": {...},
    #   "total_rows": int, "execution_time_ms": int,
    #   "sources_used": int, "query_executed": str, "retries_used": int
    # }

    # Control
    error: Optional[str]
    sql_retry_count: int   # Máximo 2 reintentos automáticos
    iterations: int
    max_iterations: int
```

## Grafo

```
START → plan_query → validate_query
                         ├─ passed → execute_query → END
                         ├─ issues → request_approval (HITL)
                         │               ├─ sí → execute_query → END
                         │               └─ no → END
                         └─ error → END
```

## Nodos

### `plan_query` (factory `create_node_plan_query`)
- Formatea el contexto de catálogos con `format_catalog_context()`.
- Aplica restricciones de `negotiation_terms`: `aggregation_only`, `requires_anonymization`, `cross_catalog_allowed`.
- Envía al LLM un prompt estructurado con dimensiones, medidas y filtros temporales del `ADaSIntent`.
- El LLM responde con JSON conteniendo la SQL y metadatos del plan.

### `validate_query` (factory `create_node_validate_query`)
Comprobaciones síncronas (sin LLM):
1. SQL no vacía (mínimo 10 caracteres).
2. No `SELECT *` sin `LIMIT` si hay más de 10.000 filas totales.
3. Si `negotiation_terms.aggregation_only` → la SQL debe tener función de agregación.
4. Si `negotiation_terms.requires_anonymization` → no puede seleccionar columnas marcadas como PII en los catálogos.

### `request_approval`
- Se activa solo si hay `validation_issues`.
- Usa `interrupt()` para mostrar los problemas y la SQL propuesta al usuario.
- Devuelve `Command(goto="execute_query")` si el usuario acepta, `Command(goto=END)` si rechaza.

### `execute_query` (factory `create_node_execute_query`)
- **Estado actual: simulado.** No se conecta a ninguna base de datos real.
- Genera filas aleatorias basadas en `columns_selected` y `estimated_rows` del plan.
- Auto-corrección SQL: si la ejecución falla con un error, llama a `regenerate_sql_on_error()` (que invoca al LLM con el error y el contexto). Máximo `MAX_SQL_RETRIES = 2` reintentos.

## Función de invocación

```python
def invoke_table_qa(
    catalogs: List[Dict],
    user_intent: ADaSIntent,
    negotiation_terms: Dict = None,
    llm: ChatOllama = None,
    parent_config: Dict = None
) -> Dict  # {"query_plan", "execution_results", "error", "iterations", "sql_retries"}
```

Compila el subgrafo con `MemorySaver` y lo ejecuta hasta completar o encontrar un interrupt. El `thread_id` se deriva del `parent_config` para trazabilidad.

## Nota

La ejecución SQL es simulada. Para conectar con una fuente real, reemplazar el bloque de simulación en `node_execute_query` por una conexión real (sqlite3, DuckDB, SQLAlchemy, etc.).
