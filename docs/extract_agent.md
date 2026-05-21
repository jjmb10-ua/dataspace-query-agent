# Extract Agent (`extract_agent.py`)

Agente conversacional que traduce consultas en lenguaje natural a queries SQL mediante el modelo ADaS, con control de acceso ODRL y subgrafo Table-QA para la ejecución.

## Estado (`State`)

```python
class State(TypedDict):
    catalogs: List[Dict[str, Any]]        # Catálogos cargados desde schemas/catalogs/
    messages: Annotated[list, add_messages]  # Historial de conversación
    user_query_intent: Optional[ADaSIntent]  # Intent extraído del LLM
    access_validation: Optional[Dict]     # Resultado de evaluación ODRL
    negotiation_terms: Dict[str, Any]     # Términos acordados tras negociación ODRL
    query_plan: Optional[Dict[str, Any]]  # Plan SQL devuelto por Table-QA
    result_data: Dict[str, Any]           # Resultados de ejecución
    iterations: int
    max_iterations: int                   # Límite anti-bucle (default: 10)
    clarification_attempts: int
```

## Grafo

```
START → analyze_query
         ├─ gaps → ask_clarification → analyze_query  (bucle)
         ├─ ODRL restrictions → negotiate → ask_confirmation
         └─ ok → ask_confirmation
ask_confirmation → compute → dashboard → END
```

## Nodos

### `analyze_query` (`utils/nodes/analyze_query.py`)
- Envía la consulta del usuario + descripción de todos los catálogos al LLM.
- El LLM devuelve un `ADaSIntent` estructurado con columnas, agregaciones y filtros.
- Evalúa las políticas ODRL del catálogo contra el perfil de usuario activo.
- Enruta condicionalmente: si hay gaps semánticos → `ask_clarification`, si hay restricciones ODRL → `negotiate`, si todo ok → `ask_confirmation`.

### `ask_clarification` (`utils/nodes/ask_clarification.py`)
- Usa `interrupt()` para pausar el grafo y pedir al usuario que concrete su consulta.
- Al reanudar, reenvía al inicio del bucle (`analyze_query`).
- `clarification_attempts` controla el número máximo de rondas.

### `negotiate` (`utils/nodes/negotiate.py`)
- Se activa cuando ODRL permite el acceso pero con condiciones (ej. solo agregaciones, sin PII).
- Usa `interrupt()` para mostrar las restricciones al usuario y pedir aceptación.
- Si el usuario acepta, actualiza `negotiation_terms` con las condiciones pactadas.
- Si rechaza, termina el flujo.

### `ask_confirmation` (`utils/nodes/ask_confirmation.py`)
- Muestra un resumen legible del `ADaSIntent` (fenómeno, GROUP BY, WHERE, SELECT).
- Usa `interrupt()` para solicitar confirmación del usuario antes de ejecutar la query.

### `node_compute`
- Filtra los catálogos a los involucrados en `user_query_intent.catalogs_involved`.
- Invoca `invoke_table_qa(catalogs, intent, negotiation_terms, llm)`.
- Mapea el resultado al campo `result_data`.

### `node_dashboard`
- Construye un resumen Markdown con `build_result_summary()`.
- Incluye: catálogos consultados, estadísticas agregadas, preview de filas, SQL ejecutada.
- Añade el mensaje final al historial como `AIMessage`.

## Contexto y LLM

```python
@dataclass
class Context:
    llm: ChatOllama  # llama3.1 en http://127.0.0.1:11434
```

El LLM se pasa a los nodos via `Runtime[Context]` de LangGraph.

## Ejecución

```bash
uv run python extract_agent.py
```

No acepta argumentos. Requiere catálogos previos en `schemas/catalogs/`. Usa `MemorySaver` para persistencia del estado entre turnos de conversación.
