# extract_agent.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Annotated, Optional, List, Dict, Any
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime
from langgraph.graph.message import add_messages
from langgraph.types import Command
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

# Logging centralizado
from utils.logging_config import get_logger
logger = get_logger(__name__)

# Silenciar las deprecation warnings del checkpoint serializer de LangGraph.
# Los tipos ADaSIntent y compañía se deserializan sin registrar en
# allowed_msgpack_modules; LangGraph emite WARNING por cada uno. No afecta a
# la corrección del checkpoint y ensucia la salida en sesiones interactivas.
import logging as _logging
_logging.getLogger("langgraph.checkpoint.serde.jsonplus").setLevel(_logging.ERROR)

from utils.llm_factory import build_llm
from utils.nodes import (
    node_analyze_query,
    node_ask_clarification,
    node_ask_confirmation,
    node_negotiate
)
from utils.adas_model import ADaSIntent
from table_qa_agent import invoke_table_qa

# Importar carga de catálogos
# En producción, cambiar esta importación por tu API real
from models.catalog import load_catalogs

# ---------- 1) Estado del flujo ----------

class State(TypedDict):
    catalogs: List[Dict[str, Any]]
    messages: Annotated[list, add_messages]
    user_query_intent: Optional[ADaSIntent]
    access_validation: Optional[Dict[str, Any]]
    negotiation_terms: Dict[str, Any]
    query_plan: Optional[Dict[str, Any]]
    result_data: Dict[str, Any]
    iterations: int
    max_iterations: int
    clarification_attempts: int

@dataclass
class Context:
    llm: ChatOllama
    def __post_init__(self): pass


# ---------- 2) Helpers ----------

def build_result_summary(result_data: Dict[str, Any], catalogs: List[Dict[str, Any]]) -> str:
    """
    Construye un resumen en Markdown de los datos extraídos por el Table-QA.

    Args:
        result_data: Resultado devuelto por invoke_table_qa
        catalogs: Catálogos consultados (para mostrar sus nombres)

    Returns:
        Cadena Markdown lista para mostrar al usuario.
    """
    lines = ["# Datos Extraidos", ""]

    catalog_names = [c.get("name", c.get("catalog_id", "N/A")) for c in catalogs]
    lines.append(f"## Catalogos consultados: {len(catalogs)}")
    for name in catalog_names:
        lines.append(f"  - {name}")
    lines.append("")

    if "error" in result_data:
        lines.append(f"[ERROR] {result_data['error']}")
    else:
        aggregates = result_data.get("aggregates", {})
        rows = result_data.get("rows", [])
        columns = result_data.get("columns", [])

        if aggregates:
            lines.append("### Estadisticas Agregadas")
            total_records = aggregates.get("total_records", "N/A")
            if isinstance(total_records, int):
                lines.append(f"- Total registros: {total_records:,}")
            else:
                lines.append(f"- Total registros: {total_records}")
            lines.append(f"- Fuentes exitosas: {aggregates.get('num_sources', 'N/A')}")
            if aggregates.get("global_average"):
                lines.append(f"- Promedio global: {aggregates['global_average']:.2f}")
            lines.append("")

        if rows:
            lines.append(f"**Filas:** {len(rows)}")
            if columns:
                lines.append(f"**Columnas:** {', '.join(columns)}")
            lines.append("")
            lines.append("### Preview (primeras 5 filas)")
            lines.append("```")
            for row in rows[:5]:
                lines.append(str(row))
            lines.append("```")

        if result_data.get("query_plan"):
            lines.append("")
            lines.append("### Query SQL")
            lines.append("```sql")
            lines.append(str(result_data.get("query_plan", "")))
            lines.append("```")

    return "\n".join(lines)


# ---------- 3) Nodos del grafo ----------

def node_compute(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """
    Nodo de ejecución: invoca el subgrafo Table-QA con el intent y los catálogos permitidos.

    Filtra los catálogos a los involucrados en el intent antes de invocar Table-QA.
    Si no hay intent definido, retorna un error sin incrementar iteraciones útiles.

    Returns:
        Actualización de estado con result_data, query_plan e iterations.
    """
    logger.info("--- node_compute (Table-QA Subgraph) ---")
    
    iterations = state.get("iterations", 0) + 1
    catalogs = state.get("catalogs", [])
    intent: ADaSIntent = state.get("user_query_intent")
    terms = state.get("negotiation_terms", {})

    if not intent:
        logger.error("No hay intent definido")
        return {
            "result_data": {"error": "No se definio la intencion de consulta"},
            "query_plan": None,
            "iterations": iterations
        }

    # Filtrar catálogos a los involucrados en el intent
    involved_ids = set(intent.catalogs_involved) if intent.catalogs_involved else set()
    logger.debug(f"Catálogos involucrados según intent: {intent.catalogs_involved} and involved: {involved_ids}")
    if involved_ids:
        catalogs_for_qa = [c for c in catalogs if c.get("catalog_id", c.get("id")) in involved_ids]
    else:
        catalogs_for_qa = catalogs
    logger.info(f"Catalogos para Table-QA: {len(catalogs_for_qa)} de {len(catalogs)} disponibles")

    # Invocar subgrafo Table-QA directamente con ADaSIntent
    result = invoke_table_qa(
        catalogs=catalogs_for_qa,
        user_intent=intent,
        negotiation_terms=terms,
        llm=runtime.context.llm,
        parent_config=None  # En producción, pasar config para threading
    )

    # Procesar resultado
    if result.get("error"):
        return {
            "result_data": {"error": result["error"]},
            "query_plan": None,
            "iterations": iterations
        }

    execution = result.get("execution_results", {})
    query_plan = result.get("query_plan", {})

    return {
        "result_data": {
            "rows": execution.get("rows", []),
            "columns": execution.get("columns", []),
            "aggregates": execution.get("aggregates", {}),
            "total_rows": execution.get("total_rows", 0),
            "execution_time_ms": execution.get("execution_time_ms", 0),
            "sources_used": execution.get("sources_used", 0),
            "query_plan": query_plan.get("sql", "")
        },
        "query_plan": query_plan,
        "iterations": iterations
    }


def node_dashboard(state: State) -> Dict[str, Any]:
    """
    Nodo final: formatea los resultados de la extracción y los envía al usuario.

    Construye un resumen Markdown con los datos obtenidos por node_compute
    y lo añade al historial de mensajes como AIMessage. Solo lista los
    catálogos que el intent involucró, no los cargados en disco.

    Returns:
        Actualización de estado con el mensaje de respuesta final e iterations.
    """
    logger.info("--- node_dashboard ---")
    iterations = state.get("iterations", 0) + 1

    all_catalogs = state.get("catalogs", [])
    intent = state.get("user_query_intent")
    if intent and getattr(intent, "catalogs_involved", None):
        involved_ids = set(intent.catalogs_involved)
        catalogs_consulted = [
            c for c in all_catalogs
            if c.get("catalog_id", c.get("id")) in involved_ids
        ]
    else:
        catalogs_consulted = all_catalogs

    summary = build_result_summary(state.get("result_data", {}), catalogs_consulted)
    final_msg = AIMessage(content=f"He extraido los datos solicitados:\n\n{summary}")
    return {"messages": [final_msg], "iterations": iterations}


# ---------- 4) Construcción del grafo ----------

def build_graph() -> StateGraph:
    """
    Construye el grafo de ejecución del agente.

    Nodos:
        analyze_query     → Extrae intent ADaS y valida acceso ODRL
        ask_clarification → Solicita detalles faltantes al usuario (interrupt)
        ask_confirmation  → Pide confirmación antes de ejecutar (interrupt)
        negotiate         → Gestiona restricciones y transformaciones ODRL (interrupt)
        compute           → Invoca Table-QA y ejecuta la query
        dashboard         → Formatea y muestra los resultados

    Returns:
        StateGraph sin compilar (el caller añade el checkpointer).
    """
    g = StateGraph(State)

    # Nodos de refinamiento de consulta
    g.add_node("analyze_query", node_analyze_query)
    g.add_node("ask_clarification", node_ask_clarification)
    g.add_node("ask_confirmation", node_ask_confirmation)
    g.add_node("negotiate", node_negotiate)
    g.add_node("compute", node_compute)
    g.add_node("dashboard", node_dashboard)

    g.add_edge(START, "analyze_query")
    g.add_edge("compute", "dashboard")
    g.add_edge("dashboard", END)

    return g


# ---------- 5) Punto de entrada ----------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-Catalog Query Extraction Agent")
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Identificador de modelo en eval/models.yaml (o un tag Ollama directo). "
            "Por defecto usa la variable de entorno AGENT_MODEL o 'llama3.1'."
        ),
    )
    args = parser.parse_args()

    print("=== Agente de Consultas Multi-Catalogo ===")
    print("Este agente refina consultas sobre MULTIPLES catalogos y ejecuta queries SQL complejas.\n")

    # Inicializar LLM y contexto
    llm = build_llm(args.model)
    ctx = Context(llm=llm)

    # Compilar grafo con checkpointer en memoria
    memory = MemorySaver()
    graph = build_graph().compile(checkpointer=memory)

    # Cargar catálogos desde disco
    # En desarrollo: JSON locales en schemas/catalogs/
    # En producción: cambiar por tu API real
    catalogs = load_catalogs()
    logger.info(f"Catalogos cargados: {len(catalogs)}")

    catalogs_info = []
    for i, cat in enumerate(catalogs, 1):
        prohibitions = cat.get("prohibitions", [])
        sensitivity = cat.get("sensitivity", "low")
        has_trans = "Si" if cat.get("has_transformations") else "No"
        cat_info = (
            f"{i}. {cat['name']} [{sensitivity.upper()}]\n"
            f"   Descripcion: {cat['description']}\n"
            f"   Columnas: {[c['name'] for c in cat['columns']]}\n"
            f"   Prohibiciones: {prohibitions if prohibitions else '(ninguna)'}\n"
            f"   Transformaciones: {has_trans}\n"
        )
        catalogs_info.append(cat_info)
    logger.debug(f"Detalle de catalogos:\n{''.join(catalogs_info)}")

    # Estado inicial del grafo
    state: State = {
        "catalogs": catalogs,
        "messages": [],
        "user_query_intent": None,
        "access_validation": None,
        "negotiation_terms": {},
        "query_plan": None,
        "result_data": {},
        "iterations": 0,
        "max_iterations": 10,
        "clarification_attempts": 0,
    }

    thread_id = "query_session_1"
    config = {"configurable": {"thread_id": thread_id}}
    printed_messages = set()
    awaiting_interrupt = False

    print("Escribe tu consulta sobre este catalogo (o 'salir' para terminar):\n")
    while True:
        try:
            user_input = input(">>> Tu: ")
            logger.info(f">>> Usuario pregunta: {user_input}")

            if user_input.lower() in ["salir", "exit"]:
                print(">>> Agente: Hasta luego!")
                break

            if awaiting_interrupt:
                input_data = Command(resume=user_input)
                awaiting_interrupt = False
            else:
                state["messages"].append(HumanMessage(content=user_input))
                input_data = state

            final_state = None
            for chunk in graph.stream(input_data, context=ctx, config=config, stream_mode="values"):
                final_state = chunk
                msgs = final_state.get("messages", [])
                for i, msg in enumerate(msgs):
                    msg_key = (i, msg.content[:50])
                    if isinstance(msg, AIMessage) and msg_key not in printed_messages:
                        print(f">>> Agente: {msg.content}")
                        logger.info(f">>> Agente responde: {msg.content}")
                        printed_messages.add(msg_key)

            if final_state:
                state = final_state
                if "__interrupt__" in final_state and final_state["__interrupt__"]:
                    awaiting_interrupt = True

        except KeyboardInterrupt:
            print("\n>>> Agente: Sesion interrumpida.")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            import traceback
            traceback.print_exc()
            break
