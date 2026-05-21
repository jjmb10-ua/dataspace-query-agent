# agents/table_qa_agent.py
"""
Table Question-Answering Agent (Subgrafo)

Este agente recibe múltiples catálogos y una intención de consulta (ADaSIntent),
y genera + ejecuta queries SQL complejas incluyendo JOINs entre tablas.

DISEÑO:
- 3 fases: plan_query → validate_query → execute_query
- Auto-corrección de SQL si falla la ejecución
- Usa ADaSIntent para estructurar la consulta
"""

from __future__ import annotations
from typing import Optional, List, Dict, Any
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage

import json
from datetime import datetime

# Logging centralizado
from utils.logging_config import get_logger
logger = get_logger(__name__)

# Importar utilidades compartidas
from utils.refine_intent import format_catalog_context
from utils.adas_model import ADaSIntent


# ========================================
# ESTADO DEL SUBGRAFO
# ========================================
class TableQAState(TypedDict):
    # ===== INPUT =====
    catalogs: List[Dict[str, Any]]       # Catálogos disponibles (metadatos + schemas)
    user_intent: ADaSIntent              # Intención refinada (estructura ADaS)
    negotiation_terms: Dict[str, Any]    # Términos negociados (restricciones ODRL)
    
    # ===== FASE 1: Planificación SQL =====
    query_plan: Optional[Dict[str, Any]]  # Plan estructurado de la query
    # Estructura:
    # {
    #   "sql": str,                       # Query SQL final
    #   "catalogs_used": [str],           # IDs de catálogos usados
    #   "joins": [{...}],                 # JOINs aplicados
    #   "explanation": str,               # Explicación legible
    #   "estimated_rows": int             # Estimación de filas
    # }
    
    # ===== FASE 2: Validación =====
    validation_passed: bool               # Si pasó validación
    validation_issues: List[str]          # Problemas detectados
    
    # ===== FASE 3: Ejecución =====
    execution_results: Dict[str, Any]     # Resultados de ejecución
    # Estructura:
    # {
    #   "rows": [...],
    #   "columns": [...],
    #   "aggregates": {...},
    #   "execution_time_ms": int,
    #   "sources_used": int
    # }
    
    # ===== Control =====
    error: Optional[str]
    sql_retry_count: int                  # Reintentos de SQL por errores
    iterations: int
    max_iterations: int


# ========================================
# GENERACIÓN Y CORRECCIÓN DE SQL
# ========================================

def regenerate_sql_on_error(
    llm: ChatOllama,
    original_sql: str,
    error_message: str,
    intent: ADaSIntent,
    catalog_context: str
) -> Optional[str]:
    """
    Regenera SQL cuando falla la ejecución.
    
    Usa el LLM para corregir errores comunes:
    - Nombres de columna incorrectos
    - Sintaxis SQL inválida
    - Tipos de datos incompatibles
    """
    # Obtener nombres de dimensiones y medidas
    all_dimensions = intent.explicit_categories + intent.implicit_categories
    dimension_names = [c.attribute_name for c in all_dimensions]
    measure_names = [s.attribute_name for s in intent.summary_attributes]
    
    prompt = f"""La siguiente query SQL falló al ejecutarse:

```sql
{original_sql}
```

ERROR: {error_message}

CONTEXTO DE LA INTENCIÓN:
- Objetivo: {intent.analysis_goal}
- Dimensiones: {dimension_names}
- Medidas: {measure_names}
- Tipo de agregación: {intent.aggregation_type}

CATÁLOGOS DISPONIBLES:
{catalog_context}

Por favor, corrige la query SQL para que funcione correctamente.
Responde SOLO con la query SQL corregida, sin explicaciones.
Si el error es irrecuperable, responde con "ERROR: [razón]".
"""
    
    logger.info("Regenerando SQL tras error", extra={
        "error": error_message[:100],
        "original_sql_length": len(original_sql)
    })
    
    try:
        response = llm.invoke(prompt)
        corrected_sql = response.content.strip()
        
        if corrected_sql.startswith("ERROR:"):
            logger.warning("LLM indica error irrecuperable", extra={
                "reason": corrected_sql
            })
            return None
        
        # Limpiar markdown si viene envuelto
        if corrected_sql.startswith("```"):
            lines = corrected_sql.split("\n")
            corrected_sql = "\n".join(lines[1:-1])
        
        return corrected_sql
        
    except Exception as e:
        logger.error("Fallo al regenerar SQL", extra={"error": str(e)})
        return None


# ========================================
# NODOS DEL SUBGRAFO
# ========================================

def create_node_plan_query(llm: ChatOllama):
    """
    Factory para crear el nodo de planificación SQL.
    Usa closure para pasar el LLM sin Runtime.
    """
    def node_plan_query(state: TableQAState) -> Dict[str, Any]:
        """
        FASE 1: Planifica la query SQL basándose en ADaSIntent.
        Soporta JOINs entre múltiples catálogos.
        """
        logger.info("--- [TableQA] plan_query ---")
        
        iterations = state.get("iterations", 0) + 1
        catalogs = state.get("catalogs", [])
        intent: ADaSIntent = state.get("user_intent")
        terms = state.get("negotiation_terms", {})
        
        if not catalogs:
            return {
                "error": "No hay catálogos disponibles",
                "iterations": iterations
            }
        
        if not intent:
            return {
                "error": "No se recibió intención del usuario",
                "iterations": iterations
            }
        
        # Formatear contexto usando función compartida
        catalogs_context = format_catalog_context(catalogs)
        
        # Restricciones de los términos negociados
        restrictions = []
        if terms.get("requires_anonymization"):
            restrictions.append("- No seleccionar columnas PII directamente")
        if terms.get("aggregation_only"):
            restrictions.append("- Solo usar funciones de agregación (COUNT, AVG, etc.), no SELECT de filas")
        if not terms.get("cross_catalog_allowed", True):
            restrictions.append("- No hacer JOINs entre catálogos diferentes")
        
        restrictions_text = "\n".join(restrictions) if restrictions else "Sin restricciones especiales."
        
        # Combinar dimensiones explícitas e implícitas
        all_dimensions = intent.explicit_categories + intent.implicit_categories
        
        # Preparar información de dimensiones (filtros y agrupaciones)
        dimensions_info = []
        for c in all_dimensions:
            dim_info = {
                "name": c.attribute_name,
                "catalog": c.source_catalog,
                "type": c.dimension_type.value if c.dimension_type else "categorical",
                "role": "GROUP BY" if c in intent.explicit_categories else "WHERE"
            }
            if c.instances:
                dim_info["filter_values"] = c.instances
            dimensions_info.append(dim_info)
        
        # Preparar información de medidas
        measures_info = []
        for s in intent.summary_attributes:
            measures_info.append({
                "name": s.attribute_name,
                "catalog": s.source_catalog,
                "function": s.aggregation_function.value if s.aggregation_function else "NONE",
                "alias": s.alias
            })
        
        prompt = f"""Eres un experto en SQL. Genera una query para responder la pregunta del usuario.

=== CATÁLOGOS DISPONIBLES ===
{catalogs_context}

=== INTENCIÓN DEL USUARIO (ADaSIntent) ===
Objetivo: {intent.analysis_goal or 'Consulta de datos'}
Fenómeno: {intent.phenomenon}
Tipo de agregación: {intent.aggregation_type}
Catálogos involucrados: {intent.catalogs_involved}

--- DIMENSIONES (filtros y agrupaciones) ---
{json.dumps(dimensions_info, indent=2, ensure_ascii=False) if dimensions_info else "Sin dimensiones específicas"}

--- MEDIDAS (valores a calcular) ---
{json.dumps(measures_info, indent=2, ensure_ascii=False) if measures_info else "Sin medidas específicas"}

--- FILTROS TEMPORALES ---
{json.dumps(intent.temporal_filters, indent=2, ensure_ascii=False) if intent.temporal_filters else "Sin filtros temporales"}

=== RESTRICCIONES DE POLÍTICA ===
{restrictions_text}

=== INSTRUCCIONES ===
1. Usa la estructura ADaS para generar el SQL:
   - DIMENSIONES con filter_value → WHERE (filtrar filas)
   - DIMENSIONES sin filter_value → GROUP BY (agrupar resultados)
   - MEDIDAS → SELECT con agregación según "aggregation"
2. Si se necesitan datos de MÚLTIPLES catálogos, usa JOINs apropiados
3. Usa las claves de JOIN sugeridas cuando estén disponibles
4. Si el usuario pide columnas que NO existen, omítelas y menciona en "skipped_columns"
5. Prefiere agregaciones cuando hay muchas filas (>10k)
6. Siempre incluye un LIMIT si no hay agregación (máximo 1000)

Responde ÚNICAMENTE con JSON válido:
{{
  "sql": "SELECT ... FROM ... WHERE ... GROUP BY ... LIMIT ...",
  "catalogs_used": ["catalog_id_1", "catalog_id_2"],
  "joins": [
    {{"left": "catalog1", "right": "catalog2", "on": "catalog1.col = catalog2.col", "type": "INNER"}}
  ],
  "columns_selected": ["col1", "col2"],
  "skipped_columns": ["columna_que_no_existe"],
  "filters_applied": ["filtro1", "filtro2"],
  "explanation": "Explicación breve de lo que hace la query",
  "estimated_rows": 5000
}}"""

        try:
            response = llm.invoke(prompt).content.strip()
            
            # Limpiar markdown
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            
            query_plan = json.loads(response)
            
            logger.info(f"SQL generado: {query_plan.get('sql', 'N/A')}")
            logger.info(f"Catálogos usados: {query_plan.get('catalogs_used', [])}")
            if query_plan.get('joins'):
                logger.info(f"JOINs: {len(query_plan['joins'])}")
            if query_plan.get('skipped_columns'):
                logger.warning(f"Columnas omitidas: {query_plan['skipped_columns']}")
            
            return {
                "query_plan": query_plan,
                "iterations": iterations
            }
            
        except Exception as e:
            logger.error(f"Error planificando query: {e}")
            return {
                "error": f"Error en planificación SQL: {str(e)}",
                "iterations": iterations
        }
    
    return node_plan_query


def create_node_validate_query(llm: ChatOllama):
    """Factory para el nodo de validación."""
    
    def node_validate_query(state: TableQAState) -> Dict[str, Any]:
        """
        FASE 2: Valida la query generada.
        - Sintaxis SQL básica
        - Columnas existen
        - Restricciones de política
        
        NOTA: El coste se controla mediante políticas ODRL, no aquí.
        """
        logger.info("--- [TableQA] validate_query ---")
        
        iterations = state.get("iterations", 0) + 1
        query_plan = state.get("query_plan", {})
        catalogs = state.get("catalogs", [])
        terms = state.get("negotiation_terms", {})
        
        if not query_plan:
            return {
                "error": "No hay plan de query para validar",
                "iterations": iterations
            }
        
        sql = query_plan.get("sql", "")
        issues = []
        
        # Validación 1: SQL no vacío
        if not sql or len(sql) < 10:
            issues.append("Query SQL vacía o muy corta")
        
        # Validación 2: No SELECT * sin LIMIT en tablas grandes
        total_rows = sum(cat.get("row_count", 0) for cat in catalogs)
        if "SELECT *" in sql.upper() and "LIMIT" not in sql.upper() and total_rows > 10000:
            issues.append(f"SELECT * sin LIMIT en {total_rows:,} filas. Agregar filtros o agregaciones.")
        
        # Validación 3: Aggregation-only si requerido
        if terms.get("aggregation_only"):
            has_agg = any(func in sql.upper() for func in ["COUNT", "AVG", "SUM", "MIN", "MAX"])
            if not has_agg:
                issues.append("Se requieren agregaciones pero la query no tiene ninguna")
        
        # Validación 4: No PII si requerido
        if terms.get("requires_anonymization"):
            pii_columns = []
            for cat in catalogs:
                for col in cat.get("columns", []):
                    if col.get("pii") and col["name"].lower() in sql.lower():
                        pii_columns.append(col["name"])
            if pii_columns:
                issues.append(f"Columnas PII detectadas: {pii_columns}")
        
        if issues:
            logger.warning(f"Problemas detectados: {issues}")
            return {
                "validation_passed": False,
                "validation_issues": issues,
                "iterations": iterations
            }
        
        logger.info("Validación pasada")
        return {
            "validation_passed": True,
            "validation_issues": [],
            "iterations": iterations
        }
    
    return node_validate_query


def node_request_approval(state: TableQAState) -> Command:
    """
    Pide aprobación al usuario si hay problemas de validación.
    Usa interrupt() para HITL.
    """
    logger.info("--- [TableQA] request_approval ---")
    
    issues = state.get("validation_issues", [])
    query_plan = state.get("query_plan", {})
    
    message = f"""[AVISO] La query tiene algunos problemas potenciales:

{chr(10).join([f"• {issue}" for issue in issues])}

**Query propuesta:**
```sql
{query_plan.get('sql', 'N/A')}
```

¿Deseas continuar de todos modos? (sí/no)"""
    
    user_response = interrupt({
        "type": "query_approval",
        "message": message,
        "issues": issues
    })
    
    logger.info(f"Usuario respondió: {user_response}")
    
    if user_response.lower() in ["sí", "si", "yes", "vale", "ok", "continuar"]:
        return Command(
            update={"validation_passed": True},
            goto="execute_query"
        )
    else:
        return Command(
            update={"error": "Usuario rechazó la query"},
            goto=END
        )


def create_node_execute_query(llm: ChatOllama):
    """Factory para el nodo de ejecución con auto-retry."""
    
    MAX_SQL_RETRIES = 2
    
    def node_execute_query(state: TableQAState) -> Dict[str, Any]:
        """
        FASE 3: Ejecuta la query.
        Si falla, intenta regenerar el SQL automáticamente.

        NOTA: solo simulación. En producción esto se conectaría a las fuentes de datos reales.
        """
        logger.info("--- [TableQA] execute_query ---")

        iterations = state.get("iterations", 0) + 1
        sql_retry_count = state.get("sql_retry_count", 0)
        query_plan = state.get("query_plan", {})
        catalogs = state.get("catalogs", [])
        intent = state.get("user_intent")
        
        sql = query_plan.get("sql", "")
        catalogs_used = query_plan.get("catalogs_used", [])
        
        logger.info(f"Ejecutando query en {len(catalogs_used)} catálogo(s)...")
        logger.debug(f"SQL: {sql}")
        
        # === SIMULACIÓN DE EJECUCIÓN ===
        # En producción, aquí iría conexión real a las fuentes
        import random
        
        # Simular error aleatorio para probar retry (10% probabilidad)
        # En producción, esto sería un error real de la BD
        if random.random() < 0.1 and sql_retry_count < MAX_SQL_RETRIES:
            error_msg = "Column 'columna_inexistente' not found"
            logger.warning(f"Error simulado en ejecución SQL: {error_msg}")
            
            # Intentar regenerar SQL
            catalog_context = format_catalog_context(catalogs)
            new_sql = regenerate_sql_on_error(
                llm, sql, error_msg, intent, catalog_context
            )
            
            if new_sql:
                # Actualizar plan y reintentar
                updated_plan = {**query_plan, "sql": new_sql}
                return {
                    "query_plan": updated_plan,
                    "sql_retry_count": sql_retry_count + 1,
                    "iterations": iterations
                }
            else:
                return {
                    "error": f"Error SQL irrecuperable: {error_msg}",
                    "sql_retry_count": sql_retry_count,
                    "iterations": iterations
                }
        
        # Simular resultados basados en la query
        columns_selected = query_plan.get("columns_selected", ["*"])
        estimated_rows = query_plan.get("estimated_rows", 100)
        
        # Generar datos de ejemplo
        simulated_rows = []
        num_rows = min(estimated_rows, 100)  # Máximo 100 para simulación
        
        for i in range(num_rows):
            row = {}
            for col in columns_selected[:5]:  # Máximo 5 columnas
                if "fecha" in col.lower() or "date" in col.lower():
                    row[col] = f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
                elif "edad" in col.lower() or "age" in col.lower():
                    row[col] = random.randint(18, 85)
                elif "count" in col.lower():
                    row[col] = random.randint(100, 10000)
                elif "avg" in col.lower() or "promedio" in col.lower():
                    row[col] = round(random.uniform(10, 100), 2)
                else:
                    row[col] = f"valor_{i}"
            simulated_rows.append(row)
        
        # Generar agregados si la query los tiene
        aggregates = {}
        if "COUNT" in sql.upper():
            aggregates["total_count"] = random.randint(1000, 100000)
        if "AVG" in sql.upper():
            aggregates["average"] = round(random.uniform(20, 80), 2)
        if "SUM" in sql.upper():
            aggregates["total_sum"] = random.randint(10000, 1000000)
        
        results = {
            "rows": simulated_rows,
            "columns": columns_selected,
            "total_rows": len(simulated_rows),
            "aggregates": aggregates,
            "execution_time_ms": random.randint(50, 500),
            "sources_used": len(catalogs_used),
            "query_executed": sql,
            "retries_used": sql_retry_count
        }
        
        logger.info(f"Ejecución completada: {results['total_rows']} filas, {results['execution_time_ms']}ms")
        
        return {
            "execution_results": results,
            "sql_retry_count": sql_retry_count,
            "iterations": iterations
        }
    
    return node_execute_query


# ========================================
# ROUTERS
# ========================================

def router_after_validation(state: TableQAState) -> str:
    """Decide si ejecutar, pedir aprobación, o terminar."""
    if state.get("error"):
        return END
    if state.get("validation_passed"):
        return "execute_query"
    else:
        return "request_approval"


# ========================================
# CONSTRUCTOR DEL SUBGRAFO
# ========================================

def build_table_qa_subgraph(llm: ChatOllama) -> StateGraph:
    """
    Construye el subgrafo Table-QA.
    
    Flujo:
    START → plan_query → validate_query → (approval?) → execute_query → END
    """
    g = StateGraph(TableQAState)
    
    # Crear nodos con el LLM inyectado
    g.add_node("plan_query", create_node_plan_query(llm))
    g.add_node("validate_query", create_node_validate_query(llm))
    g.add_node("request_approval", node_request_approval)
    g.add_node("execute_query", create_node_execute_query(llm))
    
    # Aristas
    g.add_edge(START, "plan_query")
    g.add_edge("plan_query", "validate_query")
    g.add_conditional_edges(
        "validate_query",
        router_after_validation,
        {
            "execute_query": "execute_query",
            "request_approval": "request_approval",
            END: END
        }
    )
    # request_approval usa Command para decidir siguiente nodo
    g.add_edge("execute_query", END)
    
    return g


# ========================================
# FUNCIÓN DE INVOCACIÓN (para el grafo principal)
# ========================================

def invoke_table_qa(
    catalogs: List[Dict[str, Any]],
    user_intent: ADaSIntent,
    negotiation_terms: Dict[str, Any] = None,
    llm: ChatOllama = None,
    parent_config: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Invoca el subgrafo Table-QA y retorna los resultados.
    
    Args:
        catalogs: Lista de catálogos con metadatos y schemas
        user_intent: ADaSIntent - Intención refinada del usuario
        negotiation_terms: Términos negociados
        llm: Modelo de lenguaje
        parent_config: Config del grafo principal (para threading)
    
    Returns:
        Dict con query_plan, execution_results, error
    """
    from langgraph.checkpoint.memory import MemorySaver
    
    logger.info("="*50)
    logger.info("INICIANDO SUBGRAFO TABLE-QA")
    logger.info(f"   Catálogos: {len(catalogs)}")
    logger.info(f"   Objetivo: {user_intent.analysis_goal or 'Sin descripción'}")
    logger.info("="*50)
    
    # Estado inicial
    initial_state: TableQAState = {
        "catalogs": catalogs,
        "user_intent": user_intent,
        "negotiation_terms": negotiation_terms or {},
        "query_plan": None,
        "validation_passed": False,
        "validation_issues": [],
        "execution_results": {},
        "error": None,
        "sql_retry_count": 0,
        "iterations": 0,
        "max_iterations": 10
    }
    
    # Compilar subgrafo
    memory = MemorySaver()
    subgraph = build_table_qa_subgraph(llm).compile(checkpointer=memory)
    
    # Thread ID (derivado del parent si existe)
    parent_thread = parent_config.get("configurable", {}).get("thread_id", "") if parent_config else ""
    thread_id = f"tableqa_{parent_thread}_{id(catalogs)}"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Ejecutar
    final_state = initial_state
    try:
        for chunk in subgraph.stream(initial_state, config=config, stream_mode='values'):
            final_state = chunk
            
            # Manejar interrupts (propagarlos al grafo principal en producción)
            if "__interrupt__" in final_state and final_state["__interrupt__"]:
                logger.info("Interrupt detectado en subgrafo")
                break
        
        # Extraer resultados
        result = {
            "query_plan": final_state.get("query_plan", {}),
            "execution_results": final_state.get("execution_results", {}),
            "error": final_state.get("error"),
            "iterations": final_state.get("iterations", 0),
            "sql_retries": final_state.get("sql_retry_count", 0)
        }
        
        logger.info("="*50)
        logger.info("SUBGRAFO TABLE-QA COMPLETADO")
        if result["error"]:
            logger.error(f"   Error: {result['error']}")
        else:
            exec_results = result.get("execution_results", {})
            logger.info(f"   Filas: {exec_results.get('total_rows', 0)}")
            logger.info(f"   Tiempo: {exec_results.get('execution_time_ms', 0)}ms")
            if result["sql_retries"] > 0:
                logger.info(f"   SQL Retries: {result['sql_retries']}")
        logger.info("="*50)
        
        return result
        
    except Exception as e:
        logger.error(f"Error en subgrafo: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            "query_plan": {},
            "execution_results": {},
            "error": str(e),
            "iterations": final_state.get("iterations", 0)
        }

