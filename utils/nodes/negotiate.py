# utils/nodes/negotiate.py
import copy
from typing import Dict, List, Any
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.runtime import Runtime

from utils.logging_config import get_logger
logger = get_logger(__name__)

from utils.adas_model import ADaSIntent, AggregationFunction, SummaryAttribute, MeasureType
from .helpers import build_query_confirmation

def _apply_transformations_to_intent(intent: ADaSIntent, transformations: List[Dict[str, Any]], catalogs: List[Dict[str, Any]]) -> ADaSIntent:
    """
    Modifica el intent para cumplir con las transformaciones requeridas por las políticas.
    
    Por ejemplo, si la política requiere aggregation con method=mean,
    se fuerzan las funciones de agregación a AVG y el tipo a "aggregated".
    """
    modified = copy.deepcopy(intent)
    METHOD_TO_FUNCTION = {
        "mean": AggregationFunction.AVG, 
        "avg": AggregationFunction.AVG, 
        "sum": AggregationFunction.SUM, 
        "count": AggregationFunction.COUNT, 
        "min": AggregationFunction.MIN, 
        "max": AggregationFunction.MAX
    }
    
    for t in transformations:
        action = t.get("action", "")
        target = t.get("target", "*")
        method = t.get("method", "mean")
        cat_id = t.get("catalog_id")
        
        if action == "aggregate":
            agg_func = METHOD_TO_FUNCTION.get(method, AggregationFunction.AVG)
            modified.aggregation_type = "aggregated"
            
            if target == "*":
                # Aplicar a TODOS los summary attributes
                for attr in modified.summary_attributes: 
                    attr.aggregation_function = agg_func

                # Si no hay summary attributes, crearlos desde columnas numéricas
                if not modified.summary_attributes:
                    for cat in catalogs:
                        cid = cat.get("catalog_id", cat.get("id"))
                        if cid not in modified.catalogs_involved: 
                            continue
                        for col in cat.get("columns", []):
                            if col.get("type") in ("int", "float", "numeric", "decimal", "number"):
                                modified.summary_attributes.append(
                                    SummaryAttribute(
                                        attribute_name=col["name"], 
                                        source_catalog=cid, 
                                        aggregation_function=agg_func, 
                                        measure_type=MeasureType(col.get("measure_type", "reckoning")), 
                                        alias=f"{method}_{col['name']}"
                                    )
                                )
            else:
                # Aplicar a un atributo específico
                found = False
                for attr in modified.summary_attributes:
                    if attr.attribute_name == target:
                        attr.aggregation_function = agg_func
                        found = True
                
                if not found:
                    default_catalog = cat_id or (modified.catalogs_involved[0] if modified.catalogs_involved else "unknown")
                    modified.summary_attributes.append(
                        SummaryAttribute(
                            attribute_name=target, 
                            source_catalog=default_catalog, 
                            aggregation_function=agg_func, 
                            alias=f"{method}_{target}"
                        )
                    )
    return modified

def node_negotiate(state: Dict, runtime: Runtime) -> Command:
    """
    Nodo de negociación interactiva de restricciones de acceso.
    
    Cuando se detectan transformaciones o restricciones en las políticas ODRL,
    este nodo informa al usuario y le permite:
    1. Aceptar las restricciones (se reformula el intent automáticamente)
    2. Reformular su consulta teniendo en cuenta las restricciones
    """
    logger.info("--- node_negotiate ---")

    iterations = state.get("iterations", 0) + 1
    access_validation = state.get("access_validation", {})
    intent: ADaSIntent = state.get("user_query_intent")
    catalogs = state.get("catalogs", [])

    # El mensaje de restricciones ya está en state.messages (añadido por analyze_query)
    last_msg = state["messages"][-1]
    
    # PAUSA: esperar respuesta del usuario
    user_response = interrupt(last_msg)
    logger.debug(f"Respuesta negociación: {user_response}")
    
    # -----------------------------------------------------------------------
    # Detección de intención: 3 casos posibles
    # ACCEPT       → acepta restricciones, aplicar transforms y confirmar
    # REJECT_BARE  → rechaza con "2"/"no" solos, pedir nueva consulta
    # REJECT_QUERY → rechaza Y ya da una nueva consulta, pasar directo a analyze
    # -----------------------------------------------------------------------
    response_lower = user_response.lower().strip()
    # Señales de aceptación clara (tokens solos, sin modificadores)
    BARE_ACCEPT = {'1', 'acepto', 'aceptar', 'sí', 'si', 'yes', 'ok', 'vale', 'adelante', 'procede', 'conforme', 'de acuerdo'}
    # Señales de rechazo bare (solo ese token, sin contenido adicional)
    BARE_REJECT = {'2', 'no', 'nope', 'cancelar', 'reformular', 'negativo'}
    # Modificadores que anulan un sí ("sí, pero solo X" → nueva consulta)
    MODIFIERS = {'pero', 'excepto', 'solo', 'únicamente', 'menos', 'salvo'}
    
    is_bare_accept = response_lower in BARE_ACCEPT or any(response_lower.startswith(w + ' ') or response_lower.startswith(w + ',') for w in BARE_ACCEPT)
    has_modifier = any(mod in response_lower.split() for mod in MODIFIERS)
    is_exactly_reject = response_lower in BARE_REJECT
    
    if is_bare_accept and not has_modifier: negotiate_decision = "ACCEPT"
    elif is_exactly_reject: negotiate_decision = "REJECT_BARE"
    else:
        # El usuario no usó un token simple → puede ser rechazo con nueva consulta
        # o aceptación con matiz. El LLM decide.
        check_prompt = (
            f'Un usuario recibió un mensaje sobre restricciones de acceso a datos '
            f'y respondió: "{user_response}"\n'
            'Clasifica la respuesta:\n'
            '- ACEPTA: quiere aceptar las restricciones y continuar\n'
            '- REFORMULA: quiere cambiar o matizar su consulta\n'
            'Responde SOLO con una palabra: ACEPTA o REFORMULA'
        )
        llm_decision = runtime.context.llm.invoke(check_prompt).content.strip().upper()
        negotiate_decision = "ACCEPT" if "ACEPTA" in llm_decision else "REJECT_QUERY"
    
    logger.debug(f"Decisión negociación: {negotiate_decision}")
    
    if negotiate_decision == "ACCEPT":
        logger.info("Usuario acepta restricciones. Reformulando intent.")
        
        transformations = access_validation.get("required_transformations", [])
        duties = access_validation.get("duties", [])
        anonymized_columns = access_validation.get("anonymized_columns", [])
        permitted_catalogs = access_validation.get("permitted_catalogs", [])
        denied_catalogs = access_validation.get("denied_catalogs", [])
        
        # Aplicar transformaciones al intent
        modified_intent = _apply_transformations_to_intent(intent, transformations, catalogs)
        
        # Construir negotiation_terms para table-qa
        negotiation_terms = {
            "permitted_catalogs": permitted_catalogs,
            "denied_catalogs": denied_catalogs,
            "requires_anonymization": len(anonymized_columns) > 0,
            "anonymized_columns": anonymized_columns,
            "aggregation_only": any(t.get("action") == "aggregate" for t in transformations),
            "cross_catalog_allowed": not any(t.get("action") == "isolate" for t in transformations),
            "required_transformations": transformations,
            "duties": duties,
            "all_access_granted": len(denied_catalogs) == 0
        }
        
        # Construir mensaje de confirmación con el intent ya modificado
        confirmation_msg = build_query_confirmation(modified_intent, catalogs)
        
        return Command(
            update={
                "messages": [
                    HumanMessage(content=user_response), 
                    AIMessage(content=confirmation_msg)
                ], 
                "user_query_intent": modified_intent, 
                "negotiation_terms": negotiation_terms, 
                "iterations": iterations}, 
            goto="ask_confirmation"
        )
    elif negotiate_decision == "REJECT_BARE":
        # Usuario dijo "2" o "no" sin proporcionar nueva consulta
        logger.info("Usuario rechaza restricciones. Pidiendo nueva consulta.")
        return Command(
            update={
                "messages": [
                    HumanMessage(content=user_response), 
                    AIMessage(content="Entendido. ¿Cómo te gustaría reformular tu consulta teniendo en cuenta las restricciones mencionadas?")
                ], 
                "user_query_intent": None, 
                "clarification_attempts": 0, 
                "iterations": iterations}, 
            goto="ask_clarification"
        )
    else:
        # REJECT_QUERY: el usuario ya proporcionó una nueva consulta directamente
        logger.info("Usuario reformuló directamente. Procesando nueva consulta.")
        return Command(
            update={
                "messages": [HumanMessage(content=user_response)],
                "user_query_intent": None, 
                "clarification_attempts": 0, 
                "iterations": iterations}, 
            goto="analyze_query"
        )