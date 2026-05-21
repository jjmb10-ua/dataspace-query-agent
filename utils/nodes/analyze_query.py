# utils/nodes/analyze_query.py
from typing import Dict
from langgraph.types import Command
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime
from utils.logging_config import get_logger

logger = get_logger(__name__)

from .helpers import ensure_catalog_list, build_query_confirmation, build_restriction_message
from .validators import extract_query_intent, validate_intent_metadata, build_metadata_suggestion, validate_access_policies, detect_query_gaps

def node_analyze_query(state: Dict, runtime: Runtime) -> Command:
    """
    Analiza la consulta del usuario sobre los catálogos disponibles.
    Decide si necesita clarificación o puede proceder a confirmar.
    """
    logger.info("--- node_analyze_query ---")

    iterations = state.get("iterations", 0) + 1
    max_iterations = state.get("max_iterations", 10)

    if iterations >= max_iterations:
        return Command(
            update={
                "messages": [AIMessage(content="Se alcanzó el límite de pasos.")],
                "iterations": iterations},
            goto="dashboard" if "dashboard" in state else "END"
        )
    
    catalogs = ensure_catalog_list(state.get("catalogs", []))
    messages = state.get("messages", [])
    attempts = state.get("clarification_attempts", 0)
    
    if not catalogs:
        return Command(
            update={
                "messages": [AIMessage(content="Error: No hay catálogos disponibles.")],
                "iterations": iterations},
            goto="dashboard" if "dashboard" in state else "END"
        )
    
    logger.info(f"Catálogos disponibles: {len(catalogs)}")
    for cat in catalogs:
        logger.debug(f"   - {cat.get('name', cat.get('catalog_id', 'N/A'))}")
    
    # 1. Extraer intent de la consulta
    logger.info("Analizando consulta...")
    intent = extract_query_intent(messages, catalogs, runtime.context.llm)
    if not intent:
        return Command(
            update={
                "messages": [AIMessage(content="No entendí tu consulta. ¿Qué datos necesitas de estos catálogos?")],
                "iterations": iterations},
            goto="ask_clarification"
        )
    logger.debug(f"Intent extraído:\n{intent.to_log_string()}")
    
    # 2. VALIDACIÓN DE METADATOS: ¿Existen los datos solicitados?
    metadata_validation = validate_intent_metadata(intent, catalogs, runtime.context.llm)
    if not metadata_validation["valid"]:
        # Hay atributos que no existen - sugerir alternativas
        suggestion = build_metadata_suggestion(metadata_validation)
        if suggestion:
            return Command(
                update={
                    "messages": [AIMessage(content=suggestion)], 
                    "user_query_intent": intent, 
                    "iterations": iterations}, 
                goto="ask_clarification"
            )
    
    # 3. VALIDACIÓN DE POLÍTICAS DE ACCESO
    access_validation = validate_access_policies(intent, catalogs)
    if not access_validation["access_granted"]:
        return Command(
            update={
                "messages": [AIMessage(content=access_validation["message"])], 
                "user_query_intent": intent, 
                "access_validation": access_validation, 
                "iterations": iterations}, 
            goto="ask_clarification"
        )
    
    # Si hay catálogos denegados PERO también hay permitidos, actualizar el intent
    permitted = access_validation.get("permitted_catalogs", [])
    denied = access_validation.get("denied_catalogs", [])

    if denied:
        logger.info(f"Acceso parcial: {len(permitted)} permitidos, {len(denied)} denegados")
        # Actualizar catalogs_involved en el intent para usar solo los permitidos
        intent.catalogs_involved = permitted
        # Filtrar los catálogos disponibles para las siguientes fases
        catalogs = [c for c in catalogs if c.get("catalog_id", c.get("id")) in permitted]

        # Informar al usuario que algunos catálogos fueron excluidos
        denied_names = [c.get("name", c.get("catalog_id")) for c in state.get("catalogs", []) 
                        if c.get("catalog_id", c.get("id")) in denied]
        if denied_names:
            logger.info(f"Catálogos excluidos por políticas: {denied_names}")
    
    # 4. DETECTAR GAPS EN LA CONSULTA (clarificación semántica)
    clarification = detect_query_gaps(intent, catalogs, runtime.context.llm, attempts)
    if clarification:
        return Command(
            update={
                "messages": [AIMessage(content=clarification)], 
                "user_query_intent": intent, 
                "access_validation": access_validation, 
                "iterations": iterations}, 
            goto="ask_clarification"
        )
    
    # 5. Todo claro → ¿Hay restricciones que negociar?
    has_restrictions = bool(
        access_validation.get("required_transformations") or 
        access_validation.get("denied_columns") or 
        access_validation.get("anonymized_columns") or 
        (intent and intent.validation_warnings)
    )
    if has_restrictions:
        logger.info("Restricciones detectadas. Enviando a negociación.")
        restriction_msg = build_restriction_message(access_validation, catalogs, intent)
        return Command(
            update={
                "messages": [AIMessage(content=restriction_msg)], 
                "user_query_intent": intent, 
                "access_validation": access_validation, 
                "iterations": iterations}, 
            goto="negotiate"
        )

    # Sin restricciones → confirmar directamente
    logger.debug("Sin restricciones. Preparando confirmación.")
    confirmation_msg = build_query_confirmation(intent, catalogs)
    return Command(
        update={
            "messages": [AIMessage(content=confirmation_msg)], 
            "user_query_intent": intent, 
            "access_validation": access_validation, 
            "iterations": iterations}, 
        goto="ask_confirmation"
    )
