# utils/nodes/ask_confirmation.py
from typing import Dict
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.runtime import Runtime
from utils.logging_config import get_logger

logger = get_logger(__name__)

def node_ask_confirmation(state: Dict, runtime: Runtime) -> Command:
    """
    Espera confirmación del usuario para proceder con la extracción.
    """
    logger.info("--- node_ask_confirmation ---")
    last_msg = state["messages"][-1]

    # PAUSA: esperar confirmación
    user_response = interrupt(last_msg)
    logger.debug(f"Respuesta: {user_response}")
    
    # Analizar respuesta - Detección directa primero, LLM como fallback
    response_lower = user_response.lower().strip()
    positive_words = ['sí', 'si', 'yes', 'ok', 'vale', 'adelante', 'procede', 'hazlo', 'correcto', 'confirmo', 'afirmativo']
    negative_words = ['no', 'nope', 'cancel', 'cancela', 'para', 'espera', 'detente', 'stop', 'cambiar', 'modificar', 'negativo']
    
    # Verificar primero las palabras negativas (más prioritarias)
    is_negative = any(word == response_lower or response_lower.startswith(word + ' ') or response_lower.startswith(word + ',') for word in negative_words)
    is_positive = any(word == response_lower or response_lower.startswith(word + ' ') or response_lower.startswith(word + ',') for word in positive_words)
    
    # Decisión directa si hay match claro
    if is_negative and not is_positive: 
        decision = "NEGATIVA"
        logger.debug("Detección directa: NEGATIVA")
    elif is_positive and not is_negative:
        decision = "AFIRMATIVA"
        logger.debug("Detección directa: AFIRMATIVA")
    else:
        # Fallback: usar LLM si hay ambigüedad
        logger.debug("Respuesta ambigua. Usando LLM para interpretar confirmación.")
        check_prompt = f"""El usuario respondió a la pregunta "¿Procedo con la extracción?": "{user_response}"
            ¿Acepta o rechaza?
            - AFIRMATIVA = si acepta (sí, ok, vale, adelante)
            - NEGATIVA = si rechaza o añade información para matizar la búsqueda (no, cancela, para, quiero cambiar, pero, excepto)
            Responde SOLO: AFIRMATIVA o NEGATIVA"""
        decision = runtime.context.llm.invoke(check_prompt).content.strip().upper()
        
        # Normalizar respuesta del LLM
        logger.debug(f"Fallback: Decisión LLM: {decision}")
        if "NEGATIVA" in decision: decision = "NEGATIVA"
        elif "AFIRMATIVA" in decision: decision = "AFIRMATIVA"
        else: decision = "NEGATIVA" # Por defecto, si no está claro, no proceder
        
    if decision == "AFIRMATIVA":
        logger.info("Confirmado. Procediendo a extracción.")
        
        updates = {"messages": [HumanMessage(content=user_response)]}
        
        # Si no se pasó por negociación (sin restricciones), construir terms por defecto
        if not state.get("negotiation_terms"):
            access = state.get("access_validation", {})
            updates["negotiation_terms"] = {
                "permitted_catalogs": access.get("permitted_catalogs", []),
                "denied_catalogs": [],
                "requires_anonymization": False,
                "anonymized_columns": [],
                "aggregation_only": False,
                "cross_catalog_allowed": True,
                "required_transformations": [],
                "duties": access.get("duties", []),
                "all_access_granted": True
            }
        return Command(update=updates, goto="compute")
    else:
        logger.info("Rechazado. El usuario no confirmó.")
        # Preguntar qué quiere cambiar
        return Command(
            update={
                "messages": [
                    HumanMessage(content=user_response), 
                    AIMessage(content="Entendido, no procederé. ¿Qué te gustaría cambiar o qué otra consulta puedo ayudarte a realizar?")], 
                "clarification_attempts": 0, 
                "user_query_intent": None # Reset intent para empezar de nuevo
            }, 
            goto="ask_clarification"
        )
