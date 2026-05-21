# utils/nodes/ask_clarification.py
from typing import Dict
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage
from utils.logging_config import get_logger

logger = get_logger(__name__)

def node_ask_clarification(state: Dict) -> Command:
    """
    Espera respuesta del usuario para clarificar la consulta.
    """
    logger.info("--- node_ask_clarification ---")

    last_msg = state["messages"][-1]
    attempts = state.get("clarification_attempts", 0) + 1
    
    # PAUSA: esperar respuesta del usuario
    user_response = interrupt(last_msg)
    logger.debug(f"Respuesta: {user_response}")

    return Command(
        update={
            "messages": [HumanMessage(content=user_response)], 
            "clarification_attempts": attempts}, 
        goto="analyze_query"
    )
