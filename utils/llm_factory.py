"""LLM Factory: construcción centralizada de instancias de modelo de lenguaje.

Todos los agentes reciben su LLM mediante inyección de dependencias
(``config["configurable"]["llm"]`` en LangGraph). Esta factory resuelve un
identificador de modelo contra el registro de ``eval/models.yaml`` y
devuelve un ``BaseChatModel`` listo para usar.

Orden de resolución:
    1. Argumento explícito ``model_id``.
    2. Variable de entorno ``AGENT_MODEL``.
    3. Fallback por defecto ``llama3.2`` (mejor macro/latencia en el
       benchmark 8.3, por encima de los baselines de 8B).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from utils.logging_config import get_logger

# Carga variables de entorno desde .env si existe. El fichero vive en la
# raíz del proyecto y está en gitignore; .env.example documenta las claves
# esperadas (override de URL base de Ollama, API key de LangSmith para
# auto-tracing, etc.). python-dotenv es una dependencia opcional: si falta
# el fichero o el paquete, la llamada no hace nada y el sistema usa lo que
# ya provea el entorno de la shell.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_REGISTRY_PATH = _PROJECT_ROOT / "eval" / "models.yaml"

DEFAULT_MODEL_ID: str = "llama3.2"
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_TEMPERATURE: float = 0.2

_registry_cache: Optional[Dict[str, Dict[str, Any]]] = None


def _load_registry() -> Dict[str, Dict[str, Any]]:
    """Carga y cachea el registro de modelos desde ``eval/models.yaml``."""
    global _registry_cache
    if _registry_cache is not None:
        return _registry_cache

    if not _REGISTRY_PATH.exists():
        logger.warning(
            f"Model registry not found at {_REGISTRY_PATH}; "
            "any unknown model_id will be passed verbatim to Ollama."
        )
        _registry_cache = {}
        return _registry_cache

    with open(_REGISTRY_PATH, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    entries = raw.get("models", [])
    _registry_cache = {entry["id"]: entry for entry in entries if "id" in entry}
    return _registry_cache


def list_models() -> List[str]:
    """Devuelve los IDs de todos los modelos declarados en el registro."""
    return list(_load_registry().keys())


def resolve_model_id(model_id: Optional[str] = None) -> str:
    """Resuelve el identificador de modelo efectivo siguiendo la cadena de precedencia."""
    if model_id:
        return model_id
    env_value = os.getenv("AGENT_MODEL")
    if env_value:
        return env_value
    return DEFAULT_MODEL_ID


def get_model_metadata(model_id: Optional[str] = None) -> Dict[str, Any]:
    """Devuelve la entrada del registro para ``model_id``.

    Si el identificador no está en el registro se trata como un tag Ollama
    directo y se devuelve una entrada sintética mínima.
    """
    effective_id = resolve_model_id(model_id)
    registry = _load_registry()
    entry = registry.get(effective_id)
    if entry is None:
        return {
            "id": effective_id,
            "backend": "ollama",
            "model": effective_id,
            "temperature": DEFAULT_TEMPERATURE,
            "structured_output": "unknown",
            "registered": False,
        }
    return {**entry, "registered": True}


def build_llm(model_id: Optional[str] = None) -> BaseChatModel:
    """Construye una instancia de modelo de lenguaje a partir de una entrada del registro.

    Args:
        model_id: identificador presente en ``eval/models.yaml``. Si es
            ``None``, se usa la variable de entorno ``AGENT_MODEL`` y
            después el baseline Llama 3.1. Si el identificador no está
            registrado, se pasa verbatim como tag de Ollama para que los
            experimentos ad-hoc sigan funcionando.

    Returns:
        Un ``BaseChatModel`` configurado, listo para inyectarse en nodos
        LangGraph vía ``config["configurable"]["llm"]``.
    """
    entry = get_model_metadata(model_id)
    backend = entry.get("backend", "ollama").lower()

    if backend != "ollama":
        raise ValueError(
            f"Unsupported backend '{backend}' for model '{entry['id']}'. "
            "Only 'ollama' is currently implemented."
        )

    model_name = entry.get("model", entry["id"])
    base_url = entry.get("base_url", DEFAULT_OLLAMA_URL)
    temperature = entry.get("temperature", DEFAULT_TEMPERATURE)

    # Deliberadamente NO se inyecta ningún argumento ``format`` en el
    # constructor de ChatOllama aquí — ni siquiera para entradas marcadas
    # como ``structured_output: json_mode`` en el registro. Motivo:
    #
    # Cuando un punto de llamada necesita structured output pasa por
    # ``utils.llm_structured.invoke_structured``, que enlaza un
    # ``format=<json_schema>`` concreto por cada llamada. Si TAMBIÉN se
    # inyectara ``format="json"`` en el constructor, ambos argumentos
    # ``format`` competirían en la petición a Ollama y la resolución es
    # dependiente de la implementación — empíricamente, el valor del
    # constructor gana para gemma4:e2b, degradando la llamada de gramática
    # con schema completo a gramática JSON plana. El modo JSON plano deja
    # que el modelo emita valores de enum inválidos (``"type": "explicit"``)
    # y formas string-donde-se-espera-dict que fallan la validación
    # Pydantic. El probe diagnóstico en eval/tools/probe_gemma4_schema.py
    # confirmó: schema completo funciona, ``format="json"`` plano no.
    #
    # Además, ``format="json"`` a nivel de constructor es dañino para los
    # puntos de llamada que esperan *texto plano* (preguntas de
    # clarificación, respuestas de matching semántico como ``"NINGUNA"``):
    # con la gramática JSON forzada, gemma4 envolvería el texto libre en
    # un objeto JSON y las comprobaciones centinela aguas abajo fallarían
    # silenciosamente.
    #
    # El campo ``structured_output`` en models.yaml es por tanto
    # informativo (documenta la capacidad de structured output prevista
    # por modelo, se usa en reports). Ya no configura el LLM. El modo
    # grammar es opt-in por punto de llamada vía ``invoke_structured``.
    extra_kwargs: Dict[str, Any] = {}

    # Muestreo y topes de recursos. Cinco capas que atacan modos de fallo distintos:
    #
    # - repeat_penalty=1.3 + repeat_last_n=256: capa anti-loop. Los modelos
    #   pequeños (gemma4:e2b es el caso canónico) caen en trampas de
    #   repetición autorreforzada dentro de strings JSON ("SUM(SUM(SUM(..."):
    #   cada "SUM(" recién generado eleva la probabilidad del siguiente
    #   "SUM(" bajo temperature=0.2 sin penalty. repeat_penalty divide los
    #   logits de los tokens vistos recientemente y rompe la trampa;
    #   repeat_last_n amplía la ventana de retrospectiva de 64 (por defecto)
    #   a 256 tokens para penalizar bucles profundos. El valor 1.3 es el
    #   punto óptimo: lo bastante alto para romper el bucle y lo bastante
    #   bajo para no perjudicar repeticiones legítimas (p.ej. nombres de
    #   columna como "Distrito" que aparecen en varios catálogos).
    # - num_predict=2048: cota superior dura de tokens generados por llamada.
    #   Si el anti-loop falla, esto limita el cómputo desperdiciado a unos
    #   2 min en el peor caso en lugar de generación sin límite (el valor
    #   por defecto de Ollama es num_predict=-1).
    # - disable_streaming=True: fuerza a langchain-ollama a emitir una sola
    #   petición HTTP no-streaming. Con streaming, httpx reinicia su read
    #   timeout en cada chunk, así que un modelo que emite basura token a
    #   token NUNCA dispara timeout. Sin streaming, el timeout de abajo se
    #   aplica al tiempo total.
    # - client_kwargs={"timeout": 180}: timeout HTTP de 3 minutos por
    #   llamada. Red de último recurso: si Ollama se cuelga completamente,
    #   la petición lanza Timeout, el bench lo captura y continúa con el
    #   siguiente registro.
    extra_kwargs.setdefault("repeat_penalty", 1.3)
    extra_kwargs.setdefault("repeat_last_n", 256)
    extra_kwargs.setdefault("num_predict", 2048)
    extra_kwargs.setdefault("disable_streaming", True)
    extra_kwargs.setdefault("client_kwargs", {"timeout": 180})
    # num_ctx=8192: el valor por defecto de Ollama es 2048 tokens, que trunca
    # silenciosamente el prompt desde el INICIO. El prompt del bench
    # (contexto de catálogo ~4,3K tokens + reglas + query + JSON schema)
    # llega a unos 5-6K tokens, por lo que el valor por defecto corta el
    # bloque de catálogo por completo — los modelos generaban SQL sin
    # visibilidad de las tablas/columnas disponibles y caían en nombres
    # alucinados. 8192 cabe el prompt completo más un margen de 2K para
    # la respuesta en todos los modelos del registro.
    extra_kwargs.setdefault("num_ctx", 8192)

    logger.info(
        f"Building LLM | id={entry['id']} model={model_name} "
        f"base_url={base_url} temperature={temperature} "
        f"structured={entry.get('structured_output', 'unknown')} "
        f"registered={entry.get('registered', False)}"
    )

    return ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=temperature,
        **extra_kwargs,
    )
