"""Punto de entrada unificado para structured output del LLM, con fallback.

Este módulo se sitúa entre los puntos de llamada del proyecto
(``refine_intent``, los benches, ``table_qa_agent``) y el LLM. Cada lugar
que antes hacía

    response = llm.invoke(prompt).content.strip()
    cleaned = clean_llm_json_response(response)
    parsed = json.loads(cleaned)

ahora hace

    parsed = invoke_structured(llm, MySchema, prompt)

La implementación enlaza el schema directamente a ChatOllama mediante el
campo ``format`` (JSON grammar-constrained de Ollama, soportado por todos
los modelos del registro — incluido gemma4:e2b, donde el wrapper
``with_structured_output`` de LangChain falla). Si la llamada primaria
lanza excepción, se recurre al pipeline ``invoke + clean + json.loads``
como red de seguridad.

El tipo de retorno es la instancia Pydantic o ``None`` si ambas rutas
fallan. El llamador debe gestionar ``None`` (p.ej. devolviendo un
``ADaSIntent.default`` o marcando el registro del bench como
``parse_ok=False``).
"""
from __future__ import annotations

import json
from typing import Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from utils.logging_config import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


def invoke_structured(
    llm,
    schema_cls: Type[T],
    prompt: str,
    *,
    use_fallback: bool = True,
) -> Optional[T]:
    """Llama a ``llm`` y devuelve una instancia ``schema_cls`` validada.

    Nota de implementación — por qué se evita ``with_structured_output``
    ------------------------------------------------------------------
    ``llm.with_structured_output(schema, method="json_schema")`` de
    LangChain envuelve la llamada en una capa de parseo que, en este
    entorno, falla de forma intermitente al propagar el schema a Ollama
    para algunos modelos (gemma4:e2b en particular emite un JSON ad-hoc
    estilo SQL en lugar del schema ADaSIntent solicitado). El probing
    directo con ``ChatOllama(format=<schema>)`` mostró que Ollama sí
    respeta la gramática del schema para todos los modelos — el problema
    está en el wrapper de LangChain, no en el backend.

    Por tanto esta función construye una copia del ``llm`` de entrada con
    el atributo ``format`` ajustado al JSON Schema de ``schema_cls`` y
    parsea la respuesta cruda por su cuenta. La forma de la salida queda
    entonces garantizada por la gramática de Ollama (sin markdown fences,
    sin claves faltantes, los valores de enum se respetan).

    Args:
        llm: un ``BaseChatModel`` de LangChain (normalmente ``ChatOllama``).
        schema_cls: el schema Pydantic que el LLM debe producir.
        prompt: el prompt de usuario/sistema como cadena plana.
        use_fallback: si es True (por defecto), reintenta con el pipeline
            ``invoke + clean_llm_json_response + json.loads`` cuando la
            llamada estructurada falla. Conviene ponerlo a False en benches
            donde se quiera atribuir los fallos de parseo limpiamente al
            método estructurado.

    Returns:
        Una instancia ``schema_cls`` validada, o ``None`` si tanto la ruta
        primaria (grammar directo) como el fallback fallan.
    """
    # ── Ruta primaria: ChatOllama con format=<schema> directo ─────────────
    # Se usa ``llm.bind(format=schema_dict)`` en lugar de ``model_copy``
    # porque ``model_copy`` de Pydantic actualiza el campo en la instancia
    # del modelo pero salta ``__init__`` — ChatOllama preprocesa
    # ``format`` en construcción, por lo que una mutación post-init nunca
    # llega al backend de Ollama. Confirmado empíricamente: con model_copy
    # gemma4 emitía YAML / markdown / esqueletos ReAct (no se aplicaba la
    # gramática); con bind el modo grammar se activa igual que en la
    # construcción directa ``ChatOllama(format=<schema>)`` usada en el
    # probe diagnóstico. ``bind`` devuelve un ``RunnableBinding`` que
    # inyecta el kwarg en cada llamada ``invoke``, por lo que se propaga
    # al backend en cada llamada.
    try:
        schema_dict = schema_cls.model_json_schema()
        configured_llm = llm.bind(format=schema_dict)
        raw = configured_llm.invoke(prompt).content
        if not isinstance(raw, str):
            raise TypeError(f"expected string response, got {type(raw).__name__}")
        parsed = json.loads(raw)
        return schema_cls.model_validate(parsed)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"structured output ({schema_cls.__name__}) failed via direct "
            f"format=schema: {type(exc).__name__}: {exc}"
        )

    if not use_fallback:
        return None

    # ── Fallback: invoke + clean + json.loads ─────────────────────────────
    # Se importa de forma perezosa para que la carga del módulo no arrastre
    # refine_intent (y sus pesadas dependencias langgraph) en los llamadores
    # que nunca necesiten el fallback.
    try:
        from utils.refine_intent import clean_llm_json_response
    except Exception:  # noqa: BLE001
        # Si incluso el import está roto no se puede recurrir al fallback; se devuelve None.
        return None

    try:
        raw = llm.invoke(prompt).content.strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"fallback invoke for {schema_cls.__name__} raised: "
            f"{type(exc).__name__}: {exc}"
        )
        return None

    cleaned = clean_llm_json_response(raw)
    try:
        parsed_dict = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning(
            f"fallback for {schema_cls.__name__}: JSON parse failed: {exc}. "
            f"First 200 chars: {cleaned[:200]!r}"
        )
        return None

    try:
        return schema_cls.model_validate(parsed_dict)
    except ValidationError as exc:
        logger.warning(
            f"fallback for {schema_cls.__name__}: schema validation failed. "
            f"{exc.error_count()} error(s). First: {exc.errors()[0] if exc.errors() else 'n/a'}"
        )
        return None
