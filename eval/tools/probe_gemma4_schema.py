"""Probe: ¿respeta gemma4 el modo grammar de Ollama cuando el prompt es largo?

Este script reproduce el prompt del *bench* verbatim y prueba cuatro
configuraciones para aislar qué eje rompe:

  1. PLAIN              — prompt largo, sin format          (baseline)
  2. format="json"       — prompt largo, gramática JSON plana
  3. format=<schema>     — prompt largo, gramática de schema completo
  4. format=<schema> vía model_copy — replica ``invoke_structured`` exactamente

Si (3) funciona pero (4) falla, el bug está en la ruta ``model_copy``. Si
tanto (3) como (4) funcionan, el bug está en otro sitio (construcción del
prompt en el bench). Si (3) falla pero (1) devuelve texto plausible,
gemma4 abandona el modo grammar al superar un cierto tamaño de prompt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from models.catalog import load_catalogs
from utils.llm_schemas import ADaSIntentLLM
from utils.refine_intent import format_catalog_context


def build_bench_prompt() -> str:
    """Reproduce el prompt exacto que el bench construye para el primer caso del corpus."""
    catalogs = load_catalogs()
    catalog_context = format_catalog_context(catalogs)
    query = "¿Cuántos kioscos hay por distrito en Madrid?"
    conversation = f"Usuario: {query}"

    return f"""{catalog_context}

CONVERSACIÓN:
{conversation}

TAREA: Extrae la intención del usuario en formato ADaS usando SOLO
columnas y catálogos que existan en el bloque CATÁLOGO de arriba.

REGLAS:
- "POR X" → explicit_categories incluye X (es GROUP BY).
- "CUÁNTOS X" / "NÚMERO DE X" → summary_attributes con function="COUNT".
- "SUMA DE X" → summary_attributes con function="SUM", attribute=X.
- catalogs_involved: copia el ID tras `id:` EXACTAMENTE.
- aggregation_type: "raw", "aggregated" o "cross_table".

EJEMPLO. Si el bloque CATÁLOGO contiene id: dataset-events / columnas: Categoria, Asistentes:
Consulta "¿Cuántos eventos por categoría?" →
- catalogs_involved=["dataset-events"]
- explicit_categories=[{{attribute:"Categoria", catalog:"dataset-events", type:"categorical"}}]
- summary_attributes=[{{attribute:"*", catalog:"dataset-events", function:"COUNT"}}]
- aggregation_type="aggregated"
"""


def probe(label: str, llm: ChatOllama, prompt: str) -> None:
    print(f"\n=== {label} ===")
    print(f"prompt size: {len(prompt)} chars, ~{len(prompt)//4} tokens (rough)")
    print(f"llm.format type: {type(getattr(llm, 'format', None)).__name__}")
    try:
        raw = llm.invoke(prompt).content
        print(f"response length: {len(raw)} chars")
        print("--- first 400 chars ---")
        print(raw[:400])
        print("--- last 200 chars ---")
        print(raw[-200:] if len(raw) > 200 else "(same as above)")
        try:
            obj = json.loads(raw)
            keys = list(obj.keys()) if isinstance(obj, dict) else type(obj).__name__
            print(f"json.loads OK -> {keys}")
            # Se intenta validar contra el schema
            try:
                inst = ADaSIntentLLM.model_validate(obj)
                print(f"schema validation OK -> {len(inst.explicit_categories)} explicit, "
                      f"{len(inst.summary_attributes)} summary, "
                      f"agg_type={inst.aggregation_type}")
            except Exception as exc:  # noqa: BLE001
                print(f"schema validation FAILED: {type(exc).__name__}: {str(exc)[:200]}")
        except json.JSONDecodeError as exc:
            print(f"json.loads FAILED: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"invoke raised: {type(exc).__name__}: {exc}")


SHORT_PROMPT = """CATÁLOGO:
  id: dataset-events
  nombre: City Events
  columnas: Categoria, Asistentes, Fecha

Consulta del usuario: "¿Cuántos eventos hay por categoría?"

Devuelve un JSON con los campos:
- phenomenon (string)
- analysis_goal (string)
- catalogs_involved (lista de strings)
- explicit_categories (lista de objetos {attribute, catalog, type})
- implicit_categories (lista)
- summary_attributes (lista de objetos {attribute, catalog, function})
- aggregation_type (uno de: raw, aggregated, cross_table)
- requires_join (booleano)
"""


def main() -> None:
    base = dict(
        model="gemma4:e2b",
        base_url="http://127.0.0.1:11434",
        temperature=0.2,
        num_predict=2048,
        disable_streaming=True,
        client_kwargs={"timeout": 180},
    )

    prompt = build_bench_prompt()
    schema = ADaSIntentLLM.model_json_schema()

    # 1. Plain — baseline (prompt largo)
    probe("PLAIN (long prompt, no format)", ChatOllama(**base), prompt)

    # 2. format="json" — gramática JSON básica (prompt largo)
    probe('format="json" (long prompt)', ChatOllama(**base, format="json"), prompt)

    # 3. format=<schema> en construcción (estilo probe, prompt largo)
    probe("format=<schema> at __init__ (long prompt)", ChatOllama(**base, format=schema), prompt)

    # 4. format=<schema> vía model_copy (ruta invoke_structured, prompt largo)
    base_llm = ChatOllama(**base, format="json")  # imita json_mode de build_llm
    via_copy = base_llm.model_copy(update={"format": schema})
    probe("format=<schema> via model_copy (long prompt)", via_copy, prompt)

    # 5. format=<schema> vía model_copy con prompt CORTO — comprobación triple
    # de que el bug es la longitud del prompt y no la ruta model_copy de
    # invoke_structured.
    base_short = ChatOllama(**base, format="json")
    via_copy_short = base_short.model_copy(update={"format": schema})
    probe("format=<schema> via model_copy (SHORT prompt)", via_copy_short, SHORT_PROMPT)


if __name__ == "__main__":
    main()
