# refine_intent.py
import json
import re
from typing import Dict, Any, Optional, List, Tuple
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langgraph.runtime import Runtime

# Importar modelo ADaS
from utils.adas_model import ADaSIntent

# Logging centralizado
from utils.logging_config import get_logger
logger = get_logger(__name__)


# ---------- 1) Funciones auxiliares ----------
def format_catalog_context(catalogs: List[Dict], id_field: str = "slug") -> str:
    """Formatea los metadatos de múltiples catálogos para incluir en prompts.

    Cada bloque presenta el ID como un campo plano ``id: <slug>`` en línea
    propia. Se evitan prefijos del tipo ``# Catalog ID:`` porque los modelos
    pequeños los copian literalmente al rellenar el campo ``catalog`` del
    JSON de salida. El encabezado ``CATÁLOGO:`` no lleva ordinal para que
    el modelo no use ``"CATALOGO_1"`` como identificador.

    Args:
        id_field: campo del catálogo normalizado que se expone como ``id``
            en el prompt. Por defecto ``slug`` — corto, legible, y que los
            modelos ≤3B pueden copiar verbatim. Se puede usar ``catalog_id``
            para mostrar el UUID original cuando se requiera trazabilidad.
    """
    if not catalogs:
        return "No hay catálogos disponibles."

    sections = []
    for catalog in catalogs:
        catalog_id = (
            catalog.get(id_field)
            or catalog.get("catalog_id")
            or "N/A"
        )
        columns_info = "\n".join([
            f"    - {c['name']} ({c['type']}): {c.get('description', 'Sin descripción')}"
            for c in catalog.get("columns", [])
        ])

        join_keys = catalog.get("join_keys", [])
        join_info = f"  join_keys: {', '.join(join_keys)}" if join_keys else ""

        # Restricciones ODRL: si el catálogo declara transformaciones obligatorias
        # (anonimización, agregación obligatoria, redacción de columnas), se
        # exponen en el prompt para que el LLM no proponga consultas que las
        # violen. El agente productivo necesita este bloque; el bench opera
        # con catálogos sin política ODRL, por lo que el bloque queda vacío
        # de forma transparente.
        transformations_info = ""
        odrl_policy = catalog.get("odrl_policy", {})
        if odrl_policy and "permission" in odrl_policy:
            trans_list = []
            for perm in odrl_policy.get("permission", []):
                for t in perm.get("transformation", []):
                    action = t.get("action")
                    target = t.get("target")
                    method = t.get("method", "")
                    if action == "aggregate":
                        trans_list.append(
                            f"Solo se permiten consultas agregadas (método: {method}) para: {target}"
                        )
                    elif action in ("anonymize", "pseudonymize"):
                        trans_list.append(f"La columna {target} será anonimizada.")
                    elif action == "redact":
                        trans_list.append(f"La columna {target} será eliminada.")
            if trans_list:
                transformations_info = (
                    "\n  restricciones_odrl:\n    " + "\n    ".join(sorted(set(trans_list)))
                )

        section = f"""CATÁLOGO:
  id: {catalog_id}
  nombre: {catalog.get('name', 'N/A')}
  descripción: {catalog.get('description', 'N/A')}
  ámbito_geográfico: {catalog.get('geographic_scope', 'N/A')}
  rango_temporal: {catalog.get('temporal_range', {}).get('start', '?')} a {catalog.get('temporal_range', {}).get('end', '?')}
  total_filas: {catalog.get('row_count', 'N/A'):,}{transformations_info}
{join_info}
  columnas:
{columns_info}"""
        sections.append(section)

    return "\n" + "="*50 + "\n--------------\n".join(sections) + "\n" + "="*50 + "\n"

def clean_llm_json_response(response: str) -> str:
    """
    Limpia la respuesta cruda del LLM para extraer JSON válido.
    """
    text = response.strip()
    
    # Caso 1: ```json ... ```
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    # Caso 2: ``` ... ```
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    
    # Caso 3: Texto antes del JSON - buscar { o [
    if text and text[0] not in '{[':
        brace_idx = text.find('{')
        bracket_idx = text.find('[')
        if brace_idx == -1 and bracket_idx == -1:
            return text  # No hay JSON
        start_idx = min(i for i in [brace_idx, bracket_idx] if i >= 0)
        text = text[start_idx:]
    
    # Caso 4: Texto después del JSON - encontrar el cierre correcto
    if text.startswith('{'):
        depth = 0
        for i, char in enumerate(text):
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    text = text[:i+1]
                    break
    elif text.startswith('['):
        depth = 0
        for i, char in enumerate(text):
            if char == '[':
                depth += 1
            elif char == ']':
                depth -= 1
                if depth == 0:
                    text = text[:i+1]
                    break
    
    # Caso 5: Trailing commas (,] o ,})
    import re
    text = re.sub(r',\s*}', '}', text)
    text = re.sub(r',\s*]', ']', text)
    
    return text

def find_similar_columns(requested_attr: str, catalogs: List[Dict], llm: ChatOllama = None) -> List[Dict]:
    """
    Busca columnas similares a lo que el usuario pidió.
    Útil para sugerir alternativas cuando no existe lo solicitado.
    
    Estrategia de búsqueda (3 capas + LLM):
    1. Match exacto: nombre == solicitado
    2. Match parcial: substring en nombre
    3. Match en descripción: substring en description
    4. Match semántico (LLM): si hay llm disponible, pregunta al modelo
    
    Returns: Lista de {catalog_id, column_name, similarity_reason}
    """
    similar = []
    requested_lower = requested_attr.lower()
    
    # Recopilar todas las columnas para posible análisis LLM
    all_columns_for_llm = []
    
    for cat in catalogs:
        cat_id = cat.get("catalog_id", "unknown")
        for col in cat.get("columns", []):
            col_name = col.get("name", "").lower()
            col_desc = col.get("description", "").lower()
            
            col_info = {
                "catalog_id": cat_id,
                "catalog_name": cat.get("name", cat_id),
                "column_name": col["name"],
                "column_type": col.get("type", "unknown"),
                "description": col.get("description", ""),
            }
            
            # Match exacto
            if requested_lower == col_name:
                similar.append({**col_info, "match_type": "exacto"})
            # Match parcial en nombre
            elif requested_lower in col_name or col_name in requested_lower:
                similar.append({**col_info, "match_type": "parcial"})
            # Match en descripción
            elif requested_lower in col_desc:
                similar.append({**col_info, "match_type": "descripcion"})
            else:
                # Candidato para análisis LLM
                all_columns_for_llm.append(col_info)
    
    # Si no encontramos matches y tenemos LLM, usar matching semántico
    if not similar and llm and all_columns_for_llm:
        semantic_matches = _find_semantic_matches_llm(requested_attr, all_columns_for_llm, llm)
        similar.extend(semantic_matches)
    
    # Eliminar duplicados y ordenar por tipo de match
    seen = set()
    unique = []
    for item in similar:
        key = (item["catalog_id"], item["column_name"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    
    # Ordenar: exacto > parcial > descripcion > semantico
    priority = {"exacto": 0, "parcial": 1, "descripcion": 2, "semantico": 3}
    unique.sort(key=lambda x: priority.get(x["match_type"], 99))
    
    return unique


def _find_semantic_matches_llm(requested_attr: str, columns: List[Dict], llm: ChatOllama) -> List[Dict]:
    """
    Usa LLM para encontrar columnas semánticamente similares.
    """
    if not columns:
        return []
    
    # Construir lista de columnas para el prompt
    columns_text = "\n".join([
        f"- {c['column_name']} ({c['column_type']}): {c['description'][:100] if c['description'] else 'Sin descripción'}"
        for c in columns[:20]  # Limitar a 20 para no saturar el prompt
    ])
    
    prompt = f"""El usuario busca datos sobre "{requested_attr}" pero esa columna no existe.

Columnas disponibles:
{columns_text}

¿Cuáles de estas columnas podrían ser SINÓNIMOS o RELACIONADAS con "{requested_attr}"?

Ejemplos de relaciones válidas:
- "provincia" → "municipio" (ambas son ubicaciones geográficas)
- "año" → "fecha_ingreso" (se puede extraer el año de una fecha)
- "pacientes" → "patient_id" (se puede contar para obtener número de pacientes)

Responde SOLO con los nombres de columnas relacionadas, separados por comas.
Si ninguna es relacionada, responde "NINGUNA".

Columnas relacionadas:"""
    
    try:
        response = llm.invoke(prompt).content.strip()
        
        if "NINGUNA" in response.upper():
            return []
        
        # Parsear respuesta
        suggested_names = [name.strip().lower() for name in response.split(",")]
        
        # Buscar las columnas sugeridas en nuestra lista
        matches = []
        for col in columns:
            if col["column_name"].lower() in suggested_names:
                matches.append({**col, "match_type": "semantico"})
        
        return matches[:5]  # Máximo 5 sugerencias
        
    except Exception as e:
        logger.warning(f"Error en matching LLM: {e}")
        return []

# ---------- 1) Funciones refinamiento con LLM ----------
def extract_query_intent(messages: list, catalogs: list, llm: ChatOllama) -> Optional[ADaSIntent]:
    """
    Extrae la intención de consulta usando el modelo ADaS (Aggregate Data Structure)

    El modelo ADaS distingue entre:
    - Explicit Category Attributes: Dimensiones por las que se AGRUPA (GROUP BY)
    - Implicit Category Attributes: Dimensiones que FILTRAN (WHERE)
    - Summary Attributes: Medidas/métricas que se agregan (SUM, COUNT, etc.)

    Implementación: la llamada al LLM usa ``invoke_structured`` con un
    schema dinámico (``build_adas_intent_schema``) que restringe los
    identificadores de catálogo a los slugs disponibles vía ``Literal[*slugs]``.
    Esto activa el modo grammar-constrained de Ollama (``method="json_schema"``)
    y garantiza que la respuesta sea un JSON con la forma exacta esperada
    sin enum values inventados ni catálogos alucinados. Si la capa primaria
    falla, ``invoke_structured`` recurre al patrón ``invoke + clean +
    json.loads`` para no perder casos en modelos con backend inestable.

    La función es HITL-aware: filtra del historial los mensajes de
    negociación ODRL (``[AVISO]``, "restriccion...") emitidos por el agente
    productivo para no confundir al LLM con texto de negociación. Cuando se
    llama desde el bench con una lista de un solo ``HumanMessage``, el
    filtro es transparente y el ``history_section`` queda vacío.

    Returns:
        ADaSIntent con la intención estructurada, o None si no se pudo extraer.
    """
    user_messages = [m for m in messages if isinstance(m, HumanMessage)]
    if not user_messages:
        return None

    # Última consulta del usuario (la que se va a extraer).
    last_user_msg = user_messages[-1].content

    # Historial limpio: hasta los 5 mensajes anteriores al último, filtrando
    # los AIMessage de negociación ODRL para no contaminar el prompt.
    clean_history = []
    for m in messages[-6:-1]:
        if isinstance(m, AIMessage) and (
            "restriccion" in m.content.lower() or "[AVISO]" in m.content
        ):
            continue
        prefix = "Usuario: " if isinstance(m, HumanMessage) else "Asistente: "
        clean_history.append(f"{prefix}{m.content[:100]}")
    history_text = "\n".join(clean_history)
    history_section = (
        f"HISTORIAL RECIENTE (contexto opcional):\n{history_text}\n\n"
        if clean_history else ""
    )

    catalog_context = format_catalog_context(catalogs)

    logger.debug(f"Contexto de catalogo:\n{catalog_context}")

    # El schema (ADaSIntentLLM) fuerza la forma JSON y los valores de los enums.
    # Se mantiene el prompt deliberadamente corto: el modelo gemma4:e2b deja de
    # respetar la gramática format=<schema> cuando la entrada supera unos
    # 1500 tokens y cae a un fallback markdown/ReAct. Un bloque de reglas
    # compacto más un ejemplo trabajado son suficientes para que el schema
    # haga el resto.
    prompt = f"""{catalog_context}

{history_section}CONSULTA PRINCIPAL DEL USUARIO:
{last_user_msg}

TAREA: Extrae la intención del usuario en formato ADaS usando SOLO
columnas y catálogos que existan en el bloque CATÁLOGO de arriba.

REGLAS:
- "POR X" → explicit_categories incluye X (es GROUP BY).
- "CUÁNTOS X" / "NÚMERO DE X" → summary_attributes con function="COUNT".
- "SUMA DE X" → summary_attributes con function="SUM", attribute=X.
- "MEDIA DE X" / "PROMEDIO DE X" → summary_attributes con function="AVG".
- "EN Y" / "DONDE X=Y" sin "por" → implicit_categories con instances=[Y].
- catalogs_involved: copia el ID tras `id:` EXACTAMENTE, sin <>, sin comillas.
- En cada attribute, `catalog` debe coincidir con el ID donde está esa columna.
- requires_join=true SOLO si catalogs_involved tiene >1 elemento.
- aggregation_type: "raw" sin agregación, "aggregated" con un catálogo,
  "cross_table" con dos o más.
- analysis_goal: frase en español describiendo el objetivo (NO vacía).

EJEMPLO. Si el bloque CATÁLOGO contiene:
   id: events-dataset
   columnas: Categoria, Asistentes, Fecha

Consulta "¿Cuántos eventos hay por categoría?" →
- catalogs_involved=["events-dataset"]
- explicit_categories=[{{attribute:"Categoria", catalog:"events-dataset", type:"categorical"}}]
- summary_attributes=[{{attribute:"*", catalog:"events-dataset", function:"COUNT"}}]
- aggregation_type="aggregated", requires_join=false
- analysis_goal="Contar eventos por categoría" """

    # Import perezoso: evita dependencia circular, ya que llm_structured.py
    # importa clean_llm_json_response de este módulo para su fallback.
    from utils.llm_schemas import ADaSIntentLLM, build_adas_intent_schema
    from utils.llm_structured import invoke_structured

    # ``slug`` es lo que el LLM ve en el prompt y lo que el schema
    # grammar-constrained fuerza. ``catalog_id`` es el identificador interno
    # canónico (tipo UUID) que el resto del pipeline espera. Se construye
    # un mapa slug→id para normalizar la predicción a IDs canónicos antes
    # de devolverla.
    slug_to_id: Dict[str, str] = {}
    catalog_slugs: List[str] = []
    for c in catalogs:
        cid = c.get("catalog_id", "unknown")
        slug = c.get("slug") or cid
        slug_to_id[slug] = cid
        # Se acepta también el catalog_id en bruto como auto-alias para que
        # los puntos de llamada que sigan emitiendo UUIDs sigan funcionando.
        slug_to_id[cid] = cid
        catalog_slugs.append(slug)

    default_slug = catalog_slugs[0] if catalog_slugs else "unknown"
    catalog_ids = [c.get("catalog_id", "unknown") for c in catalogs]

    # Se construye un schema restringido a los slugs conocidos. El decoder
    # grammar-constrained de Ollama rechazará cualquier secuencia de tokens
    # que produzca un identificador de catálogo fuera de este conjunto —
    # la alucinación se vuelve imposible por construcción.
    schema_cls = build_adas_intent_schema(catalog_slugs)

    try:
        wire_intent = invoke_structured(llm, schema_cls, prompt)
        if wire_intent is None:
            logger.error("Extracción ADaS devolvió None tras structured+fallback")
            return ADaSIntent.default(catalog_ids)

        adas_intent = wire_intent.to_adas_intent(default_slug)
        _resolve_catalog_slugs(adas_intent, slug_to_id)
        adas_intent.validate_summarizability()
        return adas_intent

    except Exception as e:  # noqa: BLE001
        logger.error(f"Error mapeando ADaSIntentLLM a ADaSIntent: {e}")
        return ADaSIntent.default(catalog_ids)


def _resolve_catalog_slugs(intent: ADaSIntent, slug_to_id: Dict[str, str]) -> None:
    """Traduce cada referencia a catálogo dentro de ``intent`` de slug a
    ``catalog_id`` canónico usando ``slug_to_id``.

    El LLM está restringido a emitir slugs (véase ``build_adas_intent_schema``).
    El resto del pipeline (evaluación ODRL, planificación SQL, juez del
    bench) indexa por ``catalog_id``, por lo que se normaliza *inmediatamente*
    tras la extracción. Los valores desconocidos pasan tal cual — solo
    relevante en rutas de código donde el schema no esté restringido.
    """
    intent.catalogs_involved = [
        slug_to_id.get(s, s) for s in intent.catalogs_involved
    ]
    for c in intent.explicit_categories:
        c.source_catalog = slug_to_id.get(c.source_catalog, c.source_catalog)
    for c in intent.implicit_categories:
        c.source_catalog = slug_to_id.get(c.source_catalog, c.source_catalog)
    for s in intent.summary_attributes:
        s.source_catalog = slug_to_id.get(s.source_catalog, s.source_catalog)
    for tf in intent.temporal_filters:
        cat = tf.get("catalog")
        if cat in slug_to_id:
            tf["catalog"] = slug_to_id[cat]
    intent.requires_join = len(set(intent.catalogs_involved)) > 1

def validate_intent_metadata(intent: ADaSIntent, catalogs: List[Dict], llm: ChatOllama = None) -> Dict[str, Any]:
    """
    Valida que los atributos del intent existan en los catálogos.
    
    Esta es una validación de seguridad por si el LLM inventa columnas.
    El LLM ya tiene el catálogo completo en su prompt, así que debería
    usar solo columnas existentes, pero verificamos por si acaso.
    
    Args:
        intent: La intención del usuario
        catalogs: Lista de catálogos disponibles
        llm: Modelo LLM para matching semántico (opcional)
    
    Returns:
        {"valid": bool, "missing_attributes": [...]}
    """
    # 1. Recopilar todas las columnas disponibles
    all_columns = set()
    for cat in catalogs:
        for c in cat.get("columns", []):
            all_columns.add(c["name"].lower())
    
    # 2. Recopilar todos los atributos del intent
    requested_attrs = []
    
    for cat in intent.explicit_categories:
        if cat.attribute_name:
            requested_attrs.append({"name": cat.attribute_name, "context": "agrupación"})
    
    for cat in intent.implicit_categories:
        if cat.attribute_name:
            requested_attrs.append({"name": cat.attribute_name, "context": "filtro"})
    
    for attr in intent.summary_attributes:
        if attr.attribute_name and attr.attribute_name != "*":
            requested_attrs.append({"name": attr.attribute_name, "context": "medida"})
    
    # 3. Encontrar los que no existen
    missing = [a for a in requested_attrs if a["name"].lower() not in all_columns]
    
    if not missing:
        return {"valid": True, "missing_attributes": []}
    
    # 4. Buscar alternativas para los faltantes (una sola búsqueda)
    missing_with_alts = []
    for m in missing:
        alts = find_similar_columns(m["name"], catalogs, llm)
        missing_with_alts.append({
            "requested": m["name"],
            "context": m["context"],
            "alternatives": alts[:3]
        })
    
    return {"valid": False, "missing_attributes": missing_with_alts}

def detect_query_gaps(intent: ADaSIntent, catalogs: List[Dict], llm: ChatOllama, attempts: int = 0) -> Optional[str]:
    """
    Detecta si faltan detalles importantes para la consulta multi-catálogo.
    
    Usando modelo ADaS considera:
    1. ¿Hay explicit_categories (GROUP BY) claramente definidas?
    2. ¿Hay summary_attributes con funciones de agregación válidas?
    3. ¿Las implicit_categories (WHERE) tienen sentido?
    """
    if attempts >= 2:
        logger.warning(f"Límite de clarificaciones alcanzado ({attempts})")
        return None
    
    total_rows = sum(cat.get("row_count", 0) for cat in catalogs)
    num_catalogs = len(catalogs)
    
    # Análisis ADaS
    has_explicit_categories = bool(intent.explicit_categories)
    has_summary_attrs = bool(intent.summary_attributes)
    
    # Si hay warnings de summarizability, loggearlos pero NO preguntar al usuario
    # (el usuario no entiende términos técnicos como "reckoning" o "tally")
    if intent.validation_warnings:
        for w in intent.validation_warnings:
            logger.debug(f"[Interno] {w}")
    
    # REGLA DE TOLERANCIA: Si el usuario ya especificó suficiente información, NO preguntar más
    is_aggregated = intent.aggregation_type in ["aggregated", "cross_table"]
    
    # Si es agregación Y tiene dimensiones de agrupación Y tiene medidas → proceder
    if is_aggregated and has_explicit_categories and has_summary_attrs:
        logger.debug("Consulta bien especificada (ADaS completo)")
        return None
    
    # Si es datos crudos ("raw"), no necesitamos agrupación
    if intent.aggregation_type == "raw":
        logger.debug("Consulta de datos crudos - no requiere clarificación")
        return None
    
    # Construir resumen para el prompt
    group_by_attrs = [c.attribute_name for c in intent.explicit_categories]
    filter_attrs = [f"{c.attribute_name}: {c.instances}" for c in intent.implicit_categories if c.instances]
    measures = [f"{a.aggregation_function.value if a.aggregation_function else 'NONE'}({a.attribute_name})" for a in intent.summary_attributes]
    
    prompt = f"""CONSULTA DEL USUARIO:
Objetivo: {intent.analysis_goal or "No especificado"}
Catálogos involucrados: {intent.catalogs_involved} ({num_catalogs} catálogo(s), {total_rows:,} filas totales)
Tipo de resultado: {intent.aggregation_type or "raw"}

Desglose:
- Agrupar por: {', '.join(group_by_attrs) if group_by_attrs else 'ninguno (datos individuales)'}
- Filtrar por: {', '.join(filter_attrs) if filter_attrs else 'sin filtros específicos'}
- Calcular: {', '.join(measures) if measures else 'mostrar datos tal cual'}

=== TU TAREA ===
Decide si necesitas hacerle UNA pregunta al usuario para clarificar su consulta.

PREGUNTAR SI:
1. Quiere un resumen/conteo pero no especificó cómo agrupar los datos
2. No está claro qué columnas o métricas quiere ver
3. Usa múltiples catálogos pero no está claro qué relación busca

NO PREGUNTAR SI:
1. Ya especificó claramente qué quiere ver y cómo
2. Aunque falten detalles, podemos inferir algo razonable

IMPORTANTE: 
- NO uses jerga técnica (GROUP BY, dimensiones, métricas)
- Habla como un asistente amigable
- Pregunta concreta: "¿Quieres ver los datos agrupados por ciudad, por fecha, o todos juntos?"

Responde SOLO con:
- Una pregunta corta y amigable, O
- "NO_CLARIFICATION_NEEDED" si todo está claro"""

    try:
        response = llm.invoke(prompt).content.strip()
        
        if "NO_CLARIFICATION_NEEDED" in response.upper():
            return None
        
        # Extraer solo la pregunta (buscar línea con '?')
        lines = response.split('\n')
        for line in lines:
            if '?' in line:
                return line.strip()
        
        # Fallback: retornar respuesta completa si es corta
        return response.strip() if len(response) < 200 else None
        
    except Exception as e:
        logger.error(f"Error detectando gaps: {e}")
        return None