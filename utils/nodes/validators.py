# utils/nodes/validators.py
import json
from typing import Dict, Any, Optional, List
from langchain_ollama import ChatOllama
from utils.logging_config import get_logger
logger = get_logger(__name__)

from utils.adas_model import ADaSIntent
from utils.odrl.policy import ODRLPolicy
from utils.odrl.actions import Action
from utils.odrl.evaluator import PolicyEvaluator, Decision, Transformation
from models.access_claim import AccessClaim, get_example_user_claims


def _find_semantic_matches_llm(requested_attr: str, columns: List[Dict], llm: ChatOllama) -> List[Dict]:
    """Usa el LLM para encontrar columnas semánticamente similares al atributo solicitado."""
    if not columns: return []

    # Construir lista de columnas para el prompt
    columns_text = "\n".join([
        f"- {c['column_name']} ({c['column_type']}): {c['description'][:100] if c['description'] else 'Sin descripción'}"
        for c in columns[:20]] # Limitar a 20 para no saturar el prompt
    )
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
        return matches[:5] # Máximo 5 sugerencias
    
    except Exception as e:
        logger.warning(f"Error en matching LLM: {e}")
        return []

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
                "description": col.get("description", "")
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

def build_metadata_suggestion(validation_result: Dict[str, Any]) -> Optional[str]:
    """
    Construye un mensaje amigable sugiriendo alternativas cuando faltan datos.
    
    Args:
        validation_result: Resultado de validate_intent_metadata con missing_attributes
    
    Returns: Mensaje para el usuario, o None si no hay sugerencias que hacer.
    """
    if validation_result["valid"]: 
        return None
    
    missing = validation_result["missing_attributes"]
    if not missing: 
        return None
    
    lines = ["He revisado los datos disponibles y encontre lo siguiente:\n"]
    for item in missing:
        requested = item["requested"]
        context = item["context"]
        alternatives = item["alternatives"]
        
        if alternatives:
            # Hay alternativas disponibles
            alt_names = [f"**{a['column_name']}**" for a in alternatives[:3]]
            alt_text = ", ".join(alt_names[:-1]) + f" o {alt_names[-1]}" if len(alt_names) > 1 else alt_names[0]
            
            # Mostrar de qué catálogo viene
            catalogs_with_alt = list(set(a["catalog_name"] for a in alternatives[:3]))
            cat_text = f" (disponible en: {', '.join(catalogs_with_alt)})"
            
            lines.append(f"  [NO] No tengo datos de **{requested}** para {context}.")
            lines.append(f"  [SI] Pero si tengo: {alt_text}{cat_text}\n")
        else:
            # No hay alternativas
            lines.append(f"  [NO] No tengo datos de **{requested}** en ninguno de los catalogos disponibles.\n")
    
    # Preguntar al usuario
    lines.append("¿Te gustaría usar alguna de estas alternativas?")
    
    return "\n".join(lines)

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
            if '?' in line: return line.strip()
        
        # Fallback: retornar respuesta completa si es corta
        return response.strip() if len(response) < 200 else None
    
    except Exception as e:
        logger.error(f"Error detectando gaps: {e}")
        return None

# ``extract_query_intent`` vive en utils.refine_intent (única fuente de
# verdad). Es HITL-aware (filtra los mensajes de negociación [AVISO] del
# historial), está restringido por gramática a los slugs de catálogo
# disponibles y llama automáticamente a ``validate_summarizability()`` —
# todo lo que necesitan el agente productivo y el benchmark, en una sola
# implementación. Se reexporta aquí para que los imports existentes
# sigan funcionando.
from utils.refine_intent import extract_query_intent  # noqa: F401

def _evaluate_odrl_policies(catalogs: List[Dict], claims: Dict[str, Any], intent: ADaSIntent) -> Dict[str, Any]:
    """
    Evalúa políticas ODRL embebidas en los catálogos.
    
    Args:
        catalogs: Lista de catálogos (pueden tener 'odrl_policy')
        claims: Claims del usuario como dict (purpose, role, spatial)
        intent: Intención del usuario (para determinar action)
    
    Returns:
        {
            "has_odrl_policies": bool,
            "odrl_evaluated_catalogs": [catalog_id],
            "access_granted": bool,
            "denied_catalogs": [catalog_id],
            "transformations": [{action, target, method}],
            "duties": [{action, constraint}],
            "denied_columns": [...],
            "anonymized_columns": [...],
            "message": str
        }
    """
    result = {
        "has_odrl_policies": False,
        "odrl_evaluated_catalogs": [],
        "access_granted": True,
        "denied_catalogs": [],
        "transformations": [],
        "duties": [],
        "denied_columns": [],
        "anonymized_columns": [],
        "message": None
    }
    
    # Determinar acción base para ODRL según el intent
    # Si la consulta solicita agregaciones, la acción principal es AGGREGATE. Si es raw data, es READ.
    requested_action = Action.AGGREGATE if intent.aggregation_type in ["aggregated", "cross_table"] else Action.READ
    logger.info(f"   Accion ODRL inferida del intent: {requested_action.value}")
    
    messages = []
    
    for catalog in catalogs:
        cat_id = catalog.get("catalog_id") or catalog.get("id", "unknown")
        odrl_policy_data = catalog.get("odrl_policy")
        if not odrl_policy_data: 
            continue # Este catálogo no tiene ODRL, se procesará con claims
        
        result["has_odrl_policies"] = True
        result["odrl_evaluated_catalogs"].append(cat_id)
        
        # Deserializar y evaluar política
        try:
            # Añadir UID si no existe
            if "uid" not in odrl_policy_data: 
                odrl_policy_data = {**odrl_policy_data, "uid": f"policy:{cat_id}"}
            policy = ODRLPolicy.from_dict(odrl_policy_data)
            
            # Evaluar la acción solicitada
            evaluator = PolicyEvaluator(policy)
            eval_result = evaluator.evaluate(requested_action, claims)
            
            # Si piden READ y está denegado, verificar si AGGREGATE está permitido (para sugerir negociación)
            if requested_action == Action.READ and eval_result.decision != Decision.PERMIT:
                alt_eval = evaluator.evaluate(Action.AGGREGATE, claims)
                if alt_eval.decision == Decision.PERMIT:
                    logger.info(f"    {cat_id}: READ denegado, pero AGGREGATE permitido. Forzando transformación.")
                    eval_result = alt_eval
                    # Forzamos una transformación global para que cambie de raw a aggregate
                    eval_result.required_transformations.append(
                        Transformation(action=Action.AGGREGATE, target="*", method="aggregate")
                    )
            
            # Detección de conflicto: la política ODRL fuerza un método de
            # agregación distinto al que ha pedido el usuario. Se añade un
            # warning al intent para que ``build_restriction_message()`` lo
            # surface en el flujo HITL.
            if requested_action == Action.AGGREGATE and eval_result.decision == Decision.PERMIT:
                for t in eval_result.required_transformations:
                    if t.action == Action.AGGREGATE and t.method:
                        intent_funcs = [
                            a.aggregation_function.value.lower()
                            for a in intent.summary_attributes
                            if a.aggregation_function
                        ]
                        clashing = [f for f in intent_funcs if f != t.method.lower()]
                        if clashing:
                            logger.info(
                                f"    [WARN] {cat_id}: Conflicto de agregaciones. "
                                f"Pedido: {clashing} -> Requerido por politica: {t.method}"
                            )
                            warning = (
                                f"La política de '{cat_id}' requiere '{t.method}' "
                                f"en lugar de {clashing}. Se aplicará automáticamente."
                            )
                            if warning not in intent.validation_warnings:
                                intent.validation_warnings.append(warning)

            if eval_result.decision == Decision.PERMIT:
                logger.info(f"      [OK] {cat_id}: PERMITIDO")
                
                # Recopilar transformaciones
                for t in eval_result.required_transformations:
                    logger.info(f"Transformación requerida: {t.action.value} en '{t.target}'")
                    result["transformations"].append({
                        "catalog_id": cat_id, 
                        "action": t.action.value, 
                        "target": t.target, 
                        "method": t.method
                    })
                    # Si es anonymize, añadir a anonymized_columns
                    if t.action.value in ["anonymize", "pseudonymize"]:
                        result["anonymized_columns"].append({
                            "catalog_id": cat_id, 
                            "column": t.target
                        })
                
                # Recopilar duties
                for d in eval_result.applicable_duties:
                    logger.info(f"Duty: {d.action.value}")
                    result["duties"].append({
                        "catalog_id": cat_id,
                        "action": d.action.value,
                        "constraint": d.constraint.to_dict() if d.constraint else None
                    })
                
                messages.append(f"[OK] {cat_id}: Acceso permitido")
            else:
                logger.info(f"[DENEGADO] {cat_id}: {eval_result.explanation}")
                result["access_granted"] = False
                result["denied_catalogs"].append(cat_id)
                messages.append(f"[DENEGADO] {cat_id}: {eval_result.explanation}")
        
        except Exception as e:
            logger.warning(f"Error evaluando ODRL para {cat_id}: {e}")
            # En caso de error, NO denegar pero marcar como no evaluado
            result["odrl_evaluated_catalogs"].remove(cat_id)
            
    if messages: 
        result["message"] = "\n".join(messages)
    
    return result

def validate_access_policies(intent: ADaSIntent, catalogs: List[Dict], user_claims: List[Any] = None) -> Dict[str, Any]:
    """
    Valida el acceso a datos evaluando las políticas ODRL de los catálogos involucrados.
    
    Solo evalúa los catálogos referenciados en intent.catalogs_involved.
    Si algunos catálogos son denegados, la consulta puede continuar con los permitidos
    siempre que haya al menos uno con acceso concedido.
    
    Args:
        intent: La intención del usuario (contiene catalogs_involved)
        catalogs: Catálogos disponibles con sus políticas ODRL
        user_claims: Claims del usuario (lista de AccessClaim). Si es None,
                     se usa el perfil 'researcher' por defecto.
    
    Returns:
        {
            "access_granted": bool,              # True si AL MENOS UN catálogo está permitido
            "permitted_catalogs": [catalog_id],
            "denied_catalogs": [catalog_id],
            "denied_columns": [...],
            "anonymized_columns": [...],
            "required_transformations": [...],
            "duties": [...],
            "message": str,
            "odrl_used": bool
        }
    """
    # Si no hay claims, usar perfil de investigador por defecto.
    # En producción esto vendría del token JWT del usuario.
    if user_claims is None:
        user_claims = get_example_user_claims("researcher")
    
    # Filtrar catálogos a evaluar según catalogs_involved del intent
    involved_ids = set(intent.catalogs_involved) if intent and intent.catalogs_involved else set()
    if involved_ids:
        catalogs_to_evaluate = [c for c in catalogs if c.get("catalog_id", c.get("id")) in involved_ids]
    else:
        catalogs_to_evaluate = catalogs
    
    # Convertir lista de AccessClaim a dict para el evaluador ODRL
    claims_dict = {}
    for c in user_claims:
        claims_dict[c.claim_type] = c.claim_value
    
    # Evaluar políticas ODRL de cada catálogo
    odrl_results = _evaluate_odrl_policies(catalogs_to_evaluate, claims_dict, intent)
    
    # Determinar catálogos permitidos
    evaluated_ids = set(c.get("catalog_id", c.get("id")) for c in catalogs_to_evaluate)
    permitted_catalogs = [cat_id for cat_id in evaluated_ids if cat_id not in odrl_results["denied_catalogs"]]
    has_permitted = len(permitted_catalogs) > 0
    
    # Log resumen
    logger.info(f"Validacion de acceso: {len(permitted_catalogs)}/{len(evaluated_ids)} catalogos permitidos")
    if odrl_results["denied_catalogs"]:
        logger.info(f"   [DENEGADO] {odrl_results['denied_catalogs']}")
    
    return {
        "access_granted": has_permitted,
        "permitted_catalogs": permitted_catalogs,
        "denied_catalogs": odrl_results["denied_catalogs"],
        "denied_columns": odrl_results.get("denied_columns", []),
        "anonymized_columns": odrl_results.get("anonymized_columns", []),
        "required_transformations": odrl_results.get("transformations", []),
        "duties": odrl_results.get("duties", []),
        "message": odrl_results.get("message"),
        "odrl_used": True
    }
