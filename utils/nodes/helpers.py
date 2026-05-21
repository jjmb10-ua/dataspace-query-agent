# utils/nodes/helpers.py
#
# Helpers compartidos por los nodos del agente de extracción. Las funciones
# ``clean_llm_json_response`` y ``format_catalog_context`` son las
# canónicas de ``utils.refine_intent`` y se reexportan aquí para mantener
# los imports históricos de los nodos sin duplicar el código.
from typing import Dict, List, Any, Optional

from utils.adas_model import ADaSIntent
from utils.temporal_helpers import sql_filter_to_natural

from utils.refine_intent import (  # noqa: F401 (re-export)
    clean_llm_json_response,
    format_catalog_context,
)


def ensure_catalog_list(catalogs) -> List[Dict]:
    """Asegura que catalogs sea siempre una lista (compatibilidad legacy)."""
    if not catalogs:
        return []
    if isinstance(catalogs, dict):
        return [catalogs]
    return catalogs

def build_query_confirmation(intent: ADaSIntent, catalogs: List[Dict]) -> str:
    """Construye mensaje de confirmación de la consulta multi-catálogo."""
    
    # Catálogos involucrados
    involved = intent.catalogs_involved or [c.get("catalog_id") for c in catalogs]
    cat_names = [
        c.get("name", c.get("catalog_id", "N/A"))
        for c in catalogs if c.get("catalog_id") in involved
    ]
    catalogs_text = ", ".join(cat_names) if cat_names else "todos los catálogos"
    
    phenomenon = intent.phenomenon or "Datos"
    
    # GROUP BY
    if intent.explicit_categories:
        group_by = ", ".join([
            f"{c.attribute_name} ({c.dimension_type.value if c.dimension_type else 'cat'})" 
            for c in intent.explicit_categories
        ])
    else: 
        group_by = "sin agrupación"
    
    # WHERE filters - usar sql_filter_to_natural para conversión
    filters_adas = []
    
    # Crear lookup de filtros temporales por columna
    temporal_filter_lookup = {
        tf.get("column"): tf.get("filter") 
        for tf in intent.temporal_filters
    }
    
    for c in intent.implicit_categories:
        if c.instances: 
            filters_adas.append(f"{c.attribute_name}: {', '.join(str(i) for i in c.instances)}")
        # Buscar filtro temporal correspondiente en intent.temporal_filters
        temporal_filter = temporal_filter_lookup.get(c.attribute_name)
        if temporal_filter: 
            filters_adas.append(sql_filter_to_natural(temporal_filter))
    
    filters_text = " | ".join(filters_adas) if filters_adas else "sin filtros específicos"
    
    # Medidas (lenguaje natural, sin notación SQL)
    FUNC_NAMES = {
        "COUNT": "conteo de", 
        "SUM": "suma de", 
        "AVG": "promedio de", 
        "MAX": "máximo de", 
        "MIN": "mínimo de"
    }
    if intent.summary_attributes:
        measure_parts = []
        for a in intent.summary_attributes:
            func_val = a.aggregation_function.value if a.aggregation_function else "NONE"
            func_name = FUNC_NAMES.get(func_val, "")
            measure_parts.append(f"{func_name} {a.attribute_name}" if func_name else a.attribute_name)
        measures = ", ".join(measure_parts)
    else: 
        measures = "todas las columnas (datos crudos)"
    
    # Tipo
    query_type = intent.aggregation_type or 'raw'
    if intent.requires_join: 
        query_type += " (consulta cruzada con JOIN)"
    
    return f"""Entendido. Voy a realizar la siguiente consulta:

  Fenomeno:    {phenomenon}
  Catalogos:   {catalogs_text}
  Medidas:     {measures}
  Agrupar por: {group_by}
  Filtros:     {filters_text}
  Tipo:        {query_type}

  Procedo con la extraccion? (si/no)"""


def build_restriction_message(access_validation: Dict[str, Any], catalogs: List[Dict], intent: Optional[ADaSIntent] = None) -> str:
    """Construye mensaje de restricciones de acceso para el nodo de negociación."""
    transformations = access_validation.get("required_transformations", [])
    duties = access_validation.get("duties", [])
    denied_columns = access_validation.get("denied_columns", [])
    
    # Mapa de nombres de catálogos
    catalog_names = {cat.get("catalog_id", cat.get("id", "unknown")): cat.get("name", cat.get("catalog_id", cat.get("id", "unknown"))) for cat in catalogs}
    msg_lines = ["[AVISO] Tu consulta esta sujeta a restricciones de acceso o reglas de formato:\n"]
    
    # Agregar advertencias de summarizability si existen
    if intent and intent.validation_warnings:
        msg_lines.append("[Reglas de analisis y agregacion:")
        for w in intent.validation_warnings: 
            msg_lines.append(f"  • {w}")
        msg_lines.append("")

    # Agrupar restricciones por catálogo
    restrictions_by_catalog = {}

    for t in transformations:
        cat_id = t.get("catalog_id", "unknown")
        if cat_id not in restrictions_by_catalog: restrictions_by_catalog[cat_id] = []
        action = t.get("action", "")
        method = t.get("method", "")
        target = t.get("target", "*")

        if action == "aggregate":
            method_text = {"mean": "promedios", "sum": "sumas", "count": "conteos"}.get(method, f"valores agregados ({method})")
            if target == "*": 
                restrictions_by_catalog[cat_id].append(
                    f"Solo puedes acceder a **{method_text}** de los datos, no a datos individuales"
                )
            else: 
                restrictions_by_catalog[cat_id].append(
                    f"La columna **{target}** solo está disponible como **{method_text}**"
                )
        elif action in ["anonymize", "pseudonymize"]: 
            restrictions_by_catalog[cat_id].append(
                f"La columna **{target}** será anonimizada"
            )
        elif action == "redact": 
            restrictions_by_catalog[cat_id].append(
                f"La columna **{target}** será eliminada de los resultados"
            )
    
    for dc in denied_columns:
        cat_id = dc.get("catalog_id", "unknown")
        if cat_id not in restrictions_by_catalog: 
            restrictions_by_catalog[cat_id] = []
        restrictions_by_catalog[cat_id].append(
            f"No tienes acceso a la columna **{dc.get('column')}**"
        )
    
    for cat_id, restrictions in restrictions_by_catalog.items():
        cat_name = catalog_names.get(cat_id, cat_id)
        msg_lines.append(f"  {cat_name}:")
        for r in restrictions: 
            msg_lines.append(f"  • {r}")
        msg_lines.append("")
    
    if duties:
        msg_lines.append("[Obligaciones post-acceso:]")
        for d in duties:
            action = d.get("action", "")
            if action == "attribute": 
                msg_lines.append("  • Debes citar la fuente de los datos")
            elif action == "delete":
                constraint = d.get("constraint", {})
                if constraint and constraint.get("rightOperand"): 
                    msg_lines.append(f"  • Los datos deben eliminarse tras {constraint['rightOperand']}")
                else: 
                    msg_lines.append("  • Los datos deben eliminarse tras su uso")
            elif action == "notify": 
                msg_lines.append("  • Debes notificar al proveedor del uso de los datos")
            else: 
                msg_lines.append(f"  • {action}")
        msg_lines.append("")
    
    msg_lines.append("**Opciones:**")
    msg_lines.append("1 **Aceptar** las restricciones (reformularé tu consulta automáticamente)")
    msg_lines.append("2 **Reformular** tu consulta teniendo en cuenta estas restricciones")
    msg_lines.append("\n¿Qué prefieres?")
    
    return "\n".join(msg_lines)
