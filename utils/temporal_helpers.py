# temporal_helpers.py
# Funciones auxiliares para conversión de filtros temporales SQL a lenguaje natural.
#
# Este módulo contiene constantes y funciones para convertir expresiones SQL
# de filtros temporales a texto legible para el usuario.

import re


# ==========================================
# CONSTANTES TEMPORALES
# ==========================================

# Mapeo de rangos de meses a nombres naturales
MONTH_RANGE_NAMES = {
    (1, 4): "primer cuatrimestre",
    (5, 8): "segundo cuatrimestre",
    (9, 12): "tercer cuatrimestre",
    (1, 6): "primer semestre",
    (7, 12): "segundo semestre",
    (1, 3): "primer trimestre",
    (4, 6): "segundo trimestre",
    (7, 9): "tercer trimestre",
    (10, 12): "cuarto trimestre",
}

MONTH_NAMES = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril",
    5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
    9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"
}


# ==========================================
# FUNCIONES
# ==========================================

def sql_filter_to_natural(sql_filter: str) -> str:
    """
    Convierte una expresión SQL de filtro temporal a lenguaje natural.
    
    Ejemplos:
    - "EXTRACT(MONTH FROM fecha) >= 7 AND ... <= 12" → "segundo semestre (julio-diciembre)"
    - "EXTRACT(MONTH FROM fecha) >= 1 AND ... <= 4" → "primer cuatrimestre (enero-abril)"
    - "EXTRACT(YEAR FROM fecha) = 2024" → "año 2024"
    
    Args:
        sql_filter: Expresión SQL con filtro temporal
    
    Returns:
        Texto en lenguaje natural describiendo el filtro
    """
    # Buscar patrones de mes
    month_pattern = r'>= (\d+) AND.*<= (\d+)'
    match = re.search(month_pattern, sql_filter)
    
    if match and "MONTH" in sql_filter:
        start = int(match.group(1))
        end = int(match.group(2))
        
        name = MONTH_RANGE_NAMES.get((start, end))
        if name:
            return f"{name} ({MONTH_NAMES[start]}-{MONTH_NAMES[end]})"
        else:
            return f"meses {start}-{end} ({MONTH_NAMES.get(start, '?')}-{MONTH_NAMES.get(end, '?')})"
    
    # Buscar año
    year_pattern = r'YEAR.*= (\d{4})'
    year_match = re.search(year_pattern, sql_filter)
    if year_match:
        return f"año {year_match.group(1)}"
    
    # Si no reconocemos el patrón, devolver como está
    return sql_filter
