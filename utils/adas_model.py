"""
ADaS - Aggregate Data Structure Model

Implementación basada en los papers:
1. "A uniform model for ad-hoc and multidimensional queries" (245882.245887)
2. "Extracting Multidimensional Elements from Summary Texts" (978-3-319-67162-8_18)

Un ADaS se define como una 6-tupla:
<Phenomenon, SummaryType, AggregationType, ExplicitCategoryAttributes, ImplicitCategoryAttributes, SummaryValues>

Donde:
- Phenomenon: El fenómeno que se está analizando (ej: "hospitales", "población")
- SummaryType: Tipo de resumen (count, sum, average, etc.)
- AggregationType: Si es raw (microdatos) o aggregated (macrodatos)
- ExplicitCategoryAttributes: Dimensiones de clasificación (GROUP BY)
- ImplicitCategoryAttributes: Dimensiones de filtrado que aplican a TODO
- SummaryValues: Las medidas/métricas solicitadas

Semantic Correctness (del paper de Summarizability):
- Measure →^F Dimensions: Una medida M es summarizable por función F a través de dimensiones D
- Tipos de medidas: tally (COUNT), semi-tally, reckoning, snapshot, conversion_factor
- No todas las funciones son válidas para todas las medidas

======================
- dimension_type y measure_type ahora vienen directamente del catálogo (onboarding)
- Los catálogos deben incluir estos atributos en sus columnas
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal, Any
from enum import Enum


class MeasureType(str, Enum):
    """
    Tipos de medidas que determinan qué funciones de agregación son válidas.
    """
    TALLY = "tally"  # Conteo de eventos (COUNT siempre válido, SUM no)
    SEMI_TALLY = "semi-tally"  # Derivado de tally (COUNT, SUM válidos)
    RECKONING = "reckoning"  # Nivel actual (ni COUNT ni SUM válidos)
    SNAPSHOT = "snapshot"  # Estado en punto temporal (SUM no válido)
    CONVERSION_FACTOR = "conversion_factor"  # Factor de conversión (solo AVG)


class AggregationFunction(str, Enum):
    """Funciones de agregación estándar SQL."""
    COUNT = "COUNT"
    SUM = "SUM"
    AVG = "AVG"
    MAX = "MAX"
    MIN = "MIN"
    NONE = "NONE"  # Para datos crudos sin agregación


class DimensionType(str, Enum):
    """Tipos de dimensiones."""
    TEMPORAL = "temporal"  # Fecha, año, mes, etc.
    SPATIAL = "spatial"  # Geografía, ubicación
    CATEGORICAL = "categorical"  # Categorías (tipo, clasificación)
    NUMERIC = "numeric"  # Rangos numéricos


# Matriz de compatibilidad: Las funciones válidas para cada measure_type
SUMMARIZABILITY_MATRIX = {
    MeasureType.TALLY: [AggregationFunction.COUNT, AggregationFunction.AVG],
    MeasureType.SEMI_TALLY: [AggregationFunction.COUNT, AggregationFunction.SUM, AggregationFunction.AVG],
    MeasureType.RECKONING: [AggregationFunction.AVG, AggregationFunction.MAX, AggregationFunction.MIN],
    MeasureType.SNAPSHOT: [AggregationFunction.COUNT, AggregationFunction.AVG, AggregationFunction.MAX, AggregationFunction.MIN],
    MeasureType.CONVERSION_FACTOR: [AggregationFunction.AVG],
}


@dataclass
class CategoryAttribute:
    """
    Un atributo de categoría (dimensión) con sus instancias.
    Para clasificar resultados (GROUP BY) o filtrar filas (WHERE).
    
    Ejemplo:
    - attribute_name: "provincia"
    - source_catalog: "hospitales_cat"
    - instances: ["Alicante", "Valencia"] o None para todas
    - dimension_type: DimensionType.SPATIAL
    """
    attribute_name: str
    source_catalog: str
    instances: Optional[List[str]] = None  # None = todas las instancias
    dimension_type: DimensionType = DimensionType.CATEGORICAL
    
    def has_filter(self) -> bool:
        """Si el atributo tiene un filtro específico (instances no vacío)."""
        return self.instances is not None and len(self.instances) > 0


@dataclass
class SummaryAttribute:
    """
    Un atributo de resumen (medida).
    Es una columna numérica que aparece en el SELECT
    
    Ejemplo:
    - attribute_name: "num_camas"
    - source_catalog: "hospitales_cat"
    - aggregation_function: AggregationFunction.SUM
    - measure_type: MeasureType.SEMI_TALLY
    - alias: "total_camas"

    SELECT provincia, SUM(num_camas) as total_camas FROM ...
                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       Esto es un SummaryAttribute
    """
    attribute_name: str
    source_catalog: str
    aggregation_function: AggregationFunction = AggregationFunction.NONE
    measure_type: MeasureType = MeasureType.RECKONING
    alias: Optional[str] = None  # Alias para el SELECT (ej: "total_camas")
    
    def is_summarizable(self) -> bool:
        """Verifica si la función de agregación es compatible con el tipo de medida."""
        if self.aggregation_function == AggregationFunction.NONE:
            return True  # Datos crudos siempre válidos
        return self.aggregation_function in SUMMARIZABILITY_MATRIX.get(self.measure_type, [])


@dataclass
class ADaSIntent:
    """
    Estructura principal ADaS (Aggregate Data Structure).
    
    Captura la intención de consulta del usuario de forma estructurada
    siguiendo el modelo de 6-tupla.
    """
    # ─── Identificación ───────────────────────────────────────
    phenomenon: str  # El fenómeno analizado (ej: "distribución de hospitales")
    analysis_goal: str  # Descripción natural del objetivo
    
    # ─── Catálogos involucrados ───────────────────────────────
    catalogs_involved: List[str]  # IDs de catálogos necesarios
    
    # ─── Atributos de Categoría (Dimensiones) ─────────────────
    # Explícitos: Aparecen en GROUP BY (clasifican los resultados)
    explicit_categories: List[CategoryAttribute] = field(default_factory=list)
    
    # Implícitos: Aparecen en WHERE (filtran pero no clasifican)
    implicit_categories: List[CategoryAttribute] = field(default_factory=list)
    
    # ─── Atributos de Resumen (Medidas) ───────────────────────
    summary_attributes: List[SummaryAttribute] = field(default_factory=list)
    
    # ─── Tipo de agregación ───────────────────────────────────
    aggregation_type: Literal["raw", "aggregated", "cross_table"] = "raw"
    
    # ─── Limitadores ──────────────────────────────────────────
    limit: Optional[int] = None
    order_by: Optional[List[str]] = None
    
    # ─── Filtros Temporales Explícitos ────────────────────────
    # Captura expresiones como "month >= 7", "year = 2024", etc.
    temporal_filters: List[Dict[str, Any]] = field(default_factory=list) # Crea lista nueva cada vez
    
    # ─── Metadatos ────────────────────────────────────────────
    requires_join: bool = False
    summarizability_valid: bool = True
    validation_warnings: List[str] = field(default_factory=list)
    
    def validate_summarizability(self) -> List[str]:
        """
        Valida que todas las agregaciones sean semánticamente correctas.
        Retorna lista de warnings.
        """
        warnings = []
        for attr in self.summary_attributes:
            if not attr.is_summarizable():
                warnings.append(
                    f"[WARN] La función {attr.aggregation_function.value} puede no ser válida "
                    f"para '{attr.attribute_name}' (tipo: {attr.measure_type.value}). "
                    f"Funciones recomendadas: {[f.value for f in SUMMARIZABILITY_MATRIX.get(attr.measure_type, [])]}"
                )
        self.validation_warnings = warnings
        self.summarizability_valid = len(warnings) == 0
        return warnings
    
    def get_temporal_filters(self) -> List[CategoryAttribute]:
        """Retorna solo las categorías temporales (implícitas o explícitas)."""
        all_cats = self.explicit_categories + self.implicit_categories
        return [c for c in all_cats if c.dimension_type == DimensionType.TEMPORAL]
    
    def get_spatial_filters(self) -> List[CategoryAttribute]:
        """Retorna solo las categorías espaciales."""
        all_cats = self.explicit_categories + self.implicit_categories
        return [c for c in all_cats if c.dimension_type == DimensionType.SPATIAL]
    
    def to_log_string(self) -> str:
        """
        Retorna una representación formateada del intent para logging.
        
        Returns:
            String multi-línea con todos los datos del intent
        """
        lines = [
            "ADaSIntent:",
            f"   Fenomeno:         {self.phenomenon}",
            f"   Objetivo:         {self.analysis_goal}",
            f"   Catalogos:        {', '.join(self.catalogs_involved)}",
            f"   Tipo agregacion:  {self.aggregation_type}",
        ]
        
        # Categorías explícitas (GROUP BY)
        if self.explicit_categories:
            explicit_str = ", ".join([
                f"{c.attribute_name}({c.dimension_type.value})" 
                for c in self.explicit_categories
            ])
            lines.append(f"   GROUP BY: {explicit_str}")
        else:
            lines.append("   GROUP BY: (ninguno)")
        
        # Categorías implícitas (WHERE)
        if self.implicit_categories:
            implicit_parts = []
            for c in self.implicit_categories:
                if c.instances:
                    implicit_parts.append(f"{c.attribute_name} IN {c.instances}")
                else:
                    implicit_parts.append(f"{c.attribute_name}")
            lines.append(f"   WHERE: {', '.join(implicit_parts)}")
        else:
            lines.append("   WHERE: (sin filtros)")
        
        # Filtros temporales
        if self.temporal_filters:
            tf_parts = [f"{tf.get('column')}: {tf.get('filter')}" for tf in self.temporal_filters]
            lines.append(f"   Temporales: {', '.join(tf_parts)}")
        
        # Medidas (SELECT)
        if self.summary_attributes:
            measures_str = ", ".join([
                f"{a.aggregation_function.value}({a.attribute_name})" 
                if a.aggregation_function else a.attribute_name
                for a in self.summary_attributes
            ])
            lines.append(f"   SELECT: {measures_str}")
        else:
            lines.append("   SELECT: *")
        
        # Metadatos adicionales
        if self.requires_join:
            lines.append("   Requiere JOIN: Si")
        if self.limit:
            lines.append(f"   LIMIT: {self.limit}")
        if self.validation_warnings:
            lines.append(f"   Warnings: {len(self.validation_warnings)}")
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serializa el intent a diccionario para logging/persistencia."""
        return {
            "phenomenon": self.phenomenon,
            "analysis_goal": self.analysis_goal,
            "catalogs_involved": self.catalogs_involved,
            "explicit_categories": [
                {
                    "attribute": c.attribute_name,
                    "catalog": c.source_catalog,
                    "instances": c.instances,
                    "type": c.dimension_type.value
                } for c in self.explicit_categories
            ],
            "implicit_categories": [
                {
                    "attribute": c.attribute_name,
                    "catalog": c.source_catalog,
                    "instances": c.instances,
                    "type": c.dimension_type.value,
                    "temporal_filter": next(
                        (tf["filter"] for tf in self.temporal_filters 
                         if tf.get("column") == c.attribute_name),
                        None
                    )
                } for c in self.implicit_categories
            ],
            "summary_attributes": [
                {
                    "attribute": s.attribute_name,
                    "catalog": s.source_catalog,
                    "function": s.aggregation_function.value,
                    "measure_type": s.measure_type.value,
                    "alias": s.alias
                } for s in self.summary_attributes
            ],
            "aggregation_type": self.aggregation_type,
            "limit": self.limit,
            "requires_join": self.requires_join,
            "temporal_filters": self.temporal_filters,
            "summarizability_valid": self.summarizability_valid,
            "validation_warnings": self.validation_warnings
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_catalog: str = "unknown") -> "ADaSIntent":
        """
        Construye un ADaSIntent desde un diccionario (ej: respuesta JSON del LLM).
        
        Args:
            data: Diccionario con los campos del intent
            default_catalog: Catálogo por defecto si no se especifica
        """
        # Explicit categories
        explicit_cats = []
        for cat in data.get("explicit_categories", []):
            dim_type = DimensionType(cat.get("type", "categorical"))
            explicit_cats.append(CategoryAttribute(
                attribute_name=cat["attribute"],
                source_catalog=cat.get("catalog", default_catalog),
                instances=cat.get("instances"),
                dimension_type=dim_type
            ))
        
        # Implicit categories
        implicit_cats = []
        temporal_filters_raw = []
        
        for cat in data.get("implicit_categories", []):
            dim_type = DimensionType(cat.get("type", "categorical"))
            implicit_cats.append(CategoryAttribute(
                attribute_name=cat["attribute"],
                source_catalog=cat.get("catalog", default_catalog),
                instances=cat.get("instances"),
                dimension_type=dim_type
            ))
            # Capturar temporal_filter si existe
            if cat.get("temporal_filter"):
                temporal_filters_raw.append({
                    "column": cat["attribute"],
                    "catalog": cat.get("catalog", default_catalog),
                    "filter": cat["temporal_filter"]
                })
        
        # Summary attributes
        summary_attrs = []
        for attr in data.get("summary_attributes", []):
            func_str = attr.get("function", "NONE").upper()
            try:
                func = AggregationFunction(func_str)
            except ValueError:
                func = AggregationFunction.NONE
            
            # measure_type viene del catálogo (clasificado durante onboarding)
            measure_type_str = attr.get("measure_type", "reckoning")
            try:
                measure_type = MeasureType(measure_type_str)
            except ValueError:
                measure_type = MeasureType.RECKONING
            
            summary_attrs.append(SummaryAttribute(
                attribute_name=attr["attribute"],
                source_catalog=attr.get("catalog", default_catalog),
                aggregation_function=func,
                measure_type=measure_type,
                alias=attr.get("alias")
            ))
        
        # Determinar si requiere JOIN
        involved = data.get("catalogs_involved", [default_catalog])
        requires_join = len(set(involved)) > 1
        
        return cls(
            phenomenon=data.get("phenomenon", "Consulta de datos"),
            analysis_goal=data.get("analysis_goal", "Consulta no especificada"),
            catalogs_involved=involved,
            explicit_categories=explicit_cats,
            implicit_categories=implicit_cats,
            summary_attributes=summary_attrs,
            aggregation_type=data.get("aggregation_type", "raw"),
            limit=data.get("limit"),
            requires_join=requires_join,
            temporal_filters=temporal_filters_raw
        )
    
    @classmethod
    def default(cls, catalog_ids: List[str]) -> "ADaSIntent":
        """Retorna un intent por defecto cuando falla la extracción."""
        return cls(
            phenomenon="Datos",
            analysis_goal="Consulta no especificada",
            catalogs_involved=catalog_ids,
            aggregation_type="raw",
            requires_join=len(catalog_ids) > 1
        )



