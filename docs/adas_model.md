# ADaS Model (`utils/adas_model.py`)

Implementación de la 6-tupla ADaS (Aggregate Data Structure) basada en los papers de Lenz & Shoshani sobre consultas multidimensionales.

## Enumeraciones

### `MeasureType`
Determina qué funciones de agregación son semánticamente válidas para una columna numérica.

| Valor | Significado | Funciones válidas |
|---|---|---|
| `tally` | Conteo de eventos | COUNT, AVG |
| `semi-tally` | Derivado de conteo | COUNT, SUM, AVG |
| `reckoning` | Nivel actual | AVG, MAX, MIN |
| `snapshot` | Estado en punto temporal | COUNT, AVG, MAX, MIN |
| `conversion_factor` | Factor de conversión | AVG |

### `AggregationFunction`
`COUNT`, `SUM`, `AVG`, `MAX`, `MIN`, `NONE`

### `DimensionType`
`temporal`, `spatial`, `categorical`, `numeric`

---

## `SUMMARIZABILITY_MATRIX`

Diccionario `MeasureType → List[AggregationFunction]` que codifica la matriz de compatibilidad semántica.

---

## `CategoryAttribute`

Representa una dimensión (columna de clasificación o filtrado).

```python
@dataclass
class CategoryAttribute:
    attribute_name: str
    source_catalog: str
    instances: Optional[List[str]]  # None = todas las instancias
    dimension_type: DimensionType   # default: CATEGORICAL
```

- `instances` no vacío → genera cláusula `WHERE ... IN [...]`
- Sin `instances` → genera `GROUP BY` (si es `explicit_categories`)

---

## `SummaryAttribute`

Representa una medida (columna numérica con función de agregación).

```python
@dataclass
class SummaryAttribute:
    attribute_name: str
    source_catalog: str
    aggregation_function: AggregationFunction  # default: NONE
    measure_type: MeasureType                  # default: RECKONING
    alias: Optional[str]
```

`is_summarizable()` comprueba que `aggregation_function` esté en `SUMMARIZABILITY_MATRIX[measure_type]`.

---

## `ADaSIntent`

Estructura principal que captura la intención de consulta del usuario.

```python
@dataclass
class ADaSIntent:
    # Identificación
    phenomenon: str           # Fenómeno analizado, ej. "consumo de agua"
    analysis_goal: str        # Descripción natural del objetivo

    # Catálogos
    catalogs_involved: List[str]  # IDs de catálogos necesarios

    # Dimensiones → GROUP BY
    explicit_categories: List[CategoryAttribute]

    # Filtros → WHERE
    implicit_categories: List[CategoryAttribute]

    # Medidas → SELECT
    summary_attributes: List[SummaryAttribute]

    # Tipo de consulta
    aggregation_type: Literal["raw", "aggregated", "cross_table"]  # default: "raw"

    # Limitadores opcionales
    limit: Optional[int]
    order_by: Optional[List[str]]

    # Filtros temporales explícitos (ej. "year >= 2024")
    temporal_filters: List[Dict[str, Any]]

    # Metadatos calculados
    requires_join: bool
    summarizability_valid: bool
    validation_warnings: List[str]
```

### Métodos principales

| Método | Descripción |
|---|---|
| `validate_summarizability()` | Comprueba compatibilidad MeasureType/AggregationFunction en cada SummaryAttribute |
| `get_temporal_filters()` | Devuelve CategoryAttributes con `DimensionType.TEMPORAL` |
| `get_spatial_filters()` | Devuelve CategoryAttributes con `DimensionType.SPATIAL` |
| `to_log_string()` | Representación legible para logging (GROUP BY, WHERE, SELECT) |
| `to_dict()` | Serialización a diccionario |
| `from_dict(data, default_catalog)` | Construye ADaSIntent desde respuesta JSON del LLM |
| `default(catalog_ids)` | Intent vacío para cuando falla la extracción |

### Flujo SQL que representa

```
SELECT  [summary_attributes con su aggregation_function]
FROM    [catalogs_involved]
WHERE   [implicit_categories con instances] AND [temporal_filters]
GROUP BY [explicit_categories]
LIMIT   [limit]
ORDER BY [order_by]
```
