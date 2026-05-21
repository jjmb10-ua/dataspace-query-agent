"""Schemas Pydantic para structured output del LLM.

Estos son schemas de *wire format* — lo que se le pide al LLM que devuelva —
no modelos de dominio. Reproducen las formas JSON que los prompts libres
solicitaban, pero con tipos explícitos y enums ``Literal`` para forzar al
modelo a emitir un dict parseable y validado en lugar de texto libre.

Por qué un fichero aparte
-------------------------
Los modelos de dominio viven en ``utils/adas_model.py`` (``ADaSIntent``,
``CategoryAttribute``, ``SummaryAttribute``) y son deliberadamente permisivos:
aceptan formas heredadas, rellenan valores por defecto y toleran campos
ausentes. Los schemas *wire* de aquí son estrictos: rechazan un string
donde se espera un dict y rechazan un valor de enum desconocido. Una vez
que el LLM produce un ``ADaSIntentLLM`` válido se mapea a ``ADaSIntent``
mediante ``to_adas_intent`` para que el resto del sistema siga funcionando
con los tipos de dominio existentes.

Por qué ``method="json_schema"``
--------------------------------
``ChatOllama.with_structured_output(schema, method="json_schema")`` compila
el schema Pydantic a un JSON Schema y lo pasa a Ollama como restricción de
gramática en tiempo de decodificación. El modelo solo puede emitir tokens
que mantengan la salida como instancia válida del schema. Esto funciona en
cualquier modelo Ollama tenga o no tool-calling nativo (funciona en
gemma4:e2b, que no lo tiene). Además subsume a ``format="json"``: no hace
falta limpiar markdown fences a posteriori porque la gramática los impide.
"""
from __future__ import annotations

from typing import List, Literal, Optional, Type

from pydantic import BaseModel, Field, create_model

from utils.adas_model import (
    ADaSIntent,
    AggregationFunction,
    CategoryAttribute,
    DimensionType,
    SummaryAttribute,
)


# ─── Extracción de intent ADaS ─────────────────────────────────────────────────


class CategoryAttrLLM(BaseModel):
    """Un atributo dimensión, ya sea en posición GROUP BY o WHERE."""

    attribute: str = Field(description="Nombre de la columna tal y como aparece en el catálogo.")
    catalog: str = Field(description="catalog_id donde vive esta columna.")
    type: Literal["temporal", "spatial", "categorical", "numeric"] = "categorical"
    instances: Optional[List[str]] = Field(
        default=None,
        description="Valores específicos por los que filtrar. None significa 'todas las instancias'.",
    )
    temporal_filter: Optional[str] = Field(
        default=None,
        description="Expresión libre como 'month >= 7' para filtrado por fecha.",
    )


class SummaryAttrLLM(BaseModel):
    """Un atributo medida que aparece en el SELECT con una agregación."""

    attribute: str = Field(description="Nombre de la columna tal y como aparece en el catálogo.")
    catalog: str = Field(description="catalog_id donde vive esta columna.")
    function: Literal["COUNT", "SUM", "AVG", "MAX", "MIN", "NONE"] = "NONE"
    alias: Optional[str] = None


class ADaSIntentLLM(BaseModel):
    """Intent ADaS en formato wire. Se mapea a ``utils.adas_model.ADaSIntent``."""

    phenomenon: str
    analysis_goal: str
    catalogs_involved: List[str]
    explicit_categories: List[CategoryAttrLLM] = Field(default_factory=list)
    implicit_categories: List[CategoryAttrLLM] = Field(default_factory=list)
    summary_attributes: List[SummaryAttrLLM] = Field(default_factory=list)
    aggregation_type: Literal["raw", "aggregated", "cross_table"] = "raw"
    requires_join: bool = False
    limit: Optional[int] = None

    def to_adas_intent(self, default_catalog: str = "unknown") -> ADaSIntent:
        """Convierte este schema wire-format al ``ADaSIntent`` de dominio del proyecto.

        Refleja ``ADaSIntent.from_dict`` pero trabaja sobre instancias Pydantic
        fuertemente tipadas en vez de acceso ``dict.get`` — queda descartado
        el fallo string-donde-se-espera-dict.
        """
        explicit_cats = [
            CategoryAttribute(
                attribute_name=c.attribute,
                source_catalog=c.catalog or default_catalog,
                instances=c.instances,
                dimension_type=DimensionType(c.type),
            )
            for c in self.explicit_categories
        ]

        implicit_cats: List[CategoryAttribute] = []
        temporal_filters_raw: List[dict] = []
        for c in self.implicit_categories:
            implicit_cats.append(
                CategoryAttribute(
                    attribute_name=c.attribute,
                    source_catalog=c.catalog or default_catalog,
                    instances=c.instances,
                    dimension_type=DimensionType(c.type),
                )
            )
            if c.temporal_filter:
                temporal_filters_raw.append({
                    "column": c.attribute,
                    "catalog": c.catalog or default_catalog,
                    "filter": c.temporal_filter,
                })

        summary_attrs = [
            SummaryAttribute(
                attribute_name=s.attribute,
                source_catalog=s.catalog or default_catalog,
                aggregation_function=AggregationFunction(s.function),
                alias=s.alias,
            )
            for s in self.summary_attributes
        ]

        # requires_join se recalcula a partir de catalogs_involved para
        # mantener el invariante de ADaSIntent (multi-catálogo ⇒ join). El
        # flag propio del LLM se usa solo como pista.
        catalogs = self.catalogs_involved or [default_catalog]
        requires_join = len(set(catalogs)) > 1

        return ADaSIntent(
            phenomenon=self.phenomenon,
            analysis_goal=self.analysis_goal,
            catalogs_involved=catalogs,
            explicit_categories=explicit_cats,
            implicit_categories=implicit_cats,
            summary_attributes=summary_attrs,
            aggregation_type=self.aggregation_type,
            limit=self.limit,
            requires_join=requires_join,
            temporal_filters=temporal_filters_raw,
        )


# ─── Factory de schema dinámico (restringido por catalog-id) ─────────────────


def build_adas_intent_schema(
    allowed_catalog_ids: List[str],
) -> Type[ADaSIntentLLM]:
    """Devuelve una subclase de ``ADaSIntentLLM`` cuyos campos ``catalog`` /
    ``catalogs_involved`` están restringidos a ``allowed_catalog_ids``.

    La restricción se expresa vía ``Literal[*ids]`` para que viaje hasta
    el JSON Schema que Ollama usa como gramática de decodificación. Con
    esto el LLM ya no puede emitir identificadores de catálogo alucinados
    (``dataset-sewage-treatment-plants``, ``Madrid-Kiosk``, …): la
    gramática rechaza cualquier string fuera de la lista provista a nivel
    de token.

    Devolver el ``ADaSIntentLLM`` sin restringir cuando ``allowed_catalog_ids``
    está vacío mantiene la compatibilidad con rutas de código que llaman
    al extractor sin una lista de catálogos.
    """
    if not allowed_catalog_ids:
        return ADaSIntentLLM

    # Deduplicar preservando orden; ``Literal`` acepta cualquier argumento
    # hashable pero los duplicados lanzan en runtime en algunas versiones
    # 3.x. La tupla también se usa para hashear la cache key.
    seen: set[str] = set()
    ordered = []
    for cid in allowed_catalog_ids:
        if cid and cid not in seen:
            ordered.append(cid)
            seen.add(cid)
    if not ordered:
        return ADaSIntentLLM

    # ``Literal[*ordered]`` es el unpacking estilo PEP-646 introducido en
    # Python 3.11. El Python del proyecto es 3.13, así que es seguro; la
    # forma ``Literal.__getitem__(tuple(ordered))`` también funciona pero
    # es menos legible.
    catalog_literal = Literal[*ordered]  # type: ignore[valid-type]

    # Sufijo estable para que llamadas repetidas con la misma lista de IDs
    # reutilicen el mismo nombre de modelo (ayuda en cachés que indexan
    # por ``__name__``).
    suffix = f"_{abs(hash(tuple(ordered))) & 0xFFFFFFFF:08x}"

    constrained_category_attr = create_model(
        f"CategoryAttrLLM{suffix}",
        __base__=CategoryAttrLLM,
        catalog=(
            catalog_literal,
            Field(description="Slug del catálogo donde vive esta columna."),
        ),
    )
    constrained_summary_attr = create_model(
        f"SummaryAttrLLM{suffix}",
        __base__=SummaryAttrLLM,
        catalog=(
            catalog_literal,
            Field(description="Slug del catálogo donde vive esta columna."),
        ),
    )
    constrained_intent = create_model(
        f"ADaSIntentLLM{suffix}",
        __base__=ADaSIntentLLM,
        catalogs_involved=(
            List[catalog_literal],  # type: ignore[valid-type]
            Field(
                description=(
                    "Slugs de catálogo necesarios para responder a la consulta. "
                    "Debe ser un subconjunto no vacío de los slugs mostrados "
                    "en los bloques CATÁLOGO."
                ),
            ),
        ),
        explicit_categories=(
            List[constrained_category_attr],
            Field(default_factory=list),
        ),
        implicit_categories=(
            List[constrained_category_attr],
            Field(default_factory=list),
        ),
        summary_attributes=(
            List[constrained_summary_attr],
            Field(default_factory=list),
        ),
    )
    return constrained_intent


# ─── Planificación SQL ─────────────────────────────────────────────────────────


class SQLPlan(BaseModel):
    """Plan SQL mínimo: solo la query. Usado por los planificadores SQL del bench.

    El planificador de producción en ``table_qa_agent.create_node_plan_query``
    pide campos adicionales (catalogs_used, joins, explanation…). Ese punto
    de llamada *no* se ha migrado en esta pasada — mantener el schema
    ajustado aquí evita penalizar a los modelos pequeños con un schema de
    9 campos cuando solo se necesita ``sql`` para el juez basado en
    diferencia de AST.
    """

    sql: str = Field(description="Una sola query SQL completa, sin markdown fences.")
