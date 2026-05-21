"""Comparador de intent ADaS.

Dado un ``ADaSIntent`` *gold* y otro *predicho*, calcula precision /
recall / F1 sobre conjuntos para cada campo de lista (explicit_categories,
implicit_categories, summary_attributes), exact-match para los campos
escalares y una puntuación macro-F1 combinada que resume cuán bien
capturó el LLM la intención del usuario.

Se hace match deliberadamente sobre nombres de atributo **normalizados**
(minúsculas, sin acentos, espacios colapsados) porque las cabeceras de
columna de los catálogos de este proyecto llevan diacríticos y ruido de
capitalización que es irrelevante para el intent semántico (``"Distrito"``
vs ``"distrito"``).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from utils.adas_model import (
    ADaSIntent,
    AggregationFunction,
    CategoryAttribute,
    DimensionType,
    SummaryAttribute,
)


# ─── Normalización ─────────────────────────────────────────────────────────────


def _normalize(text: Any) -> str:
    """Pasa a minúsculas, quita acentos y colapsa espacios internos."""
    if text is None:
        return ""
    # NFKD descompone "á" en "a" + acento combinante, que después se descarta.
    decomposed = unicodedata.normalize("NFKD", str(text))
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(no_accents.lower().split())


def _coerce_string_list(value: Any) -> List[str]:
    """Convierte ``value`` en una lista de cadenas sin iterar una cadena suelta.

    Si el LLM devuelve un identificador de catálogo como cadena en lugar de
    como lista (``"dataset-abc"`` en vez de ``["dataset-abc"]``), iterarlo
    en una comprensión de conjunto produciría un conjunto de caracteres
    en vez del identificador completo. Esta función normaliza la entrada
    a una lista de cadenas antes de cualquier paso posterior del juez.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            if item is None:
                continue
            out.append(str(item))
        return out
    # Cualquier otro tipo (dict, número…) se trata como un único token; es
    # defensivo — el schema nunca debería producir estas formas — pero se
    # prefiere degradar a estallar dentro del bucle del bench.
    return [str(value)]


def _resolve_catalog(raw: Any) -> str:
    """Resuelve ``raw`` a una clave de catálogo canónica.

    Como el slug es canónico (declarado como ``dspace:slug`` en cada
    catálogo JSON-LD y emitido directamente por el LLM bajo la restricción
    de gramática), tanto la predicción como el gold hablan en slugs y
    basta con una normalización de caso y acentos.
    """
    if raw is None:
        return ""
    return _normalize(raw)


# ─── Claves de campo ──────────────────────────────────────────────────────────


def _category_key(c: CategoryAttribute) -> Tuple[str, str]:
    return (_normalize(c.attribute_name), c.dimension_type.value)


def _summary_key(s: SummaryAttribute) -> Tuple[str, str]:
    func = (
        s.aggregation_function.value
        if isinstance(s.aggregation_function, AggregationFunction)
        else str(s.aggregation_function)
    )
    return (_normalize(s.attribute_name), func)


def _prf1(pred: Set[Any], gold: Set[Any]) -> Dict[str, float]:
    """Calcula precision / recall / F1 entre dos conjuntos."""
    if not pred and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ─── API pública ──────────────────────────────────────────────────────────────


@dataclass
class ADaSDiff:
    """Contenedor con métricas por campo y un resumen macro-F1."""

    explicit: Dict[str, float]
    implicit: Dict[str, float]
    summary: Dict[str, float]
    catalogs: Dict[str, float]
    aggregation_type_match: bool
    requires_join_match: bool
    macro_f1: float
    field_keys: Dict[str, Dict[str, List[Tuple[str, ...]]]]  # missing / extra por campo

    def to_dict(self) -> Dict[str, Any]:
        return {
            "explicit_categories": self.explicit,
            "implicit_categories": self.implicit,
            "summary_attributes": self.summary,
            "catalogs_involved": self.catalogs,
            "aggregation_type_match": self.aggregation_type_match,
            "requires_join_match": self.requires_join_match,
            "macro_f1": round(self.macro_f1, 4),
            # Serialización de diagnósticos: las claves de tipo tupla
            # (category/summary) se desempaquetan en listas para que el
            # JSON sea legible; las claves de tipo string (catalogs_involved)
            # se conservan tal cual. Sin esta protección,
            # ``list("dataset-1b73708e")`` iteraría la cadena y produciría
            # una lista por carácter en la salida JSON.
            "diagnostics": {
                k: {
                    "missing": [list(x) if not isinstance(x, str) else x
                                for x in v["missing"]],
                    "extra":   [list(x) if not isinstance(x, str) else x
                                for x in v["extra"]],
                }
                for k, v in self.field_keys.items()
            },
        }


def diff_adas(
    predicted: ADaSIntent,
    gold: ADaSIntent,
) -> ADaSDiff:
    """Compara dos objetos ADaSIntent y devuelve métricas por campo."""

    pred_explicit = {_category_key(c) for c in predicted.explicit_categories}
    gold_explicit = {_category_key(c) for c in gold.explicit_categories}
    explicit = _prf1(pred_explicit, gold_explicit)

    pred_implicit = {_category_key(c) for c in predicted.implicit_categories}
    gold_implicit = {_category_key(c) for c in gold.implicit_categories}
    implicit = _prf1(pred_implicit, gold_implicit)

    pred_summary = {_summary_key(s) for s in predicted.summary_attributes}
    gold_summary = {_summary_key(s) for s in gold.summary_attributes}
    summary = _prf1(pred_summary, gold_summary)

    # Catálogos: se coercen ambos lados a listas primero (para que una
    # cadena suelta nunca explote en un conjunto por carácter). Ambos
    # lados hablan en slugs ya que ``dspace:slug`` es canónico, por lo
    # que basta una normalización de acentos+caso para comparar.
    pred_catalogs = {
        _resolve_catalog(c)
        for c in _coerce_string_list(predicted.catalogs_involved)
    }
    pred_catalogs.discard("")
    gold_catalogs = {
        _resolve_catalog(c)
        for c in _coerce_string_list(gold.catalogs_involved)
    }
    gold_catalogs.discard("")
    catalogs = _prf1(pred_catalogs, gold_catalogs)

    macro_f1 = (
        explicit["f1"] + implicit["f1"] + summary["f1"] + catalogs["f1"]
    ) / 4

    aggregation_type_match = (
        str(predicted.aggregation_type).lower()
        == str(gold.aggregation_type).lower()
    )
    requires_join_match = bool(predicted.requires_join) == bool(gold.requires_join)

    diagnostics = {
        "explicit_categories": {
            "missing": sorted(gold_explicit - pred_explicit),
            "extra": sorted(pred_explicit - gold_explicit),
        },
        "implicit_categories": {
            "missing": sorted(gold_implicit - pred_implicit),
            "extra": sorted(pred_implicit - gold_implicit),
        },
        "summary_attributes": {
            "missing": sorted(gold_summary - pred_summary),
            "extra": sorted(pred_summary - gold_summary),
        },
        "catalogs_involved": {
            "missing": sorted(gold_catalogs - pred_catalogs),
            "extra": sorted(pred_catalogs - gold_catalogs),
        },
    }

    return ADaSDiff(
        explicit=explicit,
        implicit=implicit,
        summary=summary,
        catalogs=catalogs,
        aggregation_type_match=aggregation_type_match,
        requires_join_match=requires_join_match,
        macro_f1=macro_f1,
        field_keys=diagnostics,
    )


def diff_adas_dicts(
    predicted: Dict[str, Any],
    gold: Dict[str, Any],
) -> ADaSDiff:
    """Wrapper de conveniencia que construye los intents desde dicts primero."""
    pred_intent = ADaSIntent.from_dict(predicted)
    gold_intent = ADaSIntent.from_dict(gold)
    return diff_adas(pred_intent, gold_intent)
