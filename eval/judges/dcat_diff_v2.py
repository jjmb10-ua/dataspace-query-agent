"""Juez de diff DCAT v2 — similitud semántica vía BERTScore.

Sustituye al Jaccard sobre token-set sobre ``title`` y ``description``,
que penalizaba expresiones semánticamente equivalentes ("Madrid Kiosks
Dataset" vs "Kioscos de Madrid: ubicaciones y datos" → Jaccard ≈ 0 pese
a significar lo mismo). La corrección, aconsejada por los tutores, es
pasar a BERTScore: similitud coseno entre embeddings contextuales de
las cadenas predicha y gold, promediada sobre tokens.

Este juez mantiene los dos indicadores objetivos basados en conjuntos
del juez previo (``field_f1`` sobre nombres de columna, ``type_accuracy``
sobre columnas emparejadas) y sustituye los dos indicadores de texto por
BERTScore F1:

    title_bertscore_f1
    description_bertscore_f1
    field_match.f1               (sin cambios)
    type_accuracy                (sin cambios)

El macro es la media de los cuatro. Las dimensiones cualitativas
("correct", "concise") de título y descripción NO son alcance de este
juez — las producen el juez LLM (ver prompt_dcat_judge.md) y la
anotación humana manual, y se agregan posteriormente en §8.3 de la
memoria.

El backend de BERTScore es ``xlm-roberta-large`` (multilingüe, ~560M
parámetros), que maneja español, catalán e inglés sin sobrecarga de
cambio de idioma. El modelo se descarga en la primera ejecución a la
cache de HuggingFace y se reutiliza en cada comparación.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


# ─── BERTScore perezoso (import pesado, se difiere a la primera llamada) ─────


_BERT_MODEL = "xlm-roberta-large"
_bert_scorer = None


def _get_bertscorer():
    """Devuelve una instancia cacheada de BERTScorer.

    Importar ``bert_score`` arrastra torch + transformers y descarga el
    modelo en la primera llamada. Se difiere todo eso a la primera petición
    de métrica para que una ejecución que excluya 8.3 no pague el coste.
    """
    global _bert_scorer
    if _bert_scorer is None:
        from bert_score import BERTScorer
        _bert_scorer = BERTScorer(
            model_type=_BERT_MODEL,
            num_layers=17,         # Recomendado para xlm-roberta-large por los autores de bert_score.
            lang=None,             # Multilingüe: no se asume un único idioma.
            rescale_with_baseline=False,
            device="cpu",          # La GTX 1650 con 4GB VRAM ya está ocupada con Ollama.
        )
    return _bert_scorer


def bertscore_pair(predicted: str, gold: str) -> Dict[str, float]:
    """Devuelve BERTScores P/R/F1 para una pareja de cadenas.

    Tratamiento de cadenas vacías:
      * Si ambas están vacías → match trivial (1.0).
      * Si solo una está vacía → 0.0 (sin señal).
    """
    pred = (predicted or "").strip()
    g = (gold or "").strip()
    if not pred and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not g:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    scorer = _get_bertscorer()
    # bert_score devuelve (P, R, F1) como torch.Tensor de forma (1,).
    p, r, f = scorer.score([pred], [g])
    return {
        "precision": round(float(p.item()), 4),
        "recall": round(float(r.item()), 4),
        "f1": round(float(f.item()), 4),
    }


# ─── Helpers de normalización de identificadores ─────────────────────────────


_WS_RE = re.compile(r"\s+")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _normalize_id(text: Optional[str]) -> str:
    """Minúsculas + sin acentos + espacios colapsados. Usado para nombres de FIELD."""
    if not text:
        return ""
    return _WS_RE.sub(" ", _strip_accents(str(text)).strip().lower())


def _set_f1(pred: Set[str], gold: Set[str]) -> Dict[str, float]:
    if not pred and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


# ─── Vista de la predicción (desde el DataspaceCatalog JSON-LD) ──────────────


@dataclass
class PredictedView:
    title: str = ""
    description: str = ""
    fields: List[Dict[str, str]] = field(default_factory=list)
    license: str = ""
    publisher_id: str = ""
    format: str = ""
    issued: str = ""
    modified: str = ""


def unpack_predicted(predicted: Dict[str, Any]) -> PredictedView:
    view = PredictedView()
    view.title = str(predicted.get("dct:title", "") or "")
    view.description = str(predicted.get("dct:description", "") or "")
    view.license = str(predicted.get("dct:license", "") or "")
    view.publisher_id = str(predicted.get("dspace:participantId", "") or "")
    view.issued = str(predicted.get("dct:issued", "") or "")
    view.modified = str(predicted.get("dct:modified", "") or "")

    distributions = predicted.get("dcat:distribution", []) or []
    if distributions:
        first = distributions[0]
        fmt = first.get("dct:format", {})
        view.format = fmt.get("@id", "") if isinstance(fmt, dict) else str(fmt)
        data_dict = first.get("cbm:hasDataDictionary", {}) or {}
        for f in data_dict.get("cbm:hasField", []) or []:
            view.fields.append({
                "name": str(f.get("schema:name", "")),
                "datatype": str(f.get("cbm:datatype", "")),
            })
    return view


# ─── Diff ────────────────────────────────────────────────────────────────────


@dataclass
class DCATDiffV2:
    """Diff de cuatro indicadores: BERTScore × 2 (title, desc) + field_f1 + type_acc."""

    title_bertscore: Dict[str, float]
    description_bertscore: Dict[str, float]
    field_match: Dict[str, float]
    type_accuracy: float
    macro_score: float

    diagnostics: Dict[str, Any] = field(default_factory=dict)
    coverage: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title_bertscore": self.title_bertscore,
            "description_bertscore": self.description_bertscore,
            "field_match": self.field_match,
            "type_accuracy": round(self.type_accuracy, 4),
            "macro_score": round(self.macro_score, 4),
            "diagnostics": self.diagnostics,
            "coverage": self.coverage,
        }


def diff_dcat(
    predicted: Dict[str, Any],
    expected: Dict[str, Any],
) -> DCATDiffV2:
    """Calcula el diff semántico de cuatro indicadores.

    La firma replica la del juez previo para que los llamadores puedan
    intercambiar implementaciones.
    """
    pred = unpack_predicted(predicted)

    expected_title = expected.get("title", "") or ""
    expected_description = expected.get("description", "") or ""
    expected_fields: List[Dict[str, str]] = expected.get("fields", []) or []

    # ── Texto vía BERTScore (semántico, multilingüe) ────────────────────────
    title_bs = bertscore_pair(pred.title, expected_title)
    desc_bs = bertscore_pair(pred.description, expected_description)

    # ── F1 de nombres de campo (objetivo) ───────────────────────────────────
    pred_field_names = {_normalize_id(f["name"]) for f in pred.fields if f["name"]}
    gold_field_lookup = {_normalize_id(f["name"]): f["datatype"] for f in expected_fields if f.get("name")}
    gold_field_names = set(gold_field_lookup.keys())
    field_match = _set_f1(pred_field_names, gold_field_names)

    # ── Accuracy de tipo sobre columnas emparejadas (objetivo) ──────────────
    type_correct = 0
    type_total = 0
    type_mismatches: List[Dict[str, str]] = []
    for f in pred.fields:
        n = _normalize_id(f["name"])
        if n not in gold_field_names:
            continue
        type_total += 1
        golden_type = gold_field_lookup[n]
        if f["datatype"] == golden_type:
            type_correct += 1
        else:
            type_mismatches.append({
                "column": f["name"],
                "predicted": f["datatype"],
                "expected": golden_type,
            })
    type_accuracy = type_correct / type_total if type_total > 0 else 0.0

    # ── Macro: media de los cuatro ───────────────────────────────────────────
    macro_score = (
        title_bs["f1"]
        + desc_bs["f1"]
        + field_match["f1"]
        + type_accuracy
    ) / 4

    diagnostics = {
        "expected_title": expected_title,
        "predicted_title": pred.title,
        "expected_description": expected_description[:200],
        "predicted_description": pred.description[:200],
        "fields_missing": sorted(gold_field_names - pred_field_names),
        "fields_extra": sorted(pred_field_names - gold_field_names),
        "type_mismatches": type_mismatches,
    }

    coverage = {
        "license_filled": bool(pred.license),
        "publisher_filled": bool(pred.publisher_id),
        "format_filled": bool(pred.format),
        "issued_filled": bool(pred.issued),
        "modified_filled": bool(pred.modified),
    }

    return DCATDiffV2(
        title_bertscore=title_bs,
        description_bertscore=desc_bs,
        field_match=field_match,
        type_accuracy=type_accuracy,
        macro_score=macro_score,
        diagnostics=diagnostics,
        coverage=coverage,
    )
