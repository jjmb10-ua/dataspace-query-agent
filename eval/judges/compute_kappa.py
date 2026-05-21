"""Calcula el Cohen kappa entre anotaciones humanas y del juez LLM sobre el
corpus DCAT v2.

Entradas (ambas JSONL, una entrada por pareja (modelo, dataset)):

  * ``--human``  : el fichero de anotación humana producido al editar
    ``human_annotation_template.jsonl``.
  * ``--llm``    : el JSONL de salida del juez LLM. Mismo schema que el
    humano salvo los campos de texto predicho/esperado.

Ambos ficheros DEBEN contener el mismo conjunto de claves (modelo,
package_id). No se requiere orden; el script hace el join por clave.

Cada entrada tiene cuatro criterios binarios (tras colapsar "no" /
"no: <razón>" en una sola etiqueta):

    title.correct, title.concise, description.correct, description.concise

El espacio de etiquetas es {"yes", "no", "?"} (tres clases). El script
calcula un Cohen kappa por criterio sobre todas las filas. Se reporta
también un kappa "global" ponderado por prevalencia.

Uso::

    python -m eval.judges.compute_kappa \
        --human eval/results/dcat_v2_run/human_annotations.jsonl \
        --llm   eval/results/dcat_v2_run/judge_outputs.jsonl \
        --output eval/results/dcat_v2_run/kappa.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_CRITERIA = [
    ("title", "correct"),
    ("title", "concise"),
    ("description", "correct"),
    ("description", "concise"),
]


def _normalize_label(value: Any) -> str:
    """Colapsa 'no: <razón>' en 'no' y limpia espacios.

    Cualquier valor que no sea yes/no/? cae como '?' para que la métrica
    quede definida incluso con entradas mal formadas. Se registra cuántas
    hay.
    """
    if value is None:
        return "?"
    s = str(value).strip().lower()
    if s.startswith("no"):
        return "no"
    if s in {"yes", "y"}:
        return "yes"
    if s in {"no", "n"}:
        return "no"
    if s in {"?", "unknown", "unsure", ""}:
        return "?"
    return "?"  # fallback: mal formado → '?'


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _key(entry: Dict[str, Any]) -> Tuple[str, str]:
    return (entry.get("model", ""), entry.get("package_id", ""))


def _extract_labels(
    entries: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], Dict[Tuple[str, str], str]]:
    """Devuelve ``{(modelo, package): {(campo, criterio): etiqueta}}``."""
    out: Dict[Tuple[str, str], Dict[Tuple[str, str], str]] = {}
    for e in entries:
        labels: Dict[Tuple[str, str], str] = {}
        for field, criterion in _CRITERIA:
            value = (e.get(field) or {}).get(criterion)
            labels[(field, criterion)] = _normalize_label(value)
        out[_key(e)] = labels
    return out


def compute_kappa(
    human_path: Path,
    llm_path: Path,
) -> Dict[str, Any]:
    """Calcula el kappa por criterio y algunas estadísticas resumen."""
    from sklearn.metrics import cohen_kappa_score

    human_entries = _load_jsonl(human_path)
    llm_entries = _load_jsonl(llm_path)
    human_labels = _extract_labels(human_entries)
    llm_labels = _extract_labels(llm_entries)

    common_keys = sorted(set(human_labels) & set(llm_labels))
    missing_in_llm = sorted(set(human_labels) - set(llm_labels))
    missing_in_human = sorted(set(llm_labels) - set(human_labels))

    per_criterion: Dict[str, Dict[str, Any]] = {}
    flat_human: List[str] = []
    flat_llm: List[str] = []

    for field, criterion in _CRITERIA:
        h_seq = [human_labels[k][(field, criterion)] for k in common_keys]
        l_seq = [llm_labels[k][(field, criterion)] for k in common_keys]
        kappa = cohen_kappa_score(h_seq, l_seq, labels=["yes", "no", "?"])
        agreement = sum(1 for a, b in zip(h_seq, l_seq) if a == b) / len(h_seq) if h_seq else 0.0
        # Desglose por clase de los desacuerdos
        breakdown: Dict[str, int] = defaultdict(int)
        for a, b in zip(h_seq, l_seq):
            breakdown[f"{a}->{b}"] += 1
        per_criterion[f"{field}.{criterion}"] = {
            "kappa": round(float(kappa), 4),
            "raw_agreement": round(agreement, 4),
            "n": len(h_seq),
            "transitions": dict(breakdown),
        }
        flat_human.extend(h_seq)
        flat_llm.extend(l_seq)

    overall_kappa = (
        cohen_kappa_score(flat_human, flat_llm, labels=["yes", "no", "?"])
        if flat_human else 0.0
    )

    return {
        "overall_kappa": round(float(overall_kappa), 4),
        "n_pairs_compared": len(common_keys),
        "n_missing_in_llm": len(missing_in_llm),
        "n_missing_in_human": len(missing_in_human),
        "missing_in_llm": missing_in_llm,
        "missing_in_human": missing_in_human,
        "per_criterion": per_criterion,
        "interpretation": (
            ">0.80 almost perfect; 0.61-0.80 substantial; 0.41-0.60 moderate; "
            "0.21-0.40 fair; <=0.20 slight (Landis & Koch 1977)."
        ),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cohen's kappa human vs LLM-judge")
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--llm", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result = compute_kappa(args.human, args.llm)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print(f"[kappa] -> {args.output}")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
