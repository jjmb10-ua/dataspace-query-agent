"""Benchmark 8.1 — Inferencia de tipo de columna.

Este benchmark se centra en ``utils.type_inference.infer_column_type`` de
forma aislada, *no* en el catalog agent completo. El detector es
determinista y agnóstico al modelo, así que cualquier cambio futuro de LLM
deja estos resultados intactos. Es por tanto el baseline más limpio para
anclar el resto del capítulo.

El corpus ``eval/corpora/types_truth.json`` está sesgado hacia casos
límite de detección temporal en locale español (T1 2024, 2024Q1, año como
entero, mes como entero en [1,12]) porque ahí es donde el sistema amplía
la literatura (Sherlock, van den Burg, Sato) más allá del comportamiento
out-of-the-box de pandas / dateutil.

Métricas reportadas:
  * Accuracy global.
  * Accuracy por tipo (precision / recall / F1 sobre ColumnType).
  * Matriz de confusión esperado -> real.
  * Cobertura de las reglas de desambiguación que se disparan (nombre
    temporal + rango entero), vía la cadena temporal_hint devuelta por el
    detector.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

# Permite ejecución directa como script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.catalog import ColumnType
from utils.type_inference import infer_column_type

_DEFAULT_CORPUS_PATH = _PROJECT_ROOT / "eval" / "corpora" / "types_truth.json"


# ─── Carga del corpus ──────────────────────────────────────────────────────────


def load_corpus(corpus_path: Path = _DEFAULT_CORPUS_PATH) -> List[Dict[str, Any]]:
    """Lee el corpus de ground-truth y devuelve el array ``columns``."""
    with open(corpus_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["columns"]


# ─── Inferencia por columna ────────────────────────────────────────────────────


def _series_from_case(case: Dict[str, Any]) -> pd.Series:
    """Construye una Series de pandas para el detector imitando ``pd.read_csv``.

    ``pd.read_csv`` aplica inferencia de tipos automática: las columnas
    netamente numéricas se convierten a int64 / float64 y el resto se queda
    como object. El detector toma después rutas de código distintas según
    el dtype resultante, así que un bench fiel debe reproducir esa
    autocoerción. Override por caso: si la entrada del corpus marca
    ``"keep_as_object": true`` (p.ej. codigo_postal donde se QUIERE
    preservar los ceros a la izquierda) la coerción se suprime.
    """
    raw = case.get("sample_values", [])
    series = pd.Series(raw, name=case["column_name"], dtype=object)
    if case.get("keep_as_object", False):
        return series
    try:
        numeric = pd.to_numeric(series, errors="raise")
        numeric.name = case["column_name"]
        return numeric
    except (ValueError, TypeError):
        return series


def _run_single_case(case: Dict[str, Any]) -> Dict[str, Any]:
    series = _series_from_case(case)
    actual_type, temporal_hint = infer_column_type(series)

    expected_value = case["expected_type"]
    actual_value = actual_type.value
    passed = actual_value == expected_value

    return {
        "id": case["id"],
        "column_name": case["column_name"],
        "source": case.get("source", ""),
        "expected": expected_value,
        "actual": actual_value,
        "temporal_hint": temporal_hint,
        "passed": passed,
        "notes": case.get("notes", ""),
    }


# ─── Agregación ───────────────────────────────────────────────────────────────


def _aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"total": 0}

    passed = sum(1 for r in records if r["passed"])

    # Matriz de confusión
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        confusion[r["expected"]][r["actual"]] += 1
    confusion_serializable = {k: dict(v) for k, v in confusion.items()}

    # Precision/recall/F1 por tipo (multiclase, macro)
    all_types = sorted({t.value for t in ColumnType})
    tp = Counter()
    fp = Counter()
    fn = Counter()
    for r in records:
        expected = r["expected"]
        actual = r["actual"]
        if expected == actual:
            tp[expected] += 1
        else:
            fp[actual] += 1
            fn[expected] += 1

    per_type: Dict[str, Dict[str, float]] = {}
    for t in all_types:
        support = tp[t] + fn[t]
        if support == 0 and (tp[t] + fp[t]) == 0:
            continue  # tipo ausente del corpus
        precision = tp[t] / (tp[t] + fp[t]) if (tp[t] + fp[t]) > 0 else 0.0
        recall = tp[t] / (tp[t] + fn[t]) if (tp[t] + fn[t]) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_type[t] = {
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp[t],
            "fp": fp[t],
            "fn": fn[t],
        }

    macro_f1 = (
        sum(v["f1"] for v in per_type.values()) / len(per_type)
        if per_type
        else 0.0
    )

    # Desglose por source
    per_source: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0}
    )
    for r in records:
        bucket = per_source[r["source"] or "unknown"]
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1

    # Cobertura de temporal hints (qué rutas de desambiguación se disparan)
    hint_counter: Counter = Counter()
    for r in records:
        if r["temporal_hint"]:
            # El formato del hint es "<regla> — <detalles>"; se colapsa al prefijo de regla.
            prefix = r["temporal_hint"].split("—")[0].strip()
            hint_counter[prefix] += 1

    return {
        "total": total,
        "passed": passed,
        "accuracy": round(passed / total, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion": confusion_serializable,
        "per_type": per_type,
        "per_source": dict(per_source),
        "temporal_hint_coverage": dict(hint_counter),
    }


# ─── Punto de entrada público ─────────────────────────────────────────────────


def run_bench(
    corpus_path: Path = _DEFAULT_CORPUS_PATH,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ejecuta el benchmark de inferencia de tipos y opcionalmente persiste el informe.

    Devuelve un diccionario con las claves ``meta``, ``aggregate`` y ``records``.
    """
    cases = load_corpus(corpus_path)
    records = [_run_single_case(case) for case in cases]
    aggregate = _aggregate(records)

    report = {
        "meta": {
            "benchmark": "types",
            "model_agnostic": True,
            "case_count": len(cases),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_path": str(corpus_path),
        },
        "aggregate": aggregate,
        "records": records,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

    return report


# ─── CLI ──────────────────────────────────────────────────────────────────────


def _format_summary(report: Dict[str, Any]) -> str:
    agg = report["aggregate"]
    lines = [
        f"Types benchmark | cases={agg['total']} "
        f"passed={agg['passed']} "
        f"accuracy={agg['accuracy']:.2%} "
        f"macro_f1={agg['macro_f1']:.2%}",
        "",
        "Por tipo (support, precision, recall, F1):",
    ]
    for t, stats in sorted(agg["per_type"].items()):
        lines.append(
            f"  {t:<10} support={stats['support']:>3} "
            f"P={stats['precision']:.2f} R={stats['recall']:.2f} "
            f"F1={stats['f1']:.2f}"
        )

    lines.append("")
    lines.append("Por source:")
    for src, stats in sorted(agg["per_source"].items()):
        rate = stats["passed"] / stats["total"] if stats["total"] else 0.0
        lines.append(
            f"  {src:<14} total={stats['total']:>3} "
            f"passed={stats['passed']:>3} "
            f"acc={rate:.2%}"
        )

    if agg["temporal_hint_coverage"]:
        lines.append("")
        lines.append("Cobertura de hints temporales (qué regla de detección se disparó):")
        for hint, count in sorted(
            agg["temporal_hint_coverage"].items(), key=lambda kv: -kv[1]
        ):
            lines.append(f"  {hint:<28} {count}")

    failed = [r for r in report["records"] if not r["passed"]]
    if failed:
        lines.append("")
        lines.append(f"Casos fallidos ({len(failed)}):")
        for r in failed:
            lines.append(
                f"  - {r['id']} ({r['column_name']}): "
                f"expected={r['expected']} actual={r['actual']}"
            )

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 8.1: inferencia de tipos")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=_DEFAULT_CORPUS_PATH,
        help="Ruta al JSON del corpus.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta opcional para escribir el informe JSON completo.",
    )
    args = parser.parse_args(argv)

    report = run_bench(corpus_path=args.corpus, output_path=args.output)
    print(_format_summary(report))
    failures = report["aggregate"]["total"] - report["aggregate"]["passed"]
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
