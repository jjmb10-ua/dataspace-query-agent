"""Benchmark 8.5 — NL → SQL directo (ablación del pipeline ADaS).

Este benchmark es una **ablación** del bench 8.4 (`bench_extraction.py`).
El pipeline de 8.4 paga dos llamadas al LLM por consulta (NL → ADaSIntent → SQL)
con el argumento de que la capa de intent estructurado (el ADaS de Rafanelli)
mejora la corrección del SQL final. 8.5 elimina esa capa: pide al LLM ir
*directamente* de la consulta en lenguaje natural al SQL, en una sola
llamada, contra el mismo contexto de catálogos que 8.4. El SQL se puntúa
luego con el mismo juez AST (``eval.judges.sql_diff.diff_sql``), de modo
que ambos benches son directamente comparables.

La comparación interesante para el capítulo 8 es por tanto::

    macro SQL bench 8.4  vs  macro SQL bench 8.5
    latencia bench 8.4   vs  latencia bench 8.5

Si macro 8.4 ≫ macro 8.5 y el coste en latencia está acotado, ADaS se
justifica. Si macro 8.4 ≈ macro 8.5, la capa ADaS está pagando su coste
computacional en algo distinto a la calidad SQL (trazabilidad / hooks
HITL) y la memoria ha de argumentarlo explícitamente.

Alcance
-------
El corpus es el mismo ``eval/corpora/queries_bench.json``, pero el bench
**solo puntúa las consultas con un ``expected_sql_canonical`` no nulo**
— 31 de las 50 entradas del corpus. Las 19 omitidas (10 ambiguous + 9
summarizability-invalid) no tienen SQL gold por diseño (la respuesta
correcta es rehusar, no inventar SQL), así que incluirlas solo inyectaría
ruido en el macro.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from eval.judges.sql_diff import diff_sql  # noqa: E402
from models.catalog import load_catalogs  # noqa: E402
from utils.llm_factory import build_llm, get_model_metadata  # noqa: E402
from utils.refine_intent import clean_llm_json_response, format_catalog_context  # noqa: E402

_DEFAULT_CORPUS_PATH = _PROJECT_ROOT / "eval" / "corpora" / "queries_bench.json"


# ─── Carga del corpus ────────────────────────────────────────────────────────


def load_corpus(corpus_path: Path = _DEFAULT_CORPUS_PATH) -> List[Dict[str, Any]]:
    """Carga el corpus y conserva solo las entradas con SQL gold curado."""
    with open(corpus_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return [q for q in payload["queries"] if q.get("expected_sql_canonical")]


# ─── Prompt directo NL → SQL ─────────────────────────────────────────────────


def _build_prompt(query: str, catalog_context: str) -> str:
    """Construye el prompt de una sola llamada NL → SQL.

    El bloque de contexto es idéntico al que construye ``extract_query_intent``
    en ``utils/refine_intent.py``. Esto mantiene la comparación justa: ambos
    benches ven la misma evidencia sobre los catálogos — solo se retira el
    paso intermedio del ADaS.
    """
    return f"""{catalog_context}

CONSULTA EN LENGUAJE NATURAL:
{query}

TAREA: Genera la consulta SQL que responde la pregunta del usuario sobre los catálogos anteriores.

REGLAS:
1. Usa SOLO columnas y tablas (catálogos) que existan arriba.
2. Como nombre de tabla usa el valor del campo `id:` del catálogo, tal cual.
3. Identifica si la consulta requiere agregación (COUNT, SUM, AVG…) o filas crudas.
4. Si la consulta cruza varios catálogos, infiere el JOIN por columnas compartidas.
5. Filtros temporales: usa la columna de fecha pertinente y expresa el rango en SQL estándar.
6. Si una columna no existe, NO inventes — omite o usa la más cercana de los catálogos.

Responde ÚNICAMENTE JSON: {{"sql": "SELECT ..."}}"""


def _llm_direct_sql(query: str, catalog_context: str, llm) -> Optional[str]:
    """Una única llamada al LLM: NL → SQL. Devuelve el SQL o ``None`` si falla el parseo.

    Usa ``invoke_structured`` con el schema ``SQLPlan`` (modo grammar de
    Ollama) para garantizar que la respuesta sea ``{"sql": "..."}``. Recurre
    al pipeline ``invoke + clean + json.loads`` solo si la llamada
    estructurada falla — por eso ``clean_llm_json_response`` se sigue
    importando a nivel de módulo (se usa dentro del fallback).
    """
    from utils.llm_schemas import SQLPlan
    from utils.llm_structured import invoke_structured

    prompt = _build_prompt(query, catalog_context)
    plan = invoke_structured(llm, SQLPlan, prompt)
    if plan is None:
        return None
    sql = plan.sql.strip()
    return sql if sql else None


# ─── Ejecución por consulta ──────────────────────────────────────────────────


def _run_single_query(
    case: Dict[str, Any],
    catalog_context: str,
    llm,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "id": case["id"],
        "category": case.get("category", "unknown"),
        "query": case["query"],
    }

    started = time.perf_counter()
    print("    [1/1] direct NL->SQL...", end="", flush=True)
    t_phase = time.perf_counter()
    predicted_sql = _llm_direct_sql(case["query"], catalog_context, llm)
    print(f" done t={time.perf_counter()-t_phase:.1f}s", flush=True)
    elapsed = time.perf_counter() - started

    record["latency_s"] = round(elapsed, 3)
    record["predicted_sql"] = predicted_sql

    sql_diff_obj = diff_sql(predicted_sql, case["expected_sql_canonical"])
    record["sql_judge"] = sql_diff_obj.to_dict()
    record["scored"] = True
    return record


# ─── Agregación ──────────────────────────────────────────────────────────────


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"total": 0}

    parse_ok = sum(1 for r in records if r["sql_judge"]["parse_ok_pred"])
    macro = [r["sql_judge"]["macro_score"] for r in records]
    tables_f1 = [r["sql_judge"]["tables"]["f1"] for r in records]
    select_f1 = [r["sql_judge"]["select_cols"]["f1"] for r in records]
    agg_f1 = [r["sql_judge"]["aggregations"]["f1"] for r in records]
    group_f1 = [r["sql_judge"]["group_by"]["f1"] for r in records]
    join_match = sum(1 for r in records if r["sql_judge"]["join_match"])
    where_match = sum(1 for r in records if r["sql_judge"]["where_match"])
    latencies = [r["latency_s"] for r in records]

    # Macro por categoría
    per_category: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "macro_sum": 0.0}
    )
    for r in records:
        bucket = per_category[r["category"]]
        bucket["total"] += 1
        bucket["macro_sum"] += r["sql_judge"]["macro_score"]
    per_category_serial = {
        cat: {
            "total": stats["total"],
            "macro_mean": round(stats["macro_sum"] / stats["total"], 4)
            if stats["total"] else None,
        }
        for cat, stats in per_category.items()
    }

    return {
        "total": total,
        "parse_ok": parse_ok,
        "sql_macro_score_mean": round(_mean(macro), 4),
        "sql_tables_f1_mean": round(_mean(tables_f1), 4),
        "sql_select_cols_f1_mean": round(_mean(select_f1), 4),
        "sql_aggregations_f1_mean": round(_mean(agg_f1), 4),
        "sql_group_by_f1_mean": round(_mean(group_f1), 4),
        "join_match_rate": round(join_match / total, 4),
        "where_match_rate": round(where_match / total, 4),
        "latency_s_mean": round(_mean(latencies), 3),
        "latency_s_max": round(max(latencies), 3) if latencies else 0.0,
        "per_category": per_category_serial,
    }


# ─── Punto de entrada público ────────────────────────────────────────────────


def run_bench(
    model_id: Optional[str] = None,
    corpus_path: Path = _DEFAULT_CORPUS_PATH,
    output_path: Optional[Path] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Ejecuta el bench de ablación SQL directo."""
    cases = load_corpus(corpus_path)
    if limit is not None:
        cases = cases[:limit]
    catalogs = load_catalogs()
    catalog_context = format_catalog_context(catalogs)
    llm = build_llm(model_id)
    model_meta = get_model_metadata(model_id)

    records: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        print(
            f"[bench_sql_direct] [{idx:>2}/{len(cases)}] -> {case['id']}",
            flush=True,
        )
        rec = _run_single_query(case, catalog_context, llm)
        sj = rec["sql_judge"]
        print(
            f"    OK  t={rec['latency_s']:.1f}s  "
            f"sql_macro={sj['macro_score']:.2f} "
            f"tables_f1={sj['tables']['f1']:.2f} "
            f"agg_f1={sj['aggregations']['f1']:.2f}",
            flush=True,
        )
        records.append(rec)

    aggregate = _aggregate(records)

    report = {
        "meta": {
            "benchmark": "sql_direct",
            "model_agnostic": False,
            "model_id": model_meta["id"],
            "model_metadata": model_meta,
            "case_count": len(cases),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_path": str(corpus_path),
            "notes": (
                "Ablación NL->SQL directa del bench 8.4. Mismo subconjunto "
                "del corpus (consultas con expected_sql_canonical != null) y "
                "mismo juez AST, pero una única llamada al LLM sin el intent "
                "ADaS por medio."
            ),
        },
        "aggregate": aggregate,
        "records": records,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

    return report


# ─── CLI ─────────────────────────────────────────────────────────────────────


def _format_summary(report: Dict[str, Any]) -> str:
    agg = report["aggregate"]
    meta = report["meta"]
    lines = [
        f"SQL-direct benchmark | model={meta['model_id']} "
        f"cases={agg['total']} parse_ok={agg['parse_ok']}",
        f"  sql_macro={agg['sql_macro_score_mean']:.2%}  "
        f"tables_f1={agg['sql_tables_f1_mean']:.2%}  "
        f"select_f1={agg['sql_select_cols_f1_mean']:.2%}  "
        f"agg_f1={agg['sql_aggregations_f1_mean']:.2%}  "
        f"group_f1={agg['sql_group_by_f1_mean']:.2%}",
        f"  join_match={agg['join_match_rate']:.2%}  "
        f"where_match={agg['where_match_rate']:.2%}",
        f"  latency_mean={agg['latency_s_mean']:.2f}s "
        f"max={agg['latency_s_max']:.2f}s",
        "",
        "Por categoría:",
    ]
    for cat, stats in sorted(agg["per_category"].items()):
        m = stats["macro_mean"]
        lines.append(
            f"  {cat:<16} total={stats['total']:>2} "
            f"macro={m:.2%}" if m is not None else f"  {cat:<16} total={stats['total']:>2} macro=n/a"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 8.5: ablación NL → SQL directo")
    parser.add_argument("--model", default=None, help="Identificador de modelo de eval/models.yaml.")
    parser.add_argument("--corpus", type=Path, default=_DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="Ejecuta solo las primeras N consultas (smoke test).")
    parser.add_argument(
        "--debug", action="store_true",
        help="Muestra logs DEBUG en consola. Por defecto: solo INFO en consola; "
             "el trace DEBUG completo siempre se escribe en logs/run_<timestamp>.log.",
    )
    args = parser.parse_args(argv)

    import logging
    from utils.logging_config import set_console_level
    set_console_level(logging.DEBUG if args.debug else logging.INFO)

    report = run_bench(
        model_id=args.model,
        corpus_path=args.corpus,
        output_path=args.output,
        limit=args.limit,
    )
    print(_format_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
