"""Benchmark 8.4 — Extracción de intent NL → ADaS.

Este benchmark es el principal del capítulo 8 porque es el primero
*dependiente de modelo*: cada métrica se calcula por LLM, así que el
mismo harness se puede reaplicar a cualquier modelo futuro añadiendo una
fila en ``eval/models.yaml``.

Qué se mide
-----------
Para cada consulta en lenguaje natural curada, el bench:
  1. Construye un ``ADaSIntent`` vía ``utils.refine_intent.extract_query_intent``
     usando el modelo configurado.
  2. Compara la predicción con el ``ADaSIntent`` gold curado usando el
     juez F1 sobre conjuntos de ``eval.judges.adas_diff``.
  3. Registra la latencia (segundos) y el éxito de parseo (¿devolvió el LLM
     un JSON válido que el sistema pudiera elevar a ``ADaSIntent``?).

Qué *aún no* se mide
--------------------
Quedan pendientes dos extensiones:
  * Planificación SQL + juez de similitud AST (basado en sqlglot).
  * Corrección HITL: ¿el sistema sacó una clarificación/negociación cuando
    el caso curado lo esperaba? La implementación actual registra la
    predicción para consultas ``ambiguous`` pero todavía no aplica una
    aserción estricta.

Se difieren intencionadamente para que el corpus pueda crecer de las
consultas iniciales a las 50 planeadas antes de cablear las métricas pesadas.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from eval.judges.adas_diff import diff_adas
from eval.judges.sql_diff import diff_sql
from models.catalog import load_catalogs
from utils.adas_model import ADaSIntent
from utils.llm_factory import build_llm, get_model_metadata
from utils.refine_intent import extract_query_intent

_DEFAULT_CORPUS_PATH = _PROJECT_ROOT / "eval" / "corpora" / "queries_bench.json"


# ─── Carga del corpus ──────────────────────────────────────────────────────────


def load_corpus(corpus_path: Path = _DEFAULT_CORPUS_PATH) -> List[Dict[str, Any]]:
    with open(corpus_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["queries"]


# ─── Ejecución por consulta ───────────────────────────────────────────────────


def _safe_to_dict(intent: Optional[ADaSIntent]) -> Optional[Dict[str, Any]]:
    if intent is None:
        return None
    try:
        return intent.to_dict()
    except Exception:  # noqa: BLE001
        return None


def _generate_sql_from_intent(
    intent: ADaSIntent,
    catalogs: List[Dict[str, Any]],
    llm,
) -> Optional[str]:
    """Pide al LLM producir SQL a partir de un ADaSIntent.

    Usa ``invoke_structured`` con el schema ``SQLPlan`` para forzar al LLM
    a emitir ``{"sql": "..."}`` y nada más.
    """
    # ``intent.catalogs_involved`` lleva valores catalog_id canónicos (el
    # extractor traduce slug → catalog_id en ``_resolve_catalog_slugs``).
    # Se indexa por catalog_id para localizar la entrada y se expone su
    # ``slug`` al LLM como nombre de tabla. Los slugs son el identificador
    # SQL canónico (declarado en el ``dspace:slug`` de cada catálogo) y
    # coinciden con el SQL gold.
    catalog_lookup = {c.get("catalog_id", ""): c for c in catalogs}
    referenced: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for cid in intent.catalogs_involved:
        if cid in catalog_lookup and cid not in seen:
            referenced.append(catalog_lookup[cid])
            seen.add(cid)
    schema_summary = []
    for c in referenced:
        cols = [col.get("name", "") for col in c.get("columns", [])]
        schema_summary.append({
            "table": c.get("slug", ""),
            "title": c.get("name", ""),
            "columns": cols,
        })

    dimensions = [
        {
            "attribute": d.attribute_name,
            "table": catalog_lookup.get(d.source_catalog, {}).get("slug", d.source_catalog),
            "role": "GROUP BY",
        }
        for d in intent.explicit_categories
    ] + [
        {
            "attribute": d.attribute_name,
            "table": catalog_lookup.get(d.source_catalog, {}).get("slug", d.source_catalog),
            "role": "WHERE",
        }
        for d in intent.implicit_categories
    ]
    measures = [
        {
            "attribute": s.attribute_name,
            "table": catalog_lookup.get(s.source_catalog, {}).get("slug", s.source_catalog),
            "function": (
                s.aggregation_function.value
                if s.aggregation_function else None
            ),
        }
        for s in intent.summary_attributes
    ]

    intent_tables = [catalog_lookup.get(cid, {}).get("slug", cid) for cid in intent.catalogs_involved]

    prompt = (
        "Eres un planificador SQL. Recibes una intención ADaS ya extraída y "
        "los catálogos disponibles. Produce UNA query SQL ejecutable que "
        "responda a la intención. Usa los nombres de tabla (`table`) y "
        "columnas EXACTAMENTE como aparecen en el bloque de catálogos.\n\n"
        f"=== CATÁLOGOS ===\n{json.dumps(schema_summary, ensure_ascii=False, indent=2)}\n\n"
        f"=== INTENT ===\n"
        f"phenomenon: {intent.phenomenon}\n"
        f"analysis_goal: {intent.analysis_goal}\n"
        f"aggregation_type: {intent.aggregation_type}\n"
        f"tables: {intent_tables}\n"
        f"dimensions: {json.dumps(dimensions, ensure_ascii=False)}\n"
        f"measures: {json.dumps(measures, ensure_ascii=False)}\n"
        f"temporal_filters: {json.dumps(intent.temporal_filters, ensure_ascii=False)}\n\n"
        "REGLAS:\n"
        "1. NOMBRE DE TABLA: usa el `table` del catálogo tal cual.\n"
        "2. COLUMNAS: usa el nombre EXACTO del catálogo. Si contiene espacios,\n"
        "   paréntesis o acentos, envuélvelo en comillas dobles.\n"
        "   Ejemplos: `Distrito`, `\"Area de gobierno\"`, `\"Superficie (m2)\"`.\n"
        "3. PROHIBIDO: placeholders (`${...}`, `{{catalog}}`, `<...>`),\n"
        "   sintaxis T-SQL (`DECLARE @x`, `CONCAT`), JOINs ficticios.\n\n"
        "REGLAS DE SEMÁNTICA:\n"
        "4. dimensions con role=GROUP BY → SELECT + GROUP BY de esas columnas.\n"
        "5. dimensions con role=WHERE → cláusula WHERE filtrando por filter_values.\n"
        "6. measures con function=COUNT/SUM/AVG/MAX/MIN → función en el SELECT.\n"
        "7. Si aggregation_type=\"raw\", omite GROUP BY y la agregación.\n\n"
        "═══ EJEMPLOS ═══\n"
        "intent: agrupar kioscos por distrito + COUNT(*)\n"
        "  → SELECT Distrito, COUNT(*) AS total FROM kiosks GROUP BY Distrito\n\n"
        "intent: sumar volumen de aguas por distrito\n"
        "  → SELECT Distrito, SUM(Volumen) AS volumen_total FROM sewage GROUP BY Distrito\n\n"
        "intent: contar empleados por área de gobierno\n"
        "  → SELECT \"Area de gobierno\", COUNT(*) AS total FROM employees "
        "GROUP BY \"Area de gobierno\"\n\n"
        "Devuelve la query como el campo `sql` del objeto pedido. Una sola query, "
        "sin comentarios, sin placeholders."
    )

    from utils.llm_schemas import SQLPlan
    from utils.llm_structured import invoke_structured

    plan = invoke_structured(llm, SQLPlan, prompt)
    if plan is None:
        return None
    sql = plan.sql.strip()
    return sql if sql else None


def _run_single_query(
    case: Dict[str, Any],
    catalogs: List[Dict[str, Any]],
    llm,
) -> Dict[str, Any]:
    query = case["query"]
    category = case.get("category", "unknown")
    gold_intent_dict: Optional[Dict[str, Any]] = case.get("expected_intent")

    record: Dict[str, Any] = {
        "id": case["id"],
        "category": category,
        "query": query,
        "expected_hitl": case.get("expected_hitl"),
    }

    started = time.perf_counter()
    error: Optional[str] = None
    predicted: Optional[ADaSIntent] = None
    try:
        # Heartbeat antes de la llamada al LLM: si Ollama se cuelga, ves
        # al menos a qué fase del flujo le ha dado (extract vs sql plan).
        print("    [1/2] extract intent...", end="", flush=True)
        t_phase = time.perf_counter()
        predicted = extract_query_intent(
            messages=[HumanMessage(content=query)],
            catalogs=catalogs,
            llm=llm,
        )
        print(f" done t={time.perf_counter()-t_phase:.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        print(f" ERR t={time.perf_counter()-t_phase:.1f}s {error}", flush=True)
    elapsed = time.perf_counter() - started

    record["latency_s"] = round(elapsed, 3)
    record["error"] = error
    record["parse_ok"] = predicted is not None and error is None
    record["predicted"] = _safe_to_dict(predicted)

    # ----- scoring -----
    if gold_intent_dict is None:
        # Caso ambiguo / no respondible: no se puntúa F1; se registra lo
        # que produjo el sistema para que el informe pueda mostrar el
        # comportamiento cualitativo. Revisiones futuras añadirán
        # aserciones HITL estrictas.
        record["scored"] = False
        record["judge"] = None
        return record

    if predicted is None:
        record["scored"] = True
        record["judge"] = {
            "macro_f1": 0.0,
            "explicit_categories": {"f1": 0.0},
            "implicit_categories": {"f1": 0.0},
            "summary_attributes": {"f1": 0.0},
            "catalogs_involved": {"f1": 0.0},
            "aggregation_type_match": False,
            "requires_join_match": False,
            "diagnostics": "no intent produced",
        }
        return record

    gold_intent = ADaSIntent.from_dict(gold_intent_dict)
    diff = diff_adas(predicted, gold_intent)
    record["scored"] = True
    record["judge"] = diff.to_dict()

    # ----- Planificación SQL + diff AST (solo cuando hay SQL gold curado) -----
    gold_sql = case.get("expected_sql_canonical")
    if gold_sql:
        print("    [2/2] plan SQL...", end="", flush=True)
        t_phase = time.perf_counter()
        predicted_sql = _generate_sql_from_intent(predicted, catalogs, llm)
        print(f" done t={time.perf_counter()-t_phase:.1f}s", flush=True)
        record["predicted_sql"] = predicted_sql
        sql_diff = diff_sql(predicted_sql, gold_sql)
        record["sql_judge"] = sql_diff.to_dict()
    else:
        record["predicted_sql"] = None
        record["sql_judge"] = None

    return record


# ─── Agregación ───────────────────────────────────────────────────────────────


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"total": 0}

    scored = [r for r in records if r.get("scored")]
    unscored = [r for r in records if not r.get("scored")]

    macro_f1_values = [r["judge"]["macro_f1"] for r in scored if r["judge"]]
    explicit_f1 = [r["judge"]["explicit_categories"]["f1"] for r in scored if r["judge"]]
    implicit_f1 = [r["judge"]["implicit_categories"]["f1"] for r in scored if r["judge"]]
    summary_f1 = [r["judge"]["summary_attributes"]["f1"] for r in scored if r["judge"]]
    catalogs_f1 = [r["judge"]["catalogs_involved"]["f1"] for r in scored if r["judge"]]

    agg_type_match = sum(
        1 for r in scored if r["judge"] and r["judge"]["aggregation_type_match"]
    )
    join_match = sum(
        1 for r in scored if r["judge"] and r["judge"]["requires_join_match"]
    )

    parse_ok = sum(1 for r in records if r["parse_ok"])
    errors = sum(1 for r in records if r["error"])

    per_category: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "scored": 0, "macro_f1_sum": 0.0}
    )
    for r in records:
        bucket = per_category[r["category"]]
        bucket["total"] += 1
        if r["scored"] and r["judge"]:
            bucket["scored"] += 1
            bucket["macro_f1_sum"] += r["judge"]["macro_f1"]
    per_category_serial = {
        cat: {
            "total": stats["total"],
            "scored": stats["scored"],
            "macro_f1_mean": round(
                stats["macro_f1_sum"] / stats["scored"], 4
            ) if stats["scored"] else None,
        }
        for cat, stats in per_category.items()
    }

    latencies = [r["latency_s"] for r in records if r["latency_s"] is not None]

    # Agregados del juez SQL (solo en registros donde se proporcionó SQL gold)
    sql_scored = [r for r in records if r.get("sql_judge") is not None]
    sql_parse_ok = sum(
        1 for r in sql_scored if r["sql_judge"]["parse_ok_pred"]
    )
    sql_macro_values = [r["sql_judge"]["macro_score"] for r in sql_scored]
    sql_tables_f1 = [r["sql_judge"]["tables"]["f1"] for r in sql_scored]
    sql_select_f1 = [r["sql_judge"]["select_cols"]["f1"] for r in sql_scored]
    sql_agg_f1 = [r["sql_judge"]["aggregations"]["f1"] for r in sql_scored]
    sql_group_f1 = [r["sql_judge"]["group_by"]["f1"] for r in sql_scored]

    return {
        "total": total,
        "scored": len(scored),
        "unscored": len(unscored),
        "parse_ok": parse_ok,
        "errors": errors,
        "macro_f1": round(_mean(macro_f1_values), 4),
        "explicit_f1_mean": round(_mean(explicit_f1), 4),
        "implicit_f1_mean": round(_mean(implicit_f1), 4),
        "summary_f1_mean": round(_mean(summary_f1), 4),
        "catalogs_f1_mean": round(_mean(catalogs_f1), 4),
        "aggregation_type_accuracy": round(
            agg_type_match / len(scored), 4
        ) if scored else 0.0,
        "requires_join_accuracy": round(
            join_match / len(scored), 4
        ) if scored else 0.0,
        "sql_scored": len(sql_scored),
        "sql_parse_ok": sql_parse_ok,
        "sql_macro_score_mean": round(_mean(sql_macro_values), 4),
        "sql_tables_f1_mean": round(_mean(sql_tables_f1), 4),
        "sql_select_cols_f1_mean": round(_mean(sql_select_f1), 4),
        "sql_aggregations_f1_mean": round(_mean(sql_agg_f1), 4),
        "sql_group_by_f1_mean": round(_mean(sql_group_f1), 4),
        "latency_s_mean": round(_mean(latencies), 3),
        "latency_s_max": round(max(latencies), 3) if latencies else 0.0,
        "per_category": per_category_serial,
    }


# ─── Punto de entrada público ─────────────────────────────────────────────────


def run_bench(
    model_id: Optional[str] = None,
    corpus_path: Path = _DEFAULT_CORPUS_PATH,
    output_path: Optional[Path] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Ejecuta el benchmark de extracción contra el LLM identificado por ``model_id``.

    Args:
        limit: si se indica, ejecuta solo las primeras ``limit`` consultas
            del corpus. Útil para smoke tests; por defecto, corpus completo.

    Devuelve un dict con ``meta``, ``aggregate`` y ``records``.
    """
    cases = load_corpus(corpus_path)
    if limit is not None:
        cases = cases[:limit]
    catalogs = load_catalogs()
    llm = build_llm(model_id)
    model_meta = get_model_metadata(model_id)

    records: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        print(
            f"[bench_extraction] [{idx:>2}/{len(cases)}] -> {case['id']}",
            flush=True,
        )
        rec = _run_single_query(case, catalogs, llm)
        if rec.get("error"):
            print(f"    ERR t={rec['latency_s']:.1f}s {rec['error']}", flush=True)
        else:
            j = rec.get("judge") or {}
            sj = rec.get("sql_judge")
            macro_str = f"{j.get('macro_f1', 0.0):.2f}" if j else "n/a"
            sql_str = f"{sj.get('macro_score', 0.0):.2f}" if sj else "n/a"
            print(
                f"    OK  t={rec['latency_s']:.1f}s  "
                f"intent_macro={macro_str}  sql_macro={sql_str}",
                flush=True,
            )
        records.append(rec)
    aggregate = _aggregate(records)

    report = {
        "meta": {
            "benchmark": "extraction",
            "model_agnostic": False,
            "model_id": model_meta["id"],
            "model_metadata": model_meta,
            "catalogs_loaded": len(catalogs),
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
    meta = report["meta"]
    lines = [
        f"Extraction benchmark | model={meta['model_id']} "
        f"cases={agg['total']} scored={agg['scored']} "
        f"parse_ok={agg['parse_ok']} errors={agg['errors']}",
        f"  macro_f1={agg['macro_f1']:.2%}  "
        f"explicit_f1={agg['explicit_f1_mean']:.2%}  "
        f"implicit_f1={agg['implicit_f1_mean']:.2%}  "
        f"summary_f1={agg['summary_f1_mean']:.2%}  "
        f"catalogs_f1={agg['catalogs_f1_mean']:.2%}",
        f"  agg_type_acc={agg['aggregation_type_accuracy']:.2%}  "
        f"requires_join_acc={agg['requires_join_accuracy']:.2%}",
        f"  sql_scored={agg.get('sql_scored', 0)} "
        f"sql_parse_ok={agg.get('sql_parse_ok', 0)} "
        f"sql_macro={agg.get('sql_macro_score_mean', 0.0):.2%}  "
        f"sql_tables_f1={agg.get('sql_tables_f1_mean', 0.0):.2%}  "
        f"sql_agg_f1={agg.get('sql_aggregations_f1_mean', 0.0):.2%}  "
        f"sql_group_f1={agg.get('sql_group_by_f1_mean', 0.0):.2%}",
        f"  latency_mean={agg['latency_s_mean']:.2f}s "
        f"max={agg['latency_s_max']:.2f}s",
        "",
        "Per category:",
    ]
    for cat, stats in sorted(agg["per_category"].items()):
        f1 = (
            f"{stats['macro_f1_mean']:.2%}"
            if stats["macro_f1_mean"] is not None
            else "n/a"
        )
        lines.append(
            f"  {cat:<16} total={stats['total']:>2} "
            f"scored={stats['scored']:>2} macro_f1={f1}"
        )

    failed = [
        r for r in report["records"]
        if r.get("error") or (r.get("scored") and r["judge"]["macro_f1"] < 0.5)
    ]
    if failed:
        lines.append("")
        lines.append(f"Casos con baja puntuación o error ({len(failed)}):")
        for r in failed:
            if r.get("error"):
                lines.append(f"  - {r['id']} [ERR]: {r['error']}")
            else:
                lines.append(
                    f"  - {r['id']} macro_f1={r['judge']['macro_f1']:.2%}"
                )

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 8.4: extracción NL -> ADaS")
    parser.add_argument(
        "--model",
        default=None,
        help="Identificador de modelo (eval/models.yaml). Por defecto: AGENT_MODEL env o llama3.2.",
    )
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
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ejecuta solo las primeras N consultas del corpus (smoke testing). "
             "Por defecto: corpus completo (50 consultas).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Muestra logs DEBUG en consola (p.ej. el contexto volcado del prompt). "
             "Por defecto el bench solo muestra INFO en consola; el trace DEBUG "
             "completo siempre se escribe en logs/run_<timestamp>.log.",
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
    return 0 if report["aggregate"]["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
