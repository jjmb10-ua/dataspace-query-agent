"""Agregador: convierte los JSON de benchmarks por ejecución en tablas comparativas.

El runner (``eval.runner``) escribe un JSON por pareja (modelo, benchmark)
en ``eval/results/<run_id>/<bucket>/<bench>.json`` más un ``manifest.json``
en la raíz de la ejecución. Este módulo consume esos artefactos y produce:

  * Un CSV plano con una fila por (modelo, benchmark) y las métricas clave,
    listo para pegarse en la memoria.
  * Una tabla Markdown por benchmark que lista los modelos en paralelo. Útil
    como drop-in para el capítulo 8.

El script es de solo lectura por diseño; nunca relanza benchmarks. Hay que
ejecutar primero el runner y después ``python -m eval.report --run-id <id>``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_RESULTS_ROOT = _PROJECT_ROOT / "eval" / "results"

# Métricas expuestas por benchmark en el CSV plano / tablas Markdown. Cualquier
# valor ausente en un informe dado se renderiza como celda vacía.
_BENCH_METRICS: Dict[str, List[str]] = {
    "odrl": ["total", "accuracy", "decision_accuracy"],
    "types": ["total", "accuracy", "macro_f1"],
    "extraction": [
        "total",
        "scored",
        "parse_ok",
        "macro_f1",
        "explicit_f1_mean",
        "implicit_f1_mean",
        "summary_f1_mean",
        "catalogs_f1_mean",
        "aggregation_type_accuracy",
        "sql_scored",
        "sql_macro_score_mean",
        "sql_tables_f1_mean",
        "sql_aggregations_f1_mean",
        "sql_group_by_f1_mean",
        "latency_s_mean",
    ],
    "dcat": [
        "total",
        "scored",
        "title_bertscore_f1_mean",
        "description_bertscore_f1_mean",
        "field_recall_mean",
        "field_f1_mean",
        "type_accuracy_mean",
        "macro_score_mean",
        "latency_s_mean",
    ],
    # Alias retenido para que las ejecuciones cuyo manifest aún lleve la
    # etiqueta transitoria "dcat_v2" (p.ej. la ejecución citada en la memoria)
    # se sigan renderizando. Las ejecuciones nuevas se escriben como "dcat".
    "dcat_v2": [
        "total",
        "scored",
        "title_bertscore_f1_mean",
        "description_bertscore_f1_mean",
        "field_recall_mean",
        "field_f1_mean",
        "type_accuracy_mean",
        "macro_score_mean",
        "latency_s_mean",
    ],
    "sql_direct": [
        "total",
        "parse_ok",
        "sql_macro_score_mean",
        "sql_tables_f1_mean",
        "sql_aggregations_f1_mean",
        "sql_group_by_f1_mean",
        "latency_s_mean",
    ],
    "sql_from_gold": [
        "total",
        "parse_ok",
        "sql_macro_score_mean",
        "sql_tables_f1_mean",
        "sql_select_cols_f1_mean",
        "sql_aggregations_f1_mean",
        "sql_group_by_f1_mean",
        "join_match_rate",
        "where_match_rate",
        "latency_s_mean",
    ],
}


# ─── Descubrimiento de ejecuciones ─────────────────────────────────────────────


def _list_runs(results_root: Path) -> List[str]:
    if not results_root.exists():
        return []
    return sorted(
        p.name for p in results_root.iterdir()
        if p.is_dir() and (p / "manifest.json").exists()
    )


def _load_manifest(results_root: Path, run_id: str) -> Dict[str, Any]:
    path = results_root / run_id / "manifest.json"
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_report(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ─── Agregación ───────────────────────────────────────────────────────────────


def collect_rows(
    results_root: Path, run_ids: Iterable[str]
) -> List[Dict[str, Any]]:
    """Recorre una o varias ejecuciones y devuelve una lista plana de filas de métricas."""
    rows: List[Dict[str, Any]] = []

    for run_id in run_ids:
        run_dir = results_root / run_id
        if not run_dir.exists():
            print(f"[report] warning: run '{run_id}' not found at {run_dir}", file=sys.stderr)
            continue

        manifest = _load_manifest(results_root, run_id)
        for status in manifest.get("statuses", []):
            if not status.get("ok"):
                continue
            bench = status["benchmark"]
            output = status.get("output")
            if not output:
                continue
            report = _load_report(Path(output))
            if report is None:
                continue
            agg = report.get("aggregate", {})
            row = {
                "run_id": run_id,
                "benchmark": bench,
                "section": status.get("section"),
                "model_id": status.get("model_id") or "_agnostic_",
                "elapsed_s": status.get("elapsed_s"),
            }
            for metric in _BENCH_METRICS.get(bench, []):
                row[metric] = agg.get(metric)
            rows.append(row)

    return rows


# ─── Formatos de salida ───────────────────────────────────────────────────────


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    """Escribe un CSV plano con todas las filas de métricas."""
    if not rows:
        return
    # Se construye la unión de columnas entre filas manteniendo un orden estable.
    base_cols = ["run_id", "section", "benchmark", "model_id", "elapsed_s"]
    metric_cols: List[str] = []
    for row in rows:
        for key in row:
            if key not in base_cols and key not in metric_cols:
                metric_cols.append(key)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=base_cols + metric_cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format_value(row.get(k)) for k in base_cols + metric_cols})


def render_markdown(rows: List[Dict[str, Any]]) -> str:
    """Renderiza una tabla Markdown por benchmark con los modelos como columnas."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["benchmark"]].append(row)

    chunks: List[str] = []
    for bench in sorted(grouped):
        bench_rows = grouped[bench]
        metric_cols = _BENCH_METRICS.get(bench, [])
        if not metric_cols:
            continue

        # Pivote: modelos en el eje de columnas, métricas en el eje de filas
        models = sorted({r["model_id"] for r in bench_rows})
        header = ["metric"] + models
        lines = [f"### Benchmark `{bench}` ({bench_rows[0].get('section', '')})", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

        for metric in metric_cols:
            cells = [metric]
            for model in models:
                vals = [r.get(metric) for r in bench_rows if r["model_id"] == model]
                value = vals[0] if vals else None
                cells.append(_format_value(value))
            lines.append("| " + " | ".join(cells) + " |")

        chunks.append("\n".join(lines))

    return "\n\n".join(chunks)


# ─── Tablas de ablación (discusión del capítulo 8) ────────────────────────────
#
# Estas cinco tablas construyen la narrativa cross-bench que se defiende en
# §8.6. Requieren al menos una ejecución que incluya ``extraction``,
# ``sql_from_gold`` y ``sql_direct`` sobre el mismo conjunto de modelos —
# típicamente la ejecución nocturna ``ablation_full_v1``. Si alguna de las
# tres falta, la celda correspondiente se renderiza como ``--``.
#
# Convención: las consultas ``ambiguous`` (SQL gold = null) se excluyen de
# todo macro del lado SQL porque no deberían responderse con SQL en absoluto.
# La tabla por categoría también las descarta.

_ABLATION_BENCHES = ("sql_direct", "extraction", "sql_from_gold")
_FLAGSHIP_MODELS = ("llama3.2", "qwen3")
_EXCLUDED_CATEGORIES = {"ambiguous"}


def _load_bench_report(
    results_root: Path, run_id: str, model_id: str, bench: str
) -> Optional[Dict[str, Any]]:
    """Carga el informe JSON para una tupla específica (run, modelo, bench)."""
    path = results_root / run_id / model_id / f"{bench}.json"
    return _load_report(path)


def _models_in_runs(results_root: Path, run_ids: Iterable[str]) -> List[str]:
    """Descubre cada bucket por modelo presente en las ejecuciones dadas."""
    found: set[str] = set()
    for run_id in run_ids:
        manifest = _load_manifest(results_root, run_id)
        for status in manifest.get("statuses", []):
            mid = status.get("model_id")
            if mid:
                found.add(mid)
    # Orden estable: orden declarado en eval/models.yaml, después alfabético.
    try:
        from utils.llm_factory import list_models
        declared = list_models()
    except Exception:  # noqa: BLE001
        declared = []
    ordered = [m for m in declared if m in found]
    ordered += sorted(found - set(ordered))
    return ordered


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "--"
    return f"{value:.2%}"


def _fmt_delta(value: Optional[float]) -> str:
    if value is None:
        return "--"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value*100:.1f}pp"


def _agg(report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return (report or {}).get("aggregate", {}) if report else {}


def render_ablation_sql_table(
    results_root: Path, run_id: str
) -> str:
    """Tabla A — SQL macro pivotado en los 3 benches + parse_ok inline + deltas."""
    models = _models_in_runs(results_root, [run_id])
    lines = [
        "## Tabla A — Comparativa SQL (`sql_macro` con `parse_ok` inline)",
        "",
        "Cada celda muestra el macro y, entre paréntesis, los parses exitosos sobre el total.",
        "",
        "| Modelo | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL | Δ(8.4b−8.4) | Δ(8.4b−8.5) |",
        "|---|---|---|---|---|---|",
    ]
    for model in models:
        rep_sd = _load_bench_report(results_root, run_id, model, "sql_direct")
        rep_ex = _load_bench_report(results_root, run_id, model, "extraction")
        rep_sg = _load_bench_report(results_root, run_id, model, "sql_from_gold")

        agg_sd, agg_ex, agg_sg = _agg(rep_sd), _agg(rep_ex), _agg(rep_sg)
        m_sd = agg_sd.get("sql_macro_score_mean")
        m_ex = agg_ex.get("sql_macro_score_mean")
        m_sg = agg_sg.get("sql_macro_score_mean")

        def cell(agg: Dict[str, Any], macro_key: str, ok_key: str, total_key: str) -> str:
            macro = agg.get(macro_key)
            ok = agg.get(ok_key)
            total = agg.get(total_key)
            if macro is None:
                return "--"
            inline = f" ({ok}/{total})" if ok is not None and total is not None else ""
            return f"{macro:.2%}{inline}"

        c_sd = cell(agg_sd, "sql_macro_score_mean", "parse_ok", "total")
        c_ex = cell(agg_ex, "sql_macro_score_mean", "sql_parse_ok", "sql_scored")
        c_sg = cell(agg_sg, "sql_macro_score_mean", "parse_ok", "total")

        d_intent = (m_sg - m_ex) if (m_sg is not None and m_ex is not None) else None
        d_adas = (m_sg - m_sd) if (m_sg is not None and m_sd is not None) else None

        lines.append(
            f"| {model} | {c_sd} | {c_ex} | {c_sg} | {_fmt_delta(d_intent)} | {_fmt_delta(d_adas)} |"
        )

    lines.append("")
    lines.append(
        "**Lectura.** Δ(8.4b−8.4) cuantifica la pérdida que aporta el extractor "
        "(H4). Δ(8.4b−8.5) cuantifica el valor neto de la capa ADaS sobre el "
        "baseline directo (H5)."
    )
    return "\n".join(lines)


def render_per_category_table(
    results_root: Path, run_id: str, model_id: str
) -> str:
    """Tabla B — sql_macro por categoría para un modelo bandera, excluyendo ambiguous."""
    rep_sd = _load_bench_report(results_root, run_id, model_id, "sql_direct")
    rep_ex = _load_bench_report(results_root, run_id, model_id, "extraction")
    rep_sg = _load_bench_report(results_root, run_id, model_id, "sql_from_gold")

    def per_cat(report: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
        agg = _agg(report)
        pc = agg.get("per_category", {}) or {}
        out: Dict[str, Optional[float]] = {}
        for cat, stats in pc.items():
            if cat in _EXCLUDED_CATEGORIES:
                continue
            # extraction reporta macro_f1_mean (intent); sql_macro vive a nivel
            # superior por categoría solo en sql_direct / sql_from_gold.
            out[cat] = stats.get("macro_mean")
        return out

    pc_sd = per_cat(rep_sd)
    pc_sg = per_cat(rep_sg)
    # Para extraction el agregado por categoría es macro_f1 del intent, no SQL.
    # Se expone el macro SQL por categoría reagregando los registros.
    pc_ex: Dict[str, Optional[float]] = {}
    if rep_ex:
        buckets: Dict[str, List[float]] = defaultdict(list)
        for rec in rep_ex.get("records", []):
            cat = rec.get("category", "unknown")
            if cat in _EXCLUDED_CATEGORIES:
                continue
            sj = rec.get("sql_judge")
            if sj is not None:
                buckets[cat].append(sj.get("macro_score", 0.0))
        for cat, vals in buckets.items():
            pc_ex[cat] = sum(vals) / len(vals) if vals else None

    categories = sorted({*pc_sd, *pc_ex, *pc_sg})
    lines = [
        f"### Tabla B — `{model_id}` — `sql_macro` por categoría",
        "",
        "| Categoría | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL |",
        "|---|---|---|---|",
    ]
    for cat in categories:
        lines.append(
            f"| {cat} | {_fmt_pct(pc_sd.get(cat))} | {_fmt_pct(pc_ex.get(cat))} | {_fmt_pct(pc_sg.get(cat))} |"
        )
    return "\n".join(lines)


def render_latency_table(results_root: Path, run_id: str) -> str:
    """Tabla C — latencia media por bench y ratio 8.4/8.5."""
    models = _models_in_runs(results_root, [run_id])
    lines = [
        "## Tabla C — Latencias y eficiencia",
        "",
        "| Modelo | lat 8.5 (s) | lat 8.4 (s) | lat 8.4b (s) | ratio 8.4 / 8.5 |",
        "|---|---|---|---|---|",
    ]
    for model in models:
        agg_sd = _agg(_load_bench_report(results_root, run_id, model, "sql_direct"))
        agg_ex = _agg(_load_bench_report(results_root, run_id, model, "extraction"))
        agg_sg = _agg(_load_bench_report(results_root, run_id, model, "sql_from_gold"))
        l_sd = agg_sd.get("latency_s_mean")
        l_ex = agg_ex.get("latency_s_mean")
        l_sg = agg_sg.get("latency_s_mean")

        def fmt(v: Optional[float]) -> str:
            return f"{v:.2f}" if v is not None else "--"

        ratio = (l_ex / l_sd) if (l_ex and l_sd) else None
        ratio_str = f"{ratio:.2f}×" if ratio is not None else "--"
        lines.append(
            f"| {model} | {fmt(l_sd)} | {fmt(l_ex)} | {fmt(l_sg)} | {ratio_str} |"
        )
    lines.append("")
    lines.append(
        "**Lectura.** H6 predice ratio 8.4/8.5 ≤ 2.0× (dos llamadas LLM en "
        "lugar de una). Si se mantiene, la capa ADaS no compromete la "
        "viabilidad en tiempo real."
    )
    return "\n".join(lines)


def render_intent_subcomponents_table(
    results_root: Path, run_id: str
) -> str:
    """Tabla D — subcomponentes del intent macro_f1 (sólo bench extraction)."""
    models = _models_in_runs(results_root, [run_id])
    lines = [
        "## Tabla D — Calidad del intent (NL→ADaS), subcomponentes",
        "",
        "| Modelo | explicit_f1 | implicit_f1 | summary_f1 | catalogs_f1 | agg_type_acc | join_acc |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in models:
        agg_ex = _agg(_load_bench_report(results_root, run_id, model, "extraction"))
        lines.append(
            "| {m} | {e} | {i} | {s} | {c} | {a} | {j} |".format(
                m=model,
                e=_fmt_pct(agg_ex.get("explicit_f1_mean")),
                i=_fmt_pct(agg_ex.get("implicit_f1_mean")),
                s=_fmt_pct(agg_ex.get("summary_f1_mean")),
                c=_fmt_pct(agg_ex.get("catalogs_f1_mean")),
                a=_fmt_pct(agg_ex.get("aggregation_type_accuracy")),
                j=_fmt_pct(agg_ex.get("requires_join_accuracy")),
            )
        )
    return "\n".join(lines)


def render_parse_ok_table(results_root: Path, run_id: str) -> str:
    """Tabla E — parse_ok rate por modelo × bench (capacidad de seguir el formato)."""
    models = _models_in_runs(results_root, [run_id])
    lines = [
        "## Tabla E — `parse_ok` rate (capacidad de emitir SQL parseable)",
        "",
        "| Modelo | 8.5 NL→SQL | 8.4 NL→ADaS→SQL | 8.4b gold→SQL |",
        "|---|---|---|---|",
    ]
    for model in models:
        agg_sd = _agg(_load_bench_report(results_root, run_id, model, "sql_direct"))
        agg_ex = _agg(_load_bench_report(results_root, run_id, model, "extraction"))
        agg_sg = _agg(_load_bench_report(results_root, run_id, model, "sql_from_gold"))

        def rate(agg: Dict[str, Any], ok_key: str, total_key: str) -> str:
            ok = agg.get(ok_key)
            total = agg.get(total_key)
            if ok is None or total is None or total == 0:
                return "--"
            return f"{ok}/{total} ({ok/total:.0%})"

        lines.append(
            f"| {model} | {rate(agg_sd, 'parse_ok', 'total')} | "
            f"{rate(agg_ex, 'sql_parse_ok', 'sql_scored')} | "
            f"{rate(agg_sg, 'parse_ok', 'total')} |"
        )
    lines.append("")
    lines.append(
        "**Lectura.** Separa *capacidad de seguir el formato* (esta tabla) "
        "de *calidad semántica del SQL* (Tabla A). Un modelo con `parse_ok` "
        "bajo necesita ajustes de infraestructura (grammar, tool_calling, "
        "num_ctx); uno con `parse_ok` alto y macro bajo necesita mejoras de "
        "razonamiento (RAG, ejemplos, fine-tuning)."
    )
    return "\n".join(lines)


def render_ablation(results_root: Path, run_id: str) -> str:
    """Construye el markdown completo de la ablación para §8.6 de la memoria."""
    chunks: List[str] = [
        f"# Ablación capítulo 8 — run `{run_id}`",
        "",
        "Las cinco tablas siguientes resumen las hipótesis H4–H7 del capítulo. "
        "La categoría `ambiguous` se excluye de cualquier macro SQL porque no "
        "tiene SQL gold por diseño (la respuesta correcta es rehusar).",
        "",
        render_ablation_sql_table(results_root, run_id),
        "",
        "## Tabla B — `sql_macro` por categoría (modelos bandera)",
        "",
    ]
    for model in _FLAGSHIP_MODELS:
        chunks.append(render_per_category_table(results_root, run_id, model))
        chunks.append("")
    chunks.append(render_latency_table(results_root, run_id))
    chunks.append("")
    chunks.append(render_intent_subcomponents_table(results_root, run_id))
    chunks.append("")
    chunks.append(render_parse_ok_table(results_root, run_id))
    return "\n".join(chunks)


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Agrega los resultados de eval en tablas.")
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=None,
        help="Identificadores de ejecución a agregar. Por defecto: todas las ejecuciones en --results-root.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=_DEFAULT_RESULTS_ROOT,
        help="Directorio que contiene los árboles de salida por ejecución.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Ruta de salida para el CSV plano (opcional).",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Ruta de salida para las tablas Markdown por benchmark (opcional).",
    )
    parser.add_argument(
        "--ablation",
        type=Path,
        default=None,
        help=(
            "Ruta de salida para las tablas de ablación cross-bench (Tablas A-E "
            "de §8.6 de la memoria). Requiere un único --run-id que contenga "
            "el tripleto extraction / sql_from_gold / sql_direct."
        ),
    )
    args = parser.parse_args(argv)

    run_ids = args.run_ids or _list_runs(args.results_root)
    if not run_ids:
        print(f"[report] no runs found under {args.results_root}", file=sys.stderr)
        return 1

    rows = collect_rows(args.results_root, run_ids)
    if not rows:
        print("[report] no aggregated metrics could be read.", file=sys.stderr)
        return 1

    print(f"[report] aggregated {len(rows)} row(s) from {len(run_ids)} run(s)")
    if args.csv:
        write_csv(rows, args.csv)
        print(f"[report] CSV -> {args.csv}")
    if args.markdown:
        markdown = render_markdown(rows)
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(markdown)
        print(f"[report] Markdown -> {args.markdown}")

    if args.ablation:
        if len(run_ids) != 1:
            print(
                f"[report] --ablation requires exactly one --run-id, "
                f"got {len(run_ids)}: {run_ids}",
                file=sys.stderr,
            )
            return 1
        ablation_md = render_ablation(args.results_root, run_ids[0])
        args.ablation.parent.mkdir(parents=True, exist_ok=True)
        with open(args.ablation, "w", encoding="utf-8") as fh:
            fh.write(ablation_md)
        print(f"[report] Ablation -> {args.ablation}")

    if not args.csv and not args.markdown and not args.ablation:
        # Por defecto: se imprime Markdown a stdout para una inspección rápida.
        print()
        print(render_markdown(rows))

    return 0


if __name__ == "__main__":
    sys.exit(main())
