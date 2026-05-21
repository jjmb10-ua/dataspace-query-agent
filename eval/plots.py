"""Generador de figuras PNG para los informes de benchmark.

Consume los ficheros JSON por (modelo, benchmark) que escribe ``eval.runner``
y produce PNGs matplotlib/seaborn listos para incluir en la memoria. El
script es de solo lectura respecto a los informes JSON.

Figuras producidas (cuando existen los datos fuente):

  * **8.1 types**       — matriz de confusión (heatmap) + barras F1 por tipo.
  * **8.2 odrl**        — accuracy por patrón de política ODRL.
  * **8.3 dcat**        — tasa de acierto por campo (binaria + Jaccard) para
                          un modelo; comparación cross-modelo si hay varias.
  * **8.4 extraction**  — macro_f1 de intent + macro SQL por modelo, más
                          macro_f1 desglosado por categoría de consulta.
  * **8.5 sql_direct**  — el mismo macro SQL para la ablación.
  * **8.4 vs 8.5**      — comparación de ablación (la figura que necesita la
                          memoria para justificar la capa ADaS).
  * **latencia**        — latencia media por consulta / dataset por modelo
                          en todos los benches dependientes de LLM.

Uso::

    python -m eval.plots --run-ids baseline_post_fix baseline_dcat_llama31_soft
    python -m eval.plots --run-ids <ID>... --output eval/results/_plots/
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless: no requiere Tk / Qt
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_RESULTS_ROOT = _PROJECT_ROOT / "eval" / "results"

_DPI = 150
_FIGSIZE_WIDE = (11, 6)
_FIGSIZE_TALL = (8, 6)
_FIGSIZE_SQUARE = (7, 6)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


# ─── Carga ────────────────────────────────────────────────────────────────────


def _load_manifest(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = run_dir / "manifest.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_report(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _collect_reports(results_root: Path, run_ids: List[str]) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
    """Devuelve {bench_name: [(model_id, report), …]} para las ejecuciones dadas."""
    grouped: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for run_id in run_ids:
        run_dir = results_root / run_id
        manifest = _load_manifest(run_dir)
        if manifest is None:
            print(f"[plots] warning: no manifest at {run_dir}", file=sys.stderr)
            continue
        for status in manifest.get("statuses", []):
            if not status.get("ok"):
                continue
            output_path = Path(status.get("output", ""))
            report = _load_report(output_path)
            if report is None:
                continue
            bench = status["benchmark"]
            model = status.get("model_id") or "_agnostic_"
            grouped[bench].append((model, report))
    return grouped


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _save(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] -> {output_path.relative_to(_PROJECT_ROOT)}")


def _annotate_bars(ax: plt.Axes, fmt: str = "{:.2%}") -> None:
    for patch in ax.patches:
        height = patch.get_height()
        if not np.isfinite(height):
            continue
        ax.annotate(
            fmt.format(height),
            (patch.get_x() + patch.get_width() / 2, height),
            ha="center", va="bottom", fontsize=9, xytext=(0, 2),
            textcoords="offset points",
        )


# ─── 8.1 types ────────────────────────────────────────────────────────────────


def plot_types_confusion(report: Dict[str, Any], output_path: Path) -> None:
    confusion = report["aggregate"].get("confusion", {})
    if not confusion:
        return

    all_types = sorted(set(confusion.keys()) | {a for row in confusion.values() for a in row})
    n = len(all_types)
    matrix = np.zeros((n, n), dtype=int)
    for i, expected in enumerate(all_types):
        for j, actual in enumerate(all_types):
            matrix[i, j] = confusion.get(expected, {}).get(actual, 0)

    fig, ax = plt.subplots(figsize=_FIGSIZE_SQUARE)
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=all_types, yticklabels=all_types,
        cbar_kws={"label": "casos"}, ax=ax,
    )
    ax.set_xlabel("Tipo predicho")
    ax.set_ylabel("Tipo esperado")
    ax.set_title(f"8.1 · Inferencia de tipos — matriz de confusión\n({report['aggregate']['total']} columnas, accuracy {report['aggregate']['accuracy']:.0%})")
    _save(fig, output_path)


def plot_types_per_type(report: Dict[str, Any], output_path: Path) -> None:
    per_type = report["aggregate"].get("per_type", {})
    if not per_type:
        return
    types = sorted(per_type.keys())
    f1 = [per_type[t]["f1"] for t in types]
    support = [per_type[t]["support"] for t in types]

    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    bars = ax.bar(types, f1, color=sns.color_palette("crest", n_colors=len(types)))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_xlabel("Tipo")
    ax.set_title("8.1 · F1 por tipo de columna (con número de casos en cada barra)")
    for bar, s, score in zip(bars, support, f1):
        ax.annotate(
            f"n={s}\n{score:.2f}",
            (bar.get_x() + bar.get_width() / 2, score),
            ha="center", va="bottom", fontsize=9, xytext=(0, 2),
            textcoords="offset points",
        )
    _save(fig, output_path)


# ─── 8.2 odrl ────────────────────────────────────────────────────────────────


def plot_odrl_per_pattern(report: Dict[str, Any], output_path: Path) -> None:
    per_pattern = report["aggregate"].get("per_pattern", {})
    if not per_pattern:
        return
    patterns = sorted(per_pattern.keys())
    totals = [per_pattern[p]["total"] for p in patterns]
    passed = [per_pattern[p]["passed"] for p in patterns]
    acc = [p / t if t else 0 for p, t in zip(passed, totals)]

    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    ax.bar(patterns, acc, color=sns.color_palette("flare", n_colors=len(patterns)))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Patrón de política ODRL")
    ax.set_title(f"8.2 · ODRL — accuracy por patrón ({report['aggregate']['total']} casos, decision_acc {report['aggregate']['decision_accuracy']:.0%})")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for x, (a, t) in enumerate(zip(acc, totals)):
        ax.annotate(
            f"{a:.0%}\n(n={t})",
            (x, a),
            ha="center", va="bottom", fontsize=9, xytext=(0, 2),
            textcoords="offset points",
        )
    _save(fig, output_path)


# ─── 8.3 dcat ────────────────────────────────────────────────────────────────


def plot_dcat_macro_components(reports: List[Tuple[str, Dict[str, Any]]], output_path: Path) -> None:
    """Vista de cuatro indicadores del bench 8.3 × modelo.

    Solo se grafican los cuatro indicadores que contribuyen al macro. Las
    banderas informativas de cobertura (license/publisher/format/dates)
    viven en el dict ``coverage`` de cada registro y se exponen por el
    pretty-printer del bench en lugar de sobrecargar la figura.
    """
    if not reports:
        return
    metric_keys = [
        ("title_jaccard_mean", "Title Jaccard"),
        ("description_jaccard_mean", "Desc Jaccard"),
        ("field_f1_mean", "Field F1"),
        ("type_accuracy_mean", "Type accuracy"),
        ("macro_score_mean", "Macro score"),
    ]
    models = [m for m, _ in reports]
    n_models = len(models)
    n_metrics = len(metric_keys)
    x = np.arange(n_metrics)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    palette = sns.color_palette("muted", n_colors=n_models)
    for i, (model, rep) in enumerate(reports):
        agg = rep["aggregate"]
        values = [agg.get(k, 0.0) for k, _ in metric_keys]
        bars = ax.bar(x + i * width - (n_models - 1) * width / 2, values, width,
                      label=model, color=palette[i])
        for bar, v in zip(bars, values):
            ax.annotate(f"{v:.0%}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8,
                        xytext=(0, 2), textcoords="offset points")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys], rotation=15)
    ax.set_title("8.3 · DCAT — indicadores del macro por modelo")
    if n_models > 1:
        ax.legend(loc="upper left")
    _save(fig, output_path)


# ─── 8.4 extraction ──────────────────────────────────────────────────────────


def plot_extraction_macro(reports: List[Tuple[str, Dict[str, Any]]], output_path: Path) -> None:
    """macro_f1 del intent + macro SQL en paralelo por modelo."""
    if not reports:
        return
    models = [m for m, _ in reports]
    intent_macro = [r["aggregate"].get("macro_f1", 0.0) for _, r in reports]
    sql_macro = [r["aggregate"].get("sql_macro_score_mean", 0.0) for _, r in reports]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    ax.bar(x - width / 2, intent_macro, width, label="ADaSIntent macro F1", color=sns.color_palette("muted")[0])
    ax.bar(x + width / 2, sql_macro, width, label="SQL macro (AST)", color=sns.color_palette("muted")[1])
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_title("8.4 · NL → ADaS → SQL — macro por componente y modelo")
    ax.legend()
    _annotate_bars(ax)
    _save(fig, output_path)


def plot_extraction_per_category(report: Dict[str, Any], output_path: Path) -> None:
    """macro F1 del intent por categoría de consulta (simple/temporal/…)."""
    per_cat = report["aggregate"].get("per_category", {})
    if not per_cat:
        return
    cats = sorted(per_cat.keys())
    macro = [per_cat[c].get("macro_f1_mean") or 0.0 for c in cats]
    totals = [per_cat[c]["total"] for c in cats]

    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    bars = ax.bar(cats, macro, color=sns.color_palette("crest", n_colors=len(cats)))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro F1 sobre ADaSIntent")
    ax.set_xlabel("Categoría de consulta")
    ax.set_title(f"8.4 · ADaSIntent — macro F1 por categoría (modelo {report['meta']['model_id']})")
    for bar, v, t in zip(bars, macro, totals):
        ax.annotate(f"{v:.2f}\n(n={t})",
                    (bar.get_x() + bar.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2),
                    textcoords="offset points")
    _save(fig, output_path)


# ─── 8.5 sql_direct + ablation 8.4 vs 8.5 ────────────────────────────────────


def plot_sql_ablation(
    extraction_reports: List[Tuple[str, Dict[str, Any]]],
    sql_direct_reports: List[Tuple[str, Dict[str, Any]]],
    output_path: Path,
) -> None:
    """Comparativa ADaS vs directo: macro SQL en paralelo por modelo.

    Esta es la figura principal de la ablación: si las barras son similares
    la capa ADaS no se justifica por calidad del SQL; si 8.4 > 8.5 sí.
    """
    if not extraction_reports and not sql_direct_reports:
        return
    by_model_e = {m: r for m, r in extraction_reports}
    by_model_d = {m: r for m, r in sql_direct_reports}
    models = sorted(set(by_model_e) | set(by_model_d))
    via_adas = [by_model_e.get(m, {}).get("aggregate", {}).get("sql_macro_score_mean", 0.0) for m in models]
    direct = [by_model_d.get(m, {}).get("aggregate", {}).get("sql_macro_score_mean", 0.0) for m in models]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    ax.bar(x - width / 2, via_adas, width, label="8.4 · vía ADaS (intent → SQL)",
           color=sns.color_palette("muted")[0])
    ax.bar(x + width / 2, direct, width, label="8.5 · directo (NL → SQL)",
           color=sns.color_palette("muted")[3])
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("SQL macro (AST)")
    ax.set_title("Ablación · ¿aporta ADaS calidad al SQL? (corpus común, 31 queries con SQL gold)")
    ax.legend()
    _annotate_bars(ax)
    _save(fig, output_path)


def plot_latency_comparison(
    extraction_reports: List[Tuple[str, Dict[str, Any]]],
    sql_direct_reports: List[Tuple[str, Dict[str, Any]]],
    output_path: Path,
) -> None:
    """Latencia media por consulta para 8.4 vs 8.5 por modelo."""
    if not extraction_reports and not sql_direct_reports:
        return
    by_model_e = {m: r for m, r in extraction_reports}
    by_model_d = {m: r for m, r in sql_direct_reports}
    models = sorted(set(by_model_e) | set(by_model_d))
    lat_e = [by_model_e.get(m, {}).get("aggregate", {}).get("latency_s_mean", 0.0) for m in models]
    lat_d = [by_model_d.get(m, {}).get("aggregate", {}).get("latency_s_mean", 0.0) for m in models]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    ax.bar(x - width / 2, lat_e, width, label="8.4 · vía ADaS",
           color=sns.color_palette("muted")[0])
    ax.bar(x + width / 2, lat_d, width, label="8.5 · directo",
           color=sns.color_palette("muted")[3])
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Latencia media (s/consulta)")
    ax.set_title("Ablación · coste temporal de añadir ADaSIntent")
    ax.legend()
    for patch in ax.patches:
        h = patch.get_height()
        if h > 0:
            ax.annotate(f"{h:.1f}s",
                        (patch.get_x() + patch.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 2),
                        textcoords="offset points")
    _save(fig, output_path)


# ─── Dispatch ─────────────────────────────────────────────────────────────────


def generate_all(grouped: Dict[str, List[Tuple[str, Dict[str, Any]]]], output_dir: Path) -> None:
    # 8.1 types
    for model, rep in grouped.get("types", []):
        slug = model if model != "_agnostic_" else "agnostic"
        plot_types_confusion(rep, output_dir / f"8_1_types_confusion_{slug}.png")
        plot_types_per_type(rep, output_dir / f"8_1_types_per_type_{slug}.png")

    # 8.2 odrl
    for model, rep in grouped.get("odrl", []):
        slug = model if model != "_agnostic_" else "agnostic"
        plot_odrl_per_pattern(rep, output_dir / f"8_2_odrl_per_pattern_{slug}.png")

    # 8.3 dcat
    if grouped.get("dcat"):
        plot_dcat_macro_components(grouped["dcat"], output_dir / "8_3_dcat_macro_components.png")

    # 8.4 extraction
    if grouped.get("extraction"):
        plot_extraction_macro(grouped["extraction"], output_dir / "8_4_extraction_macro.png")
        for model, rep in grouped["extraction"]:
            plot_extraction_per_category(rep, output_dir / f"8_4_extraction_per_category_{model}.png")

    # 8.5 sql_direct + ablation
    if grouped.get("extraction") or grouped.get("sql_direct"):
        plot_sql_ablation(
            grouped.get("extraction", []),
            grouped.get("sql_direct", []),
            output_dir / "8_5_sql_ablation_macro.png",
        )
        plot_latency_comparison(
            grouped.get("extraction", []),
            grouped.get("sql_direct", []),
            output_dir / "8_5_sql_ablation_latency.png",
        )


# ─── CLI ──────────────────────────────────────────────────────────────────────


def _discover_runs(results_root: Path) -> List[str]:
    if not results_root.exists():
        return []
    return sorted(
        p.name for p in results_root.iterdir()
        if p.is_dir() and (p / "manifest.json").exists()
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PNG figures from benchmark JSON reports.")
    parser.add_argument(
        "--run-ids", nargs="+", default=None,
        help="Run ids to plot. Default: all runs under --results-root.",
    )
    parser.add_argument(
        "--results-root", type=Path, default=_DEFAULT_RESULTS_ROOT,
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output directory for PNGs. Default: <results-root>/_plots/.",
    )
    args = parser.parse_args(argv)

    run_ids = args.run_ids or _discover_runs(args.results_root)
    if not run_ids:
        print(f"[plots] no runs found under {args.results_root}", file=sys.stderr)
        return 1

    grouped = _collect_reports(args.results_root, run_ids)
    if not any(grouped.values()):
        print("[plots] no readable reports across the given runs.", file=sys.stderr)
        return 1

    output_dir = args.output or (args.results_root / "_plots")
    print(f"[plots] runs: {run_ids}")
    print(f"[plots] benches with data: {sorted(grouped.keys())}")
    print(f"[plots] output dir: {output_dir}")
    generate_all(grouped, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
