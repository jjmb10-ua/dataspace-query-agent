"""CLI unificado para ejecutar uno o más benchmarks contra uno o más modelos.

Ejemplos de uso
---------------
Ejecutar la suite agnóstica al modelo (no requiere Ollama)::

    python -m eval.runner --benchmarks odrl types

Ejecutar la suite completa sobre una lista curada de modelos::

    python -m eval.runner \
        --benchmarks all \
        --models llama3.1 llama4-scout qwen3-14b gemma4-9b

Cada pareja (modelo, benchmark) escribe un informe JSON en
``eval/results/<run_id>/<model_id>/<bench>.json``. Los benchmarks agnósticos
al modelo (``odrl``, ``types``) escriben una sola vez bajo el id de modelo
sintético ``_model_agnostic_``.

El runner NO agrega resultados entre modelos — esa es tarea de
``eval/report.py``, que carga los JSON por ejecución y construye las tablas
comparativas del capítulo 8 de la memoria.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.llm_factory import list_models  # noqa: E402

# ─── Registro de benchmarks ───────────────────────────────────────────────────


BENCHMARK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "odrl": {
        "module": "eval.benchmarks.bench_odrl",
        "model_dependent": False,
        "section": "8.2",
        "description": "Evaluador de políticas ODRL (determinista, agnóstico al modelo).",
    },
    "types": {
        "module": "eval.benchmarks.bench_types",
        "model_dependent": False,
        "section": "8.1",
        "description": "Inferencia de tipo de columna (determinista, agnóstico al modelo).",
    },
    "dcat": {
        "module": "eval.benchmarks.bench_dcat_v2",
        "model_dependent": True,
        "section": "8.3",
        "description": "Conformidad DCAT: BERTScore semántico + entradas para juez LLM.",
    },
    "sql_direct": {
        "module": "eval.benchmarks.bench_sql_direct",
        "model_dependent": True,
        "section": "8.5",
        "description": "NL->SQL directo (ablación de 8.4 sin ADaS).",
    },
    "extraction": {
        "module": "eval.benchmarks.bench_extraction",
        "model_dependent": True,
        "section": "8.4",
        "description": "Extracción NL -> ADaS + planificación SQL (end-to-end).",
    },
    "sql_from_gold": {
        "module": "eval.benchmarks.bench_sql_from_gold",
        "model_dependent": True,
        "section": "8.4b",
        "description": "Techo del planificador SQL desde ADaS gold (ablación de 8.4).",
    },
}

_MODEL_AGNOSTIC_BUCKET = "_model_agnostic_"


# ─── Núcleo del runner ────────────────────────────────────────────────────────


def _resolve_benchmarks(selected: List[str]) -> List[str]:
    """Expande el atajo ``all`` y valida los nombres."""
    if "all" in selected:
        return list(BENCHMARK_REGISTRY.keys())
    unknown = [b for b in selected if b not in BENCHMARK_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown benchmark(s): {unknown}. "
            f"Available: {list(BENCHMARK_REGISTRY.keys())}"
        )
    return selected


def _resolve_models(selected: Optional[List[str]]) -> List[str]:
    """Valida los model ids solicitados contra el registro.

    Los ids desconocidos se toleran (la LLM factory acepta tags Ollama
    directos también); solo se emite un aviso para que se detecten typos.
    """
    if not selected:
        return []
    registered = set(list_models())
    for m in selected:
        if m not in registered:
            print(
                f"[runner] warning: model_id '{m}' is not declared in "
                f"eval/models.yaml; will be passed to Ollama verbatim.",
                file=sys.stderr,
            )
    return selected


def _import_bench(name: str):
    info = BENCHMARK_REGISTRY[name]
    return importlib.import_module(info["module"])


def _output_path(
    results_root: Path,
    run_id: str,
    model_bucket: str,
    bench_name: str,
) -> Path:
    return results_root / run_id / model_bucket / f"{bench_name}.json"


def _run_one(
    bench_name: str,
    model_id: Optional[str],
    results_root: Path,
    run_id: str,
) -> Dict[str, Any]:
    """Invoca un único benchmark y devuelve un registro de estado compacto."""
    info = BENCHMARK_REGISTRY[bench_name]
    bucket = model_id if info["model_dependent"] and model_id else _MODEL_AGNOSTIC_BUCKET
    out_path = _output_path(results_root, run_id, bucket, bench_name)

    started = time.perf_counter()
    status: Dict[str, Any] = {
        "benchmark": bench_name,
        "section": info["section"],
        "model_id": model_id if info["model_dependent"] else None,
        "model_dependent": info["model_dependent"],
        "output": str(out_path),
    }

    try:
        module = _import_bench(bench_name)
    except ImportError as exc:
        status.update(
            ok=False,
            elapsed_s=0.0,
            error=f"benchmark module not implemented yet: {exc}",
        )
        return status

    if not hasattr(module, "run_bench"):
        status.update(
            ok=False,
            elapsed_s=0.0,
            error="benchmark module missing run_bench() entry point",
        )
        return status

    try:
        # Se construyen los kwargs de forma adaptativa: los benches dependientes
        # de modelo deben recibir ``model_id``; los agnósticos no lo necesitan.
        kwargs: Dict[str, Any] = {"output_path": out_path}
        if info["model_dependent"]:
            kwargs["model_id"] = model_id
        report = module.run_bench(**kwargs)
        elapsed = time.perf_counter() - started

        agg = report.get("aggregate", {}) if isinstance(report, dict) else {}
        status.update(
            ok=True,
            elapsed_s=round(elapsed, 2),
            summary={
                k: agg[k]
                for k in ("total", "passed", "accuracy", "macro_f1", "decision_accuracy")
                if k in agg
            },
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - started
        status.update(
            ok=False,
            elapsed_s=round(elapsed, 2),
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(limit=4),
        )

    return status


# ─── Orquestación ─────────────────────────────────────────────────────────────


def run(
    benchmarks: List[str],
    models: Optional[List[str]] = None,
    results_root: Optional[Path] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Ejecuta los benchmarks solicitados y escribe salidas por (modelo, bench).

    Devuelve un dict manifiesto que describe la ejecución (timestamp,
    benchmarks solicitados, modelos solicitados y estado por ejecución).
    """
    benchmarks = _resolve_benchmarks(benchmarks)
    models = _resolve_models(models)
    results_root = results_root or (_PROJECT_ROOT / "eval" / "results")
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    print(
        f"[runner] run_id={run_id} benchmarks={benchmarks} models={models or '[]'}"
    )

    statuses: List[Dict[str, Any]] = []

    for bench_name in benchmarks:
        info = BENCHMARK_REGISTRY[bench_name]
        if info["model_dependent"]:
            if not models:
                print(
                    f"[runner] skipping '{bench_name}' (model-dependent) "
                    f"because --models was not provided."
                )
                statuses.append(
                    {
                        "benchmark": bench_name,
                        "section": info["section"],
                        "model_dependent": True,
                        "ok": False,
                        "error": "no --models passed",
                    }
                )
                continue
            for model_id in models:
                print(f"[runner] [{bench_name} | {model_id}] running...")
                status = _run_one(bench_name, model_id, results_root, run_id)
                _print_status(status)
                statuses.append(status)
        else:
            print(f"[runner] [{bench_name}] running (model-agnostic)...")
            status = _run_one(bench_name, None, results_root, run_id)
            _print_status(status)
            statuses.append(status)

    manifest = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmarks": benchmarks,
        "models": models,
        "statuses": statuses,
    }

    manifest_path = results_root / run_id / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"[runner] manifest written -> {manifest_path}")

    return manifest


def _print_status(status: Dict[str, Any]) -> None:
    badge = "OK " if status.get("ok") else "ERR"
    bench = status["benchmark"]
    model = status.get("model_id") or "-"
    elapsed = status.get("elapsed_s", 0.0)
    summary = status.get("summary") or {}
    pretty = " ".join(f"{k}={v}" for k, v in summary.items())
    extra = pretty or status.get("error", "")
    print(f"    {badge} {bench:<11} model={model:<14} t={elapsed:>6.2f}s  {extra}")


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Runner de evaluación para el capítulo 8 de la memoria."
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["all"],
        help=(
            "Nombres de benchmarks a ejecutar. 'all' equivale a cada entrada de "
            f"BENCHMARK_REGISTRY: {list(BENCHMARK_REGISTRY.keys())}."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help=(
            "Identificadores de modelo (declarados en eval/models.yaml o tags "
            "Ollama directos). Obligatorio para benchmarks dependientes de "
            "modelo; ignorado en los deterministas."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Identificador de ejecución opcional (por defecto: timestamp actual).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Lista los benchmarks disponibles y termina.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Muestra logs DEBUG en consola (p.ej. el volcado del contexto del "
            "catálogo). Por defecto el runner mantiene la consola en INFO para "
            "que las líneas de progreso por bench sigan legibles; el trace "
            "DEBUG completo siempre se escribe a utils/logs/run_<timestamp>.log."
        ),
    )

    args = parser.parse_args(argv)

    # Los CLI individuales de bench (bench_extraction, bench_sql_direct, …)
    # silencian DEBUG en consola desde su propio ``main()``. Cuando el runner
    # es el punto de entrada, ``run_bench()`` se llama directamente sin pasar
    # por esos CLIs, así que se aplica aquí el mismo switch de nivel de consola.
    import logging
    from utils.logging_config import set_console_level
    set_console_level(logging.DEBUG if args.debug else logging.INFO)

    if args.list:
        for name, info in BENCHMARK_REGISTRY.items():
            tag = "(agnóstico)" if not info["model_dependent"] else "(por modelo)"
            print(f"  {name:<12} {info['section']:<5} {tag}  {info['description']}")
        return 0

    manifest = run(
        benchmarks=args.benchmarks,
        models=args.models,
        run_id=args.run_id,
    )

    failures = sum(1 for s in manifest["statuses"] if not s.get("ok"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
