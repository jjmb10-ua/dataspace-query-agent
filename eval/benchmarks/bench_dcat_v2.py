"""Benchmark 8.3 v2 — Conformidad DCAT con similitud semántica + juez LLM.

El pipeline ejecuta el catalog agent sobre cada CSV del corpus y compara
contra los metadatos esperados; la capa de scoring se divide en tres:

  1. **Objetiva automática** (en este fichero, sin LLM): BERTScore F1 para
     ``title`` y ``description``, más ``field_f1`` y ``type_accuracy``.
     Macro = media de los cuatro. La forma del informe es estable, así que
     cualquier agregador existente en ``report.py`` la sigue leyendo.

  2. **Juez LLM** (fuera de banda, Modo A): el bench escribe un fichero
     JSONL ``judge_inputs.jsonl`` con una entrada por pareja (modelo,
     dataset), cada entrada con la cabecera del CSV y los metadatos
     JSON-LD predichos. El juez (Claude en este caso) recibe el fichero y
     emite ``judge_outputs.jsonl`` siguiendo el schema de
     ``eval/judges/prompt_dcat_judge.md``.

  3. **Anotación humana**: el bench también escribe
     ``human_annotation_template.jsonl`` con las mismas 40 entradas pero
     con los slots del juez LLM vacíos, para que el operador los rellene
     a mano. Tras poblar ambos ficheros, ``eval/judges/compute_kappa.py``
     calcula el Cohen kappa entre ambos anotadores por criterio.

Esta separación es intencional: solo el paso 1 produce una puntuación
numérica durante la ejecución del bench; los pasos LLM y humano son
posteriores y se validan entre sí.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from catalog_agent import build_graph, CatalogState  # noqa: E402
from eval.judges.dcat_diff_v2 import diff_dcat  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from utils.llm_factory import build_llm, get_model_metadata  # noqa: E402

_DEFAULT_CORPUS_PATH = _PROJECT_ROOT / "eval" / "corpora" / "dcat_corpus.json"
_CSV_SAMPLE_ROWS = 8  # Tamaño del head para la entrada del juez.


def load_corpus(corpus_path: Path = _DEFAULT_CORPUS_PATH) -> List[Dict[str, Any]]:
    with open(corpus_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["datasets"]


def _csv_head(csv_path: Path, n_rows: int = _CSV_SAMPLE_ROWS) -> str:
    """Devuelve las primeras ``n_rows`` filas del CSV como un bloque de texto compacto.

    Se utiliza como ``{csv_sample}`` en el prompt del juez. Robusto ante
    CSVs mal formados (el corpus dadesobertes tiene ficheros con número
    de columnas inconsistente): se intenta primero pandas con opciones
    permisivas, y si pandas sigue rechazándolo se recurre a la lectura
    plana de texto de las primeras líneas. El juez sabe trabajar con
    ambas formas.
    """
    try:
        df = pd.read_csv(
            csv_path,
            nrows=n_rows,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="skip",
            engine="python",
        )
        return df.to_csv(index=False)
    except Exception:  # noqa: BLE001
        # Se recurre al texto plano: primeras n_rows + 1 líneas (cabecera + filas).
        try:
            with open(csv_path, encoding="utf-8", errors="replace") as fh:
                lines = []
                for i, line in enumerate(fh):
                    if i >= n_rows + 1:
                        break
                    lines.append(line.rstrip("\n"))
            return "\n".join(lines)
        except Exception as exc2:  # noqa: BLE001
            return f"<could not read CSV: {type(exc2).__name__}: {exc2}>"


def _run_agent_on_csv(csv_path: Path, dataset_id: str, llm) -> Optional[Dict[str, Any]]:
    """Ejecuta el grafo del catálogo en modo headless y devuelve la salida JSON-LD.

    El grafo persiste el catálogo en ``schemas/catalogs/`` como efecto
    colateral; el bench limpia ese fichero a continuación.
    """
    graph = build_graph(skip_review=True)
    compiled = graph.compile(checkpointer=MemorySaver())

    initial_state: CatalogState = {
        "file_path": str(csv_path),
        "dataset_id": dataset_id,
        "messages": [],
        "raw_columns": [],
        "row_count": 0,
        "sample_rows": [],
        "detected_format": "",
        "catalog": None,
        "catalog_status": "",
        "is_approved": False,
        "iterations": 0,
        "max_iterations": 3,
    }
    config = {"configurable": {"thread_id": f"bench_dcat_v2_{dataset_id}", "llm": llm}}

    final_state: Optional[Dict[str, Any]] = None
    for chunk in compiled.stream(initial_state, config=config, stream_mode="values"):
        final_state = chunk

    if final_state is None:
        return None

    catalog = final_state.get("catalog")
    if not isinstance(catalog, dict):
        return None

    asset_id = catalog.get("@id", "")
    if asset_id:
        candidate = _PROJECT_ROOT / "schemas" / "catalogs" / f"{asset_id}_v1.json"
        if candidate.exists():
            try:
                candidate.unlink()
            except OSError:
                pass
    return catalog


def _run_single_dataset(entry: Dict[str, Any], llm) -> Dict[str, Any]:
    package_id = entry["package_id"]
    csv_path = _PROJECT_ROOT / entry["csv_path"]
    expected = entry["expected"]

    record: Dict[str, Any] = {
        "package_id": package_id,
        "theme": entry.get("theme", "unknown"),
        "label": entry.get("label", ""),
    }

    started = time.perf_counter()
    error: Optional[str] = None
    predicted_catalog: Optional[Dict[str, Any]] = None
    diff_payload: Optional[Dict[str, Any]] = None

    try:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"CSV not found at {csv_path}. "
                "Re-run `python -m eval.tools.scrape_dadesobertes` to repopulate."
            )
        predicted_catalog = _run_agent_on_csv(csv_path, dataset_id=package_id, llm=llm)
        if predicted_catalog is None:
            error = "agent did not produce a catalog"
        else:
            diff = diff_dcat(predicted=predicted_catalog, expected=expected)
            diff_payload = diff.to_dict()
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"

    record["latency_s"] = round(time.perf_counter() - started, 3)
    record["error"] = error
    record["diff"] = diff_payload
    record["predicted_catalog"] = predicted_catalog
    record["predicted_title"] = (predicted_catalog or {}).get("dct:title", "")
    record["predicted_description"] = (predicted_catalog or {}).get("dct:description", "")
    return record


# ─── Agregación ──────────────────────────────────────────────────────────────


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    scored = [r for r in records if r.get("diff") is not None]
    errors = [r for r in records if r.get("error")]

    if not scored:
        return {
            "total": total,
            "scored": 0,
            "errors": len(errors),
            "macro_score_mean": 0.0,
        }

    title_bs = [r["diff"]["title_bertscore"]["f1"] for r in scored]
    desc_bs = [r["diff"]["description_bertscore"]["f1"] for r in scored]
    field_f1 = [r["diff"]["field_match"]["f1"] for r in scored]
    field_recall = [r["diff"]["field_match"]["recall"] for r in scored]
    type_acc = [r["diff"]["type_accuracy"] for r in scored]
    macro = [r["diff"]["macro_score"] for r in scored]
    latencies = [r["latency_s"] for r in records]

    return {
        "total": total,
        "scored": len(scored),
        "errors": len(errors),
        "title_bertscore_f1_mean": round(_mean(title_bs), 4),
        "description_bertscore_f1_mean": round(_mean(desc_bs), 4),
        "field_recall_mean": round(_mean(field_recall), 4),
        "field_f1_mean": round(_mean(field_f1), 4),
        "type_accuracy_mean": round(_mean(type_acc), 4),
        "macro_score_mean": round(_mean(macro), 4),
        "latency_s_mean": round(_mean(latencies), 3),
    }


# ─── Emisión de entradas para juez / plantilla humana ───────────────────────


def _emit_judge_artifacts(
    records: List[Dict[str, Any]],
    model_id: str,
    judge_inputs_path: Path,
    human_template_path: Path,
    corpus_index: Dict[str, Dict[str, Any]],
) -> None:
    """Añade una entrada por (modelo, dataset) a ambos ficheros jsonl.

    ``judge_inputs.jsonl``    — bundle de entrada para el paso del juez LLM (Modo A).
    ``human_template.jsonl``  — slots de anotación vacíos para rellenar a mano.

    Ambos se escriben en modo append para que llamar a esta función por cada
    modelo de la matriz acumule el corpus completo de 40 entradas en una
    única pareja de ficheros.
    """
    judge_inputs_path.parent.mkdir(parents=True, exist_ok=True)
    human_template_path.parent.mkdir(parents=True, exist_ok=True)

    with open(judge_inputs_path, "a", encoding="utf-8") as fh_judge, \
         open(human_template_path, "a", encoding="utf-8") as fh_human:
        for r in records:
            pkg = r["package_id"]
            entry = corpus_index.get(pkg, {})
            csv_rel = entry.get("csv_path", "")
            csv_abs = _PROJECT_ROOT / csv_rel
            csv_sample = _csv_head(csv_abs) if csv_abs.exists() else "<missing>"

            predicted_meta_min = {
                "dct:title": r.get("predicted_title", ""),
                "dct:description": r.get("predicted_description", ""),
            }

            judge_entry = {
                "model": model_id,
                "package_id": pkg,
                "theme": r.get("theme", "unknown"),
                "csv_sample": csv_sample,
                "predicted_metadata": predicted_meta_min,
            }
            fh_judge.write(json.dumps(judge_entry, ensure_ascii=False) + "\n")

            human_entry = {
                "model": model_id,
                "package_id": pkg,
                "predicted_title": r.get("predicted_title", ""),
                "predicted_description": r.get("predicted_description", ""),
                "expected_title": entry.get("expected", {}).get("title", ""),
                "expected_description": entry.get("expected", {}).get("description", ""),
                "title": {"correct": "", "concise": ""},
                "description": {"correct": "", "concise": ""},
            }
            fh_human.write(json.dumps(human_entry, ensure_ascii=False) + "\n")


# ─── Punto de entrada público ────────────────────────────────────────────────


def run_bench(
    model_id: Optional[str] = None,
    corpus_path: Path = _DEFAULT_CORPUS_PATH,
    output_path: Optional[Path] = None,
    package_ids: Optional[List[str]] = None,
    limit: Optional[int] = None,
    judge_inputs_path: Optional[Path] = None,
    human_template_path: Optional[Path] = None,
) -> Dict[str, Any]:
    entries = load_corpus(corpus_path)
    if package_ids:
        wanted = set(package_ids)
        entries = [e for e in entries if e["package_id"] in wanted]
        if not entries:
            raise ValueError(f"No package_ids from the corpus match {package_ids}")
    if limit is not None:
        entries = entries[:limit]

    llm = build_llm(model_id)
    model_meta = get_model_metadata(model_id)

    records: List[Dict[str, Any]] = []
    for entry in entries:
        rec = _run_single_dataset(entry, llm)
        records.append(rec)
        pkg = rec["package_id"]
        lat = rec["latency_s"]
        if rec.get("error"):
            print(f"[bench_dcat_v2] {pkg}  ERR {lat:.1f}s  {rec['error']}", flush=True)
        else:
            d = rec["diff"]
            print(
                f"[bench_dcat_v2] {pkg}  t={lat:.1f}s  macro={d['macro_score']:.2f} "
                f"title_bs={d['title_bertscore']['f1']:.2f} "
                f"desc_bs={d['description_bertscore']['f1']:.2f} "
                f"field_f1={d['field_match']['f1']:.2f} "
                f"type_acc={d['type_accuracy']:.2f}",
                flush=True,
            )

    aggregate = _aggregate(records)

    # Si se invoca a través del runner unificado, ``output_path`` está fijado
    # pero los dos paths de artefactos del juez no. Se derivan de la raíz de
    # la ejecución para que todos los modelos de la matriz se acumulen en la
    # misma pareja de ficheros JSONL
    # (``<run_id>/judge_inputs.jsonl`` y ``<run_id>/human_template.jsonl``).
    if (judge_inputs_path is None or human_template_path is None) and output_path is not None:
        run_root = output_path.parent.parent
        if judge_inputs_path is None:
            judge_inputs_path = run_root / "judge_inputs.jsonl"
        if human_template_path is None:
            human_template_path = run_root / "human_template.jsonl"

    if judge_inputs_path is not None and human_template_path is not None:
        corpus_index = {e["package_id"]: e for e in load_corpus(corpus_path)}
        _emit_judge_artifacts(
            records, model_meta["id"],
            judge_inputs_path, human_template_path,
            corpus_index,
        )

    report = {
        "meta": {
            "benchmark": "dcat_v2",
            "model_agnostic": False,
            "model_id": model_meta["id"],
            "model_metadata": model_meta,
            "case_count": len(entries),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_path": str(corpus_path),
            "judge_backend": "bertscore:xlm-roberta-large",
            "notes": (
                "DCAT v2: similitud semántica vía BERTScore (xlm-roberta-large) "
                "sustituye al Jaccard sobre token-sets. Las dimensiones "
                "subjetivas (correct / concise) se evalúan por separado por "
                "el juez LLM (ver prompt_dcat_judge.md) y el anotador humano; "
                "el Cohen kappa entre ambos lo calcula eval/judges/compute_kappa.py."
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
    return (
        f"DCAT v2 benchmark | model={meta['model_id']} "
        f"cases={agg['total']} scored={agg['scored']} errors={agg['errors']}\n"
        f"  macro_score={agg.get('macro_score_mean', 0.0):.2%}  "
        f"title_bs={agg.get('title_bertscore_f1_mean', 0.0):.2%}  "
        f"desc_bs={agg.get('description_bertscore_f1_mean', 0.0):.2%}  "
        f"field_f1={agg.get('field_f1_mean', 0.0):.2%}  "
        f"type_acc={agg.get('type_accuracy_mean', 0.0):.2%}\n"
        f"  latency_mean={agg.get('latency_s_mean', 0.0):.2f}s"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 8.3 v2: DCAT semantic")
    parser.add_argument("--model", default=None)
    parser.add_argument("--corpus", type=Path, default=_DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--package-ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--judge-inputs", type=Path, default=None,
                        help="Añade los bundles de entrada del juez a este JSONL.")
    parser.add_argument("--human-template", type=Path, default=None,
                        help="Añade slots vacíos de anotación humana a este JSONL.")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    import logging
    from utils.logging_config import set_console_level
    set_console_level(logging.DEBUG if args.debug else logging.INFO)

    report = run_bench(
        model_id=args.model,
        corpus_path=args.corpus,
        output_path=args.output,
        package_ids=args.package_ids,
        limit=args.limit,
        judge_inputs_path=args.judge_inputs,
        human_template_path=args.human_template,
    )
    print(_format_summary(report))
    return 0 if report["aggregate"]["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
