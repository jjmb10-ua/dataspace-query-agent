"""Benchmark 8.2 — Evaluador de políticas ODRL.

Este benchmark ejercita el núcleo determinista del sistema: el
``PolicyEvaluator`` (``utils/odrl/evaluator.py``). Como no interviene
ningún LLM, es totalmente agnóstico al modelo y reproducible.

Cada caso en ``eval/corpora/odrl_cases.json`` vincula:
  * un patrón de política predefinido de ``utils.odrl.profile.POLICY_PATTERNS``
  * un diccionario AccessClaim sintético
  * una ``Action`` solicitada
y declara la decisión esperada más comprobaciones opcionales de efectos
secundarios (deberes propagados, transformaciones propagadas, claims
faltantes expuestos).

El benchmark reporta:
  * Accuracy global de la decisión.
  * Matriz de confusión entre la ``Decision`` esperada y la real.
  * Accuracy por patrón (cobertura de los patrones predefinidos).
  * Cobertura de side-effects (deberes, transformaciones, missing-claims).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Permite ejecutar como script (``python eval/benchmarks/bench_odrl.py``).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.odrl.actions import Action
from utils.odrl.evaluator import Decision, PolicyEvaluator
from utils.odrl.profile import DataSpaceProfile

_DEFAULT_CASES_PATH = _PROJECT_ROOT / "eval" / "corpora" / "odrl_cases.json"


# ─── Carga de casos ────────────────────────────────────────────────────────────


def load_cases(cases_path: Path = _DEFAULT_CASES_PATH) -> List[Dict[str, Any]]:
    """Lee el fichero de casos curado y devuelve el array ``cases``."""
    with open(cases_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["cases"]


# ─── Ejecución por caso ───────────────────────────────────────────────────────


def _action_from_str(action_str: str) -> Action:
    """Devuelve el miembro del enum ``Action`` para una cadena del vocabulario.

    Recurre a ``Action(action_str)`` para que las cadenas fuera de
    vocabulario (p.ej. typos en el corpus) levanten un ``ValueError``
    informativo.
    """
    return Action(action_str)


def _duty_actions(result) -> List[str]:
    return [duty.action.value for duty in result.applicable_duties]


def _transformation_actions(result) -> List[str]:
    return [trans.action.value for trans in result.required_transformations]


def _check_expectations(
    result, expected: Dict[str, Any]
) -> Dict[str, Any]:
    """Compara ``result`` contra el bloque ``expected`` de un caso.

    Devuelve un dict con:
      passed (bool)             -- veredicto global
      decision_ok (bool)        -- la decisión principal coincidió
      side_effect_failures (list[str]) -- fallos legibles de las comprobaciones
                                          opcionales de duty/transformation/missing
    """
    failures: List[str] = []

    # --- decisión principal ---
    expected_decision = expected["decision"]
    actual_decision = result.decision.value
    decision_ok = actual_decision == expected_decision
    if not decision_ok:
        failures.append(
            f"decision: expected {expected_decision}, got {actual_decision}"
        )

    # --- propagación de deberes ---
    actual_duties = set(_duty_actions(result))
    if "duty_actions" in expected:
        want = set(expected["duty_actions"])
        if actual_duties != want:
            failures.append(
                f"duties exact: expected {sorted(want)}, got {sorted(actual_duties)}"
            )
    if "duty_actions_contains" in expected:
        want = set(expected["duty_actions_contains"])
        missing = want - actual_duties
        if missing:
            failures.append(f"duties contains: missing {sorted(missing)}")

    # --- propagación de transformaciones ---
    actual_trans = set(_transformation_actions(result))
    if "transformation_actions" in expected:
        want = set(expected["transformation_actions"])
        if actual_trans != want:
            failures.append(
                f"transformations exact: expected {sorted(want)}, "
                f"got {sorted(actual_trans)}"
            )
    if "transformation_actions_contains" in expected:
        want = set(expected["transformation_actions_contains"])
        missing = want - actual_trans
        if missing:
            failures.append(
                f"transformations contains: missing {sorted(missing)}"
            )

    # --- claims faltantes expuestos ---
    # Permission.get_missing_claims emite o bien:
    #   - el nombre del operando a secas cuando el claim falta ("purpose"), o
    #   - una cadena descriptiva cuando el claim existe pero no encaja
    #     ("purpose=commercial (requiere isAnyOf ...)").
    # Ambas formas cuentan como exponer el operando a efectos de esta comprobación.
    actual_missing = list(result.missing_claims)

    def _operand_surfaced(operand: str) -> bool:
        prefix = f"{operand}="
        return any(
            entry == operand or entry.startswith(prefix) for entry in actual_missing
        )

    if "missing_claims" in expected:
        want = set(expected["missing_claims"])
        actual_set = set(actual_missing)
        if actual_set != want:
            failures.append(
                f"missing_claims exact: expected {sorted(want)}, "
                f"got {sorted(actual_set)}"
            )
    if "missing_claims_contains" in expected:
        want = set(expected["missing_claims_contains"])
        not_surfaced = {op for op in want if not _operand_surfaced(op)}
        if not_surfaced:
            failures.append(
                f"missing_claims contains: operand(s) not surfaced "
                f"{sorted(not_surfaced)} (actual={actual_missing})"
            )

    # --- bandera de prohibición violada ---
    if expected.get("violated_prohibition") is True:
        if not result.violated_prohibitions:
            failures.append("violated_prohibition: expected at least one, got none")

    return {
        "passed": len(failures) == 0,
        "decision_ok": decision_ok,
        "side_effect_failures": failures,
    }


def _run_single_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """Construye la política, evalúa el caso y devuelve un registro serializable."""
    pattern = case["pattern"]
    asset_id = case["asset_id"]
    action = _action_from_str(case["action"])
    claims = case.get("claims", {})

    policy = DataSpaceProfile.create_policy_from_pattern(
        pattern_name=pattern, asset_id=asset_id
    )
    evaluator = PolicyEvaluator(policy)
    result = evaluator.evaluate(action, claims)

    verdict = _check_expectations(result, case["expected"])

    return {
        "id": case["id"],
        "pattern": pattern,
        "action": case["action"],
        "claims": claims,
        "expected": case["expected"],
        "actual": {
            "decision": result.decision.value,
            "duty_actions": _duty_actions(result),
            "transformation_actions": _transformation_actions(result),
            "missing_claims": list(result.missing_claims),
            "violated_prohibitions": len(result.violated_prohibitions),
        },
        "verdict": verdict,
    }


# ─── Agregación ───────────────────────────────────────────────────────────────


def _aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calcula métricas resumen sobre los registros por caso."""
    total = len(records)
    if total == 0:
        return {"total": 0}

    passed = sum(1 for r in records if r["verdict"]["passed"])
    decision_ok = sum(1 for r in records if r["verdict"]["decision_ok"])

    # Matriz de confusión cadena de decisión esperada -> real
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        confusion[r["expected"]["decision"]][r["actual"]["decision"]] += 1
    confusion_serializable = {k: dict(v) for k, v in confusion.items()}

    # Estadísticas por patrón
    by_pattern: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "decision_ok": 0}
    )
    for r in records:
        bucket = by_pattern[r["pattern"]]
        bucket["total"] += 1
        if r["verdict"]["passed"]:
            bucket["passed"] += 1
        if r["verdict"]["decision_ok"]:
            bucket["decision_ok"] += 1

    # Cobertura de side-effects: cuántos casos declararon una expectativa de
    # side-effect y cuántos de ellos la satisfacen.
    side_effect_counts: Counter = Counter()
    side_effect_passes: Counter = Counter()
    side_effect_keys = (
        "duty_actions",
        "duty_actions_contains",
        "transformation_actions",
        "transformation_actions_contains",
        "missing_claims",
        "missing_claims_contains",
        "violated_prohibition",
    )
    for r in records:
        exp = r["expected"]
        failures_text = " | ".join(r["verdict"]["side_effect_failures"])
        for key in side_effect_keys:
            if key in exp:
                side_effect_counts[key] += 1
                # Si ninguna línea de fallo menciona la clave, cuenta como pass
                if key not in failures_text.replace(
                    "duties", "duty_actions"
                ).replace("transformations", "transformation_actions"):
                    side_effect_passes[key] += 1

    return {
        "total": total,
        "passed": passed,
        "accuracy": round(passed / total, 4),
        "decision_accuracy": round(decision_ok / total, 4),
        "confusion": confusion_serializable,
        "per_pattern": dict(by_pattern),
        "side_effects": {
            key: {
                "checked": side_effect_counts[key],
                "passed": side_effect_passes[key],
            }
            for key in side_effect_keys
            if side_effect_counts[key] > 0
        },
    }


# ─── Punto de entrada público ─────────────────────────────────────────────────


def run_bench(
    cases_path: Path = _DEFAULT_CASES_PATH,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ejecuta el benchmark ODRL y opcionalmente persiste el informe crudo.

    Args:
        cases_path: ruta al fichero de casos.
        output_path: si se indica, el informe completo se escribe ahí como JSON.

    Returns:
        Un diccionario con las claves ``meta``, ``aggregate`` y ``records``.
    """
    cases = load_cases(cases_path)
    records = [_run_single_case(case) for case in cases]
    aggregate = _aggregate(records)

    report = {
        "meta": {
            "benchmark": "odrl",
            "model_agnostic": True,
            "case_count": len(cases),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cases_path": str(cases_path),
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
    """Devuelve un resumen compacto legible."""
    agg = report["aggregate"]
    lines = [
        f"ODRL benchmark | cases={agg['total']} "
        f"passed={agg['passed']} "
        f"accuracy={agg['accuracy']:.2%} "
        f"decision_accuracy={agg['decision_accuracy']:.2%}",
        "",
        "Per pattern:",
    ]
    for pattern, stats in sorted(agg["per_pattern"].items()):
        lines.append(
            f"  {pattern:<24} total={stats['total']:>2} "
            f"passed={stats['passed']:>2} "
            f"decision_ok={stats['decision_ok']:>2}"
        )

    lines.append("")
    lines.append("Confusion (expected -> actual):")
    for expected, row in sorted(agg["confusion"].items()):
        for actual, count in sorted(row.items()):
            marker = " " if expected == actual else "*"
            lines.append(f"  {marker} {expected:<14} -> {actual:<14} {count}")

    failed = [r for r in report["records"] if not r["verdict"]["passed"]]
    if failed:
        lines.append("")
        lines.append(f"Casos fallidos ({len(failed)}):")
        for r in failed:
            reasons = "; ".join(r["verdict"]["side_effect_failures"]) or "?"
            lines.append(f"  - {r['id']}: {reasons}")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 8.2: evaluador ODRL")
    parser.add_argument(
        "--cases",
        type=Path,
        default=_DEFAULT_CASES_PATH,
        help="Ruta al fichero JSON de casos.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta opcional para escribir el informe JSON completo.",
    )
    args = parser.parse_args(argv)

    report = run_bench(cases_path=args.cases, output_path=args.output)
    print(_format_summary(report))
    failures = report["aggregate"]["total"] - report["aggregate"]["passed"]
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
