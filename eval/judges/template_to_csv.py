"""Convierte ``human_template.jsonl`` a un CSV más cómodo de rellenar a mano.

Lee ``--input`` (el JSONL plantilla emitido por bench_dcat_v2) y escribe
``--output`` (un CSV con una fila por pareja (modelo, dataset)). Las cuatro
columnas de anotación quedan vacías para que el humano las rellene con
valores de {yes, no, no: <razón>, ?}.

El script complementario ``csv_to_jsonl.py`` invierte la conversión una
vez rellenado el CSV, produciendo el JSONL canónico que consume el script
de kappa.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = []
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            rows.append({
                "model": e.get("model", ""),
                "package_id": e.get("package_id", ""),
                "predicted_title": e.get("predicted_title", ""),
                "expected_title": e.get("expected_title", ""),
                "title.correct": "",
                "title.concise": "",
                "predicted_description": e.get("predicted_description", ""),
                "expected_description": e.get("expected_description", ""),
                "description.correct": "",
                "description.concise": "",
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "model", "package_id",
                "predicted_title", "expected_title",
                "title.correct", "title.concise",
                "predicted_description", "expected_description",
                "description.correct", "description.concise",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"wrote {len(rows)} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
