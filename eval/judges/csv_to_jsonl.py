"""Inverso de ``template_to_csv.py``: toma el CSV editado por humanos y produce
el ``human_annotations.jsonl`` canónico que consume ``compute_kappa.py``.

Validación: cada celda de anotación debe ser una cadena no vacía que
empieza por uno de {yes, no, ?}. Las celdas vacías, typos o cualquier otra
cosa disparan un aviso por stderr y la celda se escribe tal cual para que
el humano pueda ver lo que quiso decir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd


_VALID_MODELS = {"llama3.1", "llama3.2", "gemma4", "qwen3"}


def _validate(value: str, where: str) -> str:
    v = (value or "").strip()
    if not v:
        print(f"[warn] empty cell at {where}", file=sys.stderr)
        return ""
    low = v.lower()
    if low.startswith("yes") or low.startswith("no") or low.startswith("?"):
        return v
    print(f"[warn] unexpected value at {where}: {v!r}", file=sys.stderr)
    return v


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    # Autodetección del delimitador a partir de la cabecera. Excel en locale
    # español reescribe los CSV con ';', el CSV plano usa ','. pandas con
    # quoting='"' tolera saltos de línea dentro de descripciones entre comillas.
    with open(args.input, encoding="utf-8-sig") as fh:
        header_line = fh.readline()
    delim = ";" if header_line.count(";") > header_line.count(",") else ","
    print(f"[info] detected delimiter: {delim!r}", file=sys.stderr)

    df = pd.read_csv(
        args.input,
        sep=delim,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        engine="python",
    )

    # Se descartan filas que no corresponden a una anotación real
    # (modelo, dataset). Excel puede dejar continuaciones rotas cuando las
    # descripciones contienen saltos de línea y las comillas se gestionan
    # mal en ciclos de guardar/recargar.
    before = len(df)
    df = df[df["model"].str.strip().isin(_VALID_MODELS)].copy()
    df = df.drop_duplicates(subset=["model", "package_id"], keep="first")
    print(f"[info] kept {len(df)}/{before} rows after filtering", file=sys.stderr)

    out_lines = []
    for _, row in df.iterrows():
        where = f"{row.get('model','')}/{row.get('package_id','')}"
        entry = {
            "model": row.get("model", ""),
            "package_id": row.get("package_id", ""),
            "title": {
                "correct": _validate(row.get("title.correct", ""), where + " title.correct"),
                "concise": _validate(row.get("title.concise", ""), where + " title.concise"),
            },
            "description": {
                "correct": _validate(row.get("description.correct", ""), where + " description.correct"),
                "concise": _validate(row.get("description.concise", ""), where + " description.concise"),
            },
        }
        out_lines.append(json.dumps(entry, ensure_ascii=False))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for line in out_lines:
            fh.write(line + "\n")
    print(f"wrote {len(out_lines)} entries -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
