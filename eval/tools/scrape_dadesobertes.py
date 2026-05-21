"""Scraper one-shot que construye el corpus del benchmark 8.3 desde dadesobertes.gva.es.

Qué hace
--------
Dada una lista de ``package_id`` CKAN (curada a mano en
``eval/corpora/dcat_corpus.json``), el scraper descarga tres artefactos
por dataset desde el portal:

  * El JSON-LD oficial DCAT (``/dataset/{id}.jsonld``).
  * El JSON de CKAN ``package_show``.
  * El primer recurso CSV del paquete.

Después extrae el subconjunto mínimo de campos que el bench evalúa
(``title``, ``description``, ``fields``) y escribe un fichero de corpus
**normalizado** con los valores esperados listos para comparar. La lista
``fields`` se deriva localmente del CSV usando ``pandas.read_csv`` más
``utils.type_inference.infer_column_type``, porque el portal no publica
el schema en su respuesta DCAT.

El CSV se mantiene en disco en ``eval/corpora/dcat_downloads/<id>/data.csv``
porque el benchmark sigue necesitando alimentarlo al catalog agent. El
JSON-LD DCAT y el payload CKAN, en cambio, *no* se necesitan tras la
descarga: el corpus normalizado ya contiene todo lo que el bench va a
comparar, así que los ficheros auxiliares se borran al final salvo que
se pase ``--keep-raw``.

Por qué una herramienta aparte
------------------------------
Separar la descarga consigue que:

  * El corpus se vuelva un **snapshot versionado** en ``eval/corpora/``.
  * El bench lea solo ficheros locales — rápido, determinista, sin red.
  * Si el portal actualiza un dataset, se relanza el scraper de forma
    consciente, se revisa el diff en git y se decide si conservar el
    nuevo corpus.

Uso
---
::

    # Re-descargar los ocho datasets ya declarados en dcat_corpus.json:
    python -m eval.tools.scrape_dadesobertes

    # Conservar los payloads crudos DCAT/CKAN en disco para inspección:
    python -m eval.tools.scrape_dadesobertes --keep-raw

    # Descargar una lista distinta de package_ids y sobreescribir el corpus:
    python -m eval.tools.scrape_dadesobertes \
        --package-ids agr-obs-pre-magatzem san-pub-ev-esperanza-vida ...
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.type_inference import infer_column_type  # noqa: E402
from models.catalog import ColumnType  # noqa: E402

_CORPUS_PATH = _PROJECT_ROOT / "eval" / "corpora" / "dcat_corpus.json"
_CACHE_ROOT = _PROJECT_ROOT / "eval" / "corpora" / "dcat_downloads"

_PORTAL_BASE = "https://dadesobertes.gva.es"
_HTTP_TIMEOUT = 30
_HTTP_HEADERS = {"User-Agent": "tfg-dataspace-bench/1.0"}


# ─── HTTP ─────────────────────────────────────────────────────────────────────


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as fh:
        return fh.read()


def _fetch(url: str, dest: Path) -> bytes:
    """Descarga la URL en dest (sobrescribe). Devuelve los bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = _http_get(url)
    dest.write_bytes(data)
    return data


# ─── Descarga por dataset ────────────────────────────────────────────────────


def _first_csv_resource(pkg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for r in pkg.get("resources", []):
        if (r.get("format") or "").upper() == "CSV":
            return r
    return None


def _first_value(node: Any) -> str:
    """Los literales JSON-LD pueden venir envueltos en objetos {"@value": ...}."""
    if isinstance(node, dict):
        return str(node.get("@value", node.get("@id", "")))
    return str(node) if node is not None else ""


def _extract_dcat_text(jsonld: Dict[str, Any]) -> Dict[str, str]:
    """Extrae title y description del @graph DCAT."""
    title = ""
    description = ""
    for node in jsonld.get("@graph", []) or []:
        types = node.get("@type")
        types = types if isinstance(types, list) else [types]
        if "dcat:Dataset" in types:
            title = _first_value(node.get("dct:title", ""))
            description = _first_value(node.get("dct:description", ""))
            break
    return {"title": title, "description": description}


def _read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """Prueba las variantes comunes de CSV españoles hasta dar con una que parsee."""
    for sep, enc in [
        (";", "utf-8"),
        (",", "utf-8"),
        (";", "latin-1"),
        (",", "latin-1"),
    ]:
        try:
            df = pd.read_csv(csv_path, sep=sep, encoding=enc, nrows=2000)
            if df.shape[1] > 1 or sep == ",":
                return df
        except Exception:  # noqa: BLE001
            continue
    return pd.read_csv(csv_path, sep=None, engine="python", nrows=2000)


def _derive_fields(csv_path: Path) -> List[Dict[str, str]]:
    """Aplica el mismo detector que el bench 8.1 valida con accuracy del 100 %."""
    df = _read_csv_robust(csv_path)
    out: List[Dict[str, str]] = []
    for col in df.columns:
        col_type, _hint = infer_column_type(df[col])
        out.append({
            "name": str(col),
            "datatype": col_type.to_cbm_datatype(),
        })
    return out


def scrape_one(
    package_id: str,
    theme: str = "",
    label: str = "",
    keep_raw: bool = False,
) -> Dict[str, Any]:
    """Descarga, normaliza y limpia los artefactos de un dataset."""
    dataset_dir = _CACHE_ROOT / package_id
    dataset_dir.mkdir(parents=True, exist_ok=True)

    raw_dcat_path = dataset_dir / "dcat.jsonld"
    raw_pkg_path = dataset_dir / "package_show.json"
    csv_path = dataset_dir / "data.csv"

    # 1. DCAT JSON-LD
    dcat_bytes = _fetch(f"{_PORTAL_BASE}/dataset/{package_id}.jsonld", raw_dcat_path)
    dcat = json.loads(dcat_bytes.decode("utf-8"))
    text_fields = _extract_dcat_text(dcat)

    # 2. CKAN package_show — solo se usa para localizar el recurso CSV.
    pkg_bytes = _fetch(f"{_PORTAL_BASE}/api/3/action/package_show?id={package_id}", raw_pkg_path)
    pkg = json.loads(pkg_bytes.decode("utf-8")).get("result", {})

    # 3. CSV
    resource = _first_csv_resource(pkg)
    if resource is None:
        raise RuntimeError(f"No CSV resource in package '{package_id}'")
    _fetch(resource["url"], csv_path)

    # 4. Se deriva el schema localmente (DCAT no lo publica)
    fields = _derive_fields(csv_path)

    # 5. Limpieza opcional de los payloads auxiliares
    if not keep_raw:
        for path in (raw_dcat_path, raw_pkg_path):
            try:
                path.unlink()
            except OSError:
                pass

    return {
        "package_id": package_id,
        "theme": theme,
        "label": label,
        "csv_path": str(csv_path.relative_to(_PROJECT_ROOT).as_posix()),
        "expected": {
            "title": text_fields["title"],
            "description": text_fields["description"],
            "fields": fields,
        },
    }


# ─── Orquestación ────────────────────────────────────────────────────────────


def _load_existing_corpus(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_targets(args_package_ids: Optional[List[str]]) -> List[Dict[str, str]]:
    """Decide qué datasets descargar y cómo etiquetarlos."""
    if args_package_ids:
        return [{"package_id": pid, "theme": "", "label": ""} for pid in args_package_ids]
    existing = _load_existing_corpus(_CORPUS_PATH)
    if not existing or "datasets" not in existing:
        raise RuntimeError(
            f"No package_ids passed and no existing corpus at {_CORPUS_PATH}. "
            "Pass --package-ids explicitly."
        )
    return [
        {
            "package_id": d["package_id"],
            "theme": d.get("theme", ""),
            "label": d.get("label", ""),
        }
        for d in existing["datasets"]
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Descarga dadesobertes.gva.es y construye el corpus DCAT normalizado."
    )
    parser.add_argument(
        "--package-ids", nargs="*", default=None,
        help="package_ids CKAN a descargar. Por defecto: re-descargar lo que haya en dcat_corpus.json.",
    )
    parser.add_argument(
        "--keep-raw", action="store_true",
        help="Conserva los dcat.jsonld y package_show.json crudos junto a data.csv (por defecto: borrar).",
    )
    parser.add_argument(
        "--output", type=Path, default=_CORPUS_PATH,
        help="Ruta del JSON de corpus a escribir (por defecto: eval/corpora/dcat_corpus.json).",
    )
    args = parser.parse_args(argv)

    targets = _resolve_targets(args.package_ids)
    print(f"[scrape] {len(targets)} datasets from {_PORTAL_BASE}")

    datasets: List[Dict[str, Any]] = []
    for t in targets:
        pid = t["package_id"]
        print(f"[scrape] -> {pid}")
        try:
            entry = scrape_one(pid, theme=t["theme"], label=t["label"], keep_raw=args.keep_raw)
            n_fields = len(entry["expected"]["fields"])
            print(f"    OK title={entry['expected']['title'][:60]!r} fields={n_fields}")
            datasets.append(entry)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERR {type(exc).__name__}: {exc}", file=sys.stderr)

    corpus = {
        "version": "2.0",
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": _PORTAL_BASE,
        "description": (
            "Corpus DCAT normalizado para el benchmark 8.3. Cada entrada "
            "contiene el title esperado, la description y el schema derivado "
            "del CSV; el bench compara este snapshot contra el catálogo que "
            "produce el agente. Para refrescar, se relanza eval.tools.scrape_dadesobertes."
        ),
        "datasets": datasets,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(corpus, fh, indent=2, ensure_ascii=False)
    print(f"[scrape] wrote -> {args.output.relative_to(_PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
