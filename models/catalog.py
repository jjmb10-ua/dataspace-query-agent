"""Modelos de metadatos del catálogo — conformes con JSON-LD / DCAT / CBM.

Define los modelos de datos para el catálogo compatible con dataspace
producido por el catalog agent. Todos los modelos serializan al formato
JSON-LD requerido por el dataspace federado (DCAT v3, Dublin Core Terms,
vocabulario CBM, ODRL 2.2, Eclipse Dataspace Components).

Namespaces usados
-----------------
@vocab  : https://w3id.org/edc/v0.0.1/ns/
edc     : https://w3id.org/edc/v0.0.1/ns/
odrl    : http://www.w3.org/ns/odrl/2/
dcat    : http://www.w3.org/ns/dcat#
dct     : http://purl.org/dc/terms/
dspace  : https://w3id.org/dspace/v0.8/
cbm     : https://w3id.org/cbm/v0.0.1/ns/
rdf     : http://www.w3.org/2000/01/rdf-schema#
schema  : https://schema.org/
"""
from __future__ import annotations

import json
import re
import unicodedata
import uuid
from collections import Counter
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
from utils.logging_config import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers internos (usados durante la inspección de datasets, no se persisten)
# ---------------------------------------------------------------------------

class CatalogStatus(StrEnum):
    """Estado de procesamiento de una entrada de catálogo generada."""
    COMPLETED = "completed"
    METADATA_GENERATION_FAILED = "metadata_generation_failed"
    DATASET_INVALID = "dataset_invalid"
    DATASET_UNREACHABLE = "dataset_unreachable"
    DATASET_EMPTY = "dataset_empty"


class ColumnType(StrEnum):
    """Tipo de dato inferido para una columna de dataset (uso interno)."""
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    PERIOD = "period"   # granularidad temporal sub-día: trimestre (T1 2024), año-mes (2024-01)
    UNKNOWN = "unknown"

    def to_cbm_datatype(self) -> str:
        """Mapea el ColumnType interno al vocabulario de datatype de CBM."""
        mapping = {
            ColumnType.INTEGER: "number",
            ColumnType.FLOAT: "number",
            ColumnType.BOOLEAN: "boolean",
            ColumnType.DATE: "string",
            ColumnType.DATETIME: "string",
            ColumnType.PERIOD: "string",
            ColumnType.STRING: "string",
            ColumnType.UNKNOWN: "string",
        }
        return mapping.get(self, "string")


# ---------------------------------------------------------------------------
# Modelos JSON-LD del Dataspace
# ---------------------------------------------------------------------------

# Bloque @context fijo incluido en cada catálogo serializado.
JSONLD_CONTEXT: Dict[str, str] = {
    "@vocab": "https://w3id.org/edc/v0.0.1/ns/",
    "edc": "https://w3id.org/edc/v0.0.1/ns/",
    "odrl": "http://www.w3.org/ns/odrl/2/",
    "dcat": "http://www.w3.org/ns/dcat#",
    "dct": "http://purl.org/dc/terms/",
    "dspace": "https://w3id.org/dspace/v0.8/",
    "cbm": "https://w3id.org/cbm/v0.0.1/ns/",
    "rdf": "http://www.w3.org/2000/01/rdf-schema#",
    "schema": "https://schema.org/",
}


class CbmField(BaseModel):
    """Un campo en un CBM DataDictionary (cbm:Field)."""

    schema_name: str = Field(..., min_length=1)   # schema:name
    dct_description: str = ""                      # dct:description
    dct_title: str = ""                            # dct:title
    cbm_sample_value: str = ""                     # cbm:sampleValue
    cbm_datatype: str = "string"                   # cbm:datatype
    dimension_type: str = "categorical"            # dimension_type
    measure_type: str = "reckoning"                # measure_type

    def to_jsonld(self) -> Dict[str, Any]:
        return {
            "@type": "cbm:Field",
            "schema:name": self.schema_name,
            "dct:description": self.dct_description,
            "dct:title": self.dct_title,
            "cbm:sampleValue": self.cbm_sample_value,
            "cbm:datatype": self.cbm_datatype,
            "dimension_type": self.dimension_type,
            "measure_type": self.measure_type,
        }


class DcatDistribution(BaseModel):
    """Una distribución DCAT con un CBM DataDictionary embebido."""

    format_id: str = "HttpData-PULL"   # "HttpData-PULL" | "HttpData-PUSH"
    access_service_id: str = ""        # UUID del conector EDC (placeholder)
    fields: List[CbmField] = Field(default_factory=list)

    def to_jsonld(self) -> Dict[str, Any]:
        service_id = self.access_service_id or ""
        return {
            "@type": "dcat:Distribution",
            "dct:format": {
                "@id": self.format_id,
            },
            "dcat:accessService": {
                "@id": service_id,
                "@type": "dcat:DataService",
            },
            "cbm:hasDataDictionary": {
                "@type": "cbm:DataDictionary",
                "cbm:hasField": [f.to_jsonld() for f in self.fields],
            },
        }


class DataspaceCatalog(BaseModel):
    """Entrada de catálogo totalmente compatible con el formato JSON-LD del dataspace federado.

    Todos los campos mapean 1 a 1 a propiedades definidas en los vocabularios
    estándar. Los campos de gobernanza (license, access_rights, participant_id,
    is_sample_of, odrl_policy) quedan vacíos cuando se generan en modo
    headless/batch y se rellenan interactivamente en el flujo de revisión humana.
    """

    # ── Identidad ─────────────────────────────────────────────────
    asset_id: str = Field(..., min_length=1)    # → @id + id
    asset_type: str = "dct:Dataset"            # → @type + dct:type
    content_type: str = "application/json"     # → contenttype

    # ── Descriptivos (dct) ────────────────────────────────────────
    title: str = Field(..., min_length=1)       # → dct:title
    description: str = ""                       # → dct:description
    issued: str = ""                            # → dct:issued (ISO 8601 con tz)
    modified: str = ""                          # → dct:modified (ISO 8601 con tz)

    # ── Gobernanza (placeholders hasta rellenarse en la revisión) ─
    license: str = ""                           # → dct:license (URI)
    access_rights: str = ""                     # → dct:accessRights (URI)
    participant_id: str = ""                    # → dspace:participantId
    is_sample_of: str = ""                      # → cbm:isSampleOf

    # ── Distribuciones (dcat) ─────────────────────────────────────
    distributions: List[DcatDistribution] = Field(default_factory=list)

    # ── Política ODRL ─────────────────────────────────────────────
    # Dict crudo en el formato embebido del dataspace (de odrl/serializer.py).
    # None = aún no se ha definido política.
    odrl_policy: Optional[Dict[str, Any]] = None

    # ── Interno (no se serializa a JSON-LD) ───────────────────────
    catalog_status: CatalogStatus = CatalogStatus.COMPLETED

    def to_jsonld(self) -> Dict[str, Any]:
        """Serializa a la estructura JSON-LD exacta del catálogo del dataspace."""
        # Se construye el bloque de política embebida
        if self.odrl_policy:
            policy_block = self.odrl_policy
        else:
            # Placeholder mínimo — aún sin permisos/prohibiciones
            policy_block = {
                "@id": "",
                "@type": "odrl:Offer",
                "odrl:permission": {},
                "odrl:prohibition": [],
                "odrl:obligation": [],
            }
        # Se asigna @id al bloque de política si está vacío
        if not policy_block.get("@id"):
            policy_block["@id"] = f"policy:{self.asset_id}"

        doc: Dict[str, Any] = {
            "@id": self.asset_id,
            "@type": self.asset_type,
            "odrl:hasPolicy": policy_block,
            "dcat:distribution": [d.to_jsonld() for d in self.distributions],
            "dct:license": self.license,
            "dct:accessRights": self.access_rights,
            "dct:description": self.description,
            "dspace:participantId": self.participant_id,
            "dct:issued": self.issued,
            "dct:type": "Dataset",
            "dct:modified": self.modified,
            "dct:title": self.title,
            "id": self.asset_id,
            "contenttype": self.content_type,
            "@context": JSONLD_CONTEXT,
        }

        if self.is_sample_of:
            doc["cbm:isSampleOf"] = self.is_sample_of

        return doc


# ---------------------------------------------------------------------------
# Cargador de catálogos (lee ficheros JSON-LD de schemas/catalogs/)
# ---------------------------------------------------------------------------

CATALOGS_DIR = Path(__file__).parent.parent / "schemas" / "catalogs"


def _extract_odrl_summary(odrl_policy: Dict[str, Any]) -> Dict[str, Any]:
    """Extrae un resumen de acceso rápido de un bloque JSON-LD odrl:hasPolicy.

    Mapea la estructura JSON-LD (odrl:permission, odrl:prohibition…) a campos
    planos simples para consulta rápida. La política completa se conserva
    por separado en 'odrl_policy' para evaluación detallada por
    utils/odrl/evaluator.py.
    """
    if not odrl_policy:
        return {
            "allowed_actions": ["read"],
            "prohibited_actions": ["sell"],
            "requires_attribution": True,
            "has_transformations": False,
            "has_time_limit": False,
        }

    allowed_actions: List[str] = []
    prohibited_actions: List[str] = []
    has_transformations = False
    has_time_limit = False
    requires_attribution = False

    # JSON-LD usa "odrl:permission" / "permission" pelado (pre-serializado)
    permissions = odrl_policy.get("odrl:permission", odrl_policy.get("permission", []))
    if isinstance(permissions, dict):
        permissions = [permissions]

    for perm in permissions:
        action = perm.get("odrl:action", perm.get("action"))
        if action:
            allowed_actions.append(action)
        if perm.get("odrl:transformation", perm.get("transformation")):
            has_transformations = True
        for duty in perm.get("odrl:duty", perm.get("duty", [])):
            duty_action = duty.get("odrl:action", duty.get("action"))
            if duty_action == "attribute":
                requires_attribution = True
            elif duty_action == "delete":
                has_time_limit = True

    prohibitions = odrl_policy.get("odrl:prohibition", odrl_policy.get("prohibition", []))
    if isinstance(prohibitions, dict):
        prohibitions = [prohibitions]

    for proh in prohibitions:
        action = proh.get("odrl:action", proh.get("action"))
        if action:
            prohibited_actions.append(action)

    return {
        "allowed_actions": allowed_actions,
        "prohibited_actions": prohibited_actions,
        "requires_attribution": requires_attribution,
        "has_transformations": has_transformations,
        "has_time_limit": has_time_limit,
    }


_SLUG_NON_ALNUM = re.compile(r"[^a-zA-Z0-9]+")

# Stopwords que se eliminan antes de elegir el head del keyword. El corpus
# mezcla EN/ES y contiene un prefijo estructural ("Madrid …") compartido por
# 4 de 9 títulos, lo que haría que la decodificación grammar-constrained en
# modelos pequeños (llama3.2:3B) saltase entre slugs por el límite de prefijo
# compartido. Eliminar estos términos en el momento del slug mantiene el
# primer token de cada slug discriminativo.
_SLUG_STOPWORDS: set[str] = {
    # Términos genéricos de dataset
    "dataset", "data", "datos", "file", "files",
    # Conectores en inglés
    "the", "a", "an", "in", "of", "on", "at", "by", "for", "with",
    "and", "or", "to", "from", "city", "locations", "location",
    # Conectores en español
    "de", "del", "en", "la", "el", "los", "las", "y", "o",
    "con", "para", "por", "un", "una", "unos", "unas", "su", "sus",
    # Ruido de localización de alta frecuencia en el corpus activo
    "madrid",
}


def _make_slug(name: str, fallback_id: str) -> str:
    """Construye un slug snake_case corto a partir de un ``name`` de catálogo.

    El slug es lo que el LLM ve y emite en lugar del ``catalog_id`` crudo.
    Los modelos pequeños (≤3B) no copian fielmente UUIDs hex de 40
    caracteres, así que inventan IDs (``dataset-sewage-treatment-plants``)
    que nunca coinciden con los reales; el slug arregla esto en origen.

    Dos propiedades importan para que la decodificación grammar-constrained
    fije el catálogo correcto:

    1. **Snake_case**, no kebab-case. ``-`` es un operador SQL en el
       dialecto por defecto de sqlglot; ``_`` forma parte de un
       identificador y no requiere saneamiento por el juez.
    2. **Sin prefijos compartidos entre slugs.** Las gramáticas a nivel
       de token permiten al modelo cruzar entre slugs que comparten
       substring inicial; por eso se eliminan palabras genéricas/de alta
       frecuencia y se conservan como mucho dos tokens clave, para que
       el primer token de cada slug sea único.

    Recurre a una forma saneada y truncada de ``name`` (o de
    ``fallback_id``) si el filtrado elimina todos los tokens. Siempre en
    minúsculas, alfanumérico + ``_``, con tope de 32 caracteres.
    """
    source = name or fallback_id or "catalog"
    decomposed = unicodedata.normalize("NFKD", source)
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    tokens_raw = [t for t in _SLUG_NON_ALNUM.split(no_accents.lower()) if t]
    keywords = [t for t in tokens_raw if t not in _SLUG_STOPWORDS and not t.isdigit()]
    if keywords:
        slug = "_".join(keywords[:2])
    elif tokens_raw:
        # El filtrado se llevó todo (p.ej. un título de una sola palabra
        # stopword) — se cae al primer token crudo no vacío para que el
        # slug siga siendo determinista en lugar de un literal "catalog".
        slug = tokens_raw[0]
    else:
        slug = "catalog"
    return slug[:32].strip("_") or "catalog"


def _normalize_dataset(catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Normaliza un catálogo JSON-LD al formato interno usado por el agente de consulta.

    Lee las entradas de catálogo en el formato JSON-LD del dataspace y
    extrae los campos necesarios para el descubrimiento de datasets, la
    validación de políticas y la recomendación.
    """
    # Se extraen los campos de cbm:hasDataDictionary dentro de la primera distribución
    columns: List[Dict[str, Any]] = []
    for dist in catalog.get("dcat:distribution", []):
        data_dict = dist.get("cbm:hasDataDictionary", {})
        for field in data_dict.get("cbm:hasField", []):
            columns.append({
                "name": field.get("schema:name", ""),
                "description": field.get("dct:description", ""),
                "type": field.get("cbm:datatype", "string"),
                "examples": [field.get("cbm:sampleValue", "")],
                "dimension_type": field.get("dimension_type", "categorical"),
                "measure_type": field.get("measure_type", "reckoning"),
            })
        break  # La primera distribución es suficiente para inspeccionar el schema

    # Bloque de política ODRL + resumen rápido
    odrl_policy = catalog.get("odrl:hasPolicy", {})
    odrl_summary = _extract_odrl_summary(odrl_policy)

    catalog_id = catalog.get("@id") or catalog.get("id", "")
    name = catalog.get("dct:title", "")
    # ``slug`` es el identificador que ve el LLM — corto, legible. Es el
    # nombre que el LLM ve como ``id:`` en el bloque de catálogo Y el
    # nombre de tabla que el planificador emite en SQL, por lo que el SQL
    # gold del bench debe usar el mismo token. Se prefiere un campo
    # explícito ``dspace:slug`` en el JSON-LD; solo si el fichero de
    # catálogo no lo declara se recurre a un slug derivado del título. La
    # forma explícita es lo que mantiene el gold del bench (``FROM kiosks``)
    # coherente con lo que el LLM ve en el prompt (``id: kiosks``).
    slug = catalog.get("dspace:slug") or _make_slug(name, catalog_id)
    return {
        # === IDENTITY ===
        "catalog_id": catalog_id,
        "slug": slug,
        "name": name,
        "description": catalog.get("dct:description", ""),
        "format": catalog.get("contenttype", ""),

        # === SCHEMA ===
        "columns": columns,
        "row_count": 0,  # No se almacena en el formato JSON-LD

        # === GOBERNANZA ===
        "source": catalog.get("dspace:participantId", ""),
        "author": catalog.get("dspace:participantId", ""),
        "license": catalog.get("dct:license", ""),
        "sensitivity": catalog.get("sensitivity", "low"),

        # === ODRL — política completa (para el evaluador) ===
        "odrl_policy": odrl_policy,

        # === ODRL — resumen de acceso rápido ===
        "allowed_actions": odrl_summary["allowed_actions"],
        "prohibited_actions": odrl_summary["prohibited_actions"],
        "requires_attribution": odrl_summary["requires_attribution"],
        "has_transformations": odrl_summary["has_transformations"],
        "has_time_limit": odrl_summary["has_time_limit"],

        # === JOIN KEYS ===
        "join_keys": [
            col["name"] for col in columns
            if col["name"].endswith("_id") or col["name"] == "id"
        ],

        # === TEMPORAL / GEO ===
        "temporal_range": {},    # No se almacena en el formato JSON-LD
        "geographic_scope": "",  # No se almacena en el formato JSON-LD
    }


def load_catalogs() -> List[Dict[str, Any]]:
    """Carga todos los ficheros JSON-LD de catálogo de schemas/catalogs/.

    En desarrollo: lee ficheros JSON locales.
    En producción: sustituir el cuerpo de esta función por la llamada real
                   a la API, p.ej. ``return api_client.get_catalogs()``.
    """
    if not CATALOGS_DIR.exists():
        logger.warning(f"Directorio de catálogos no encontrado: {CATALOGS_DIR}")
        return []

    all_datasets: List[Dict[str, Any]] = []

    for filepath in sorted(CATALOGS_DIR.glob("*.json")):
        try:
            with open(filepath, "r", encoding="utf-8") as fh:
                catalog = json.load(fh)
            normalized = _normalize_dataset(catalog)
            all_datasets.append(normalized)
            logger.debug(f"Catálogo cargado: {filepath.name}")
        except json.JSONDecodeError as exc:
            logger.error(f"Error JSON en {filepath.name}: {exc}")
        except Exception as exc:
            logger.error(f"Error cargando {filepath.name}: {exc}")

    _ensure_unique_slugs(all_datasets)
    logger.info(f"Catálogos cargados: {len(all_datasets)} datasets desde {CATALOGS_DIR}")
    return all_datasets


def _ensure_unique_slugs(datasets: List[Dict[str, Any]]) -> None:
    """Desambigua slugs que colisionan entre catálogos.

    Dos catálogos de este corpus llevan el mismo título ("Madrid Elderly
    Care Facilities"). Sus slugs derivados colisionarían y el extractor
    grammar-constrained no tendría forma de distinguirlos. Se añade un
    sufijo corto del catalog_id a cada duplicado para que los slugs
    finales formen una biyección con los catalog_ids.
    """
    counts = Counter(d.get("slug", "") for d in datasets)
    for d in datasets:
        slug = d.get("slug", "")
        if not slug or counts[slug] <= 1:
            continue
        cid = d.get("catalog_id", "")
        suffix = _SLUG_NON_ALNUM.sub("", cid)[-6:] or "x"
        d["slug"] = f"{slug}_{suffix.lower()}"


# ---------------------------------------------------------------------------
# Helpers de utilidad
# ---------------------------------------------------------------------------

def load_catalog_by_id(catalog_id: str) -> Optional[Dict[str, Any]]:
    """Devuelve la entrada normalizada para el catalog_id dado, o None."""
    for dataset in load_catalogs():
        if dataset.get("catalog_id") == catalog_id:
            return dataset
    return None


def load_catalogs_by_ids(catalog_ids: List[str]) -> List[Dict[str, Any]]:
    """Devuelve todas las entradas normalizadas cuyo catalog_id está en catalog_ids."""
    return [ds for ds in load_catalogs() if ds.get("catalog_id") in catalog_ids]


def get_datasets_by_sensitivity(sensitivity: str) -> List[Dict[str, Any]]:
    """Devuelve datasets filtrados por nivel de sensibilidad ('low', 'medium', 'high')."""
    return [ds for ds in load_catalogs() if ds.get("sensitivity") == sensitivity]


def get_datasets_requiring_transformation() -> List[Dict[str, Any]]:
    """Devuelve datasets cuya política ODRL exige una transformación de datos."""
    return [ds for ds in load_catalogs() if ds.get("has_transformations")]