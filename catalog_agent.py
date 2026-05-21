# Agente de Generación de Catálogos
#
# Este agente recibe un fichero de dataset (CSV), inspecciona
# su estructura y genera un catálogo de metadatos JSON-LD compatible con
# dataspace siguiendo los estándares DCAT v3, Dublin Core Terms (dct),
# CBM y ODRL 2.2.
#
# Observabilidad: cada nodo loggea con un run_id vinculado (logging) y
# las llamadas al LLM se reintentan automáticamente ante fallos transitorios
# de Ollama.
#
# Flujo (interactivo --with-review):
#   START → load_and_inspect → generate_metadata → review
#   review → generate_metadata   (bucle de feedback)
#   review → collect_governance → define_policy → save_catalog → END
#
# Flujo (batch / headless):
#   START → load_and_inspect → generate_metadata → save_catalog → END
#   (los campos de gobernanza se dejan como placeholders vacíos)

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, Union

# Se añade el directorio 'src' a sys.path para poder importar 'models' y 'agents'
# cuando se ejecuta este script directamente desde la línea de comandos.
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from typing import TypedDict

from pydantic import BaseModel as PydanticBaseModel

from models.catalog import (
    CatalogStatus,
    ColumnType,
    CbmField,
    DcatDistribution,
    DataspaceCatalog,
)
from utils.llm_factory import build_llm
from utils.type_inference import infer_column_type as _infer_column_type
from utils.odrl.actions import Action
from utils.odrl.builder import (
    CustomPolicySpec,
    GovernanceParsed,
    GovernancePlan,
    build_policy_from_spec,
)
from utils.odrl.policy import (
    ODRLPolicy, Permission, Prohibition, Duty, PolicyType
)
from utils.odrl.profile import DataSpaceProfile, POLICY_PATTERNS
from utils.odrl.serializer import to_dataspace_jsonld

# ─── Logging ────────────────────────────────────────────────────────────────────

# Logging centralizado
from utils.logging_config import get_logger
logger = get_logger(__name__)

# ─── Constantes ─────────────────────────────────────────────────────────────────

SUPPORTED_FORMATS: set[str] = {"csv", "json", "xlsx", "xls"}
MAX_SAMPLE_ROWS: int = 100
MAX_EXAMPLES_PER_COLUMN: int = 3
DEFAULT_OLLAMA_MODEL: str = "llama3.1"
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"

# Formatos de distribución a generar para cada dataset
DISTRIBUTION_FORMATS = ["HttpData-PULL", "HttpData-PUSH"]


# ─── 1) Estado de LangGraph ────────────────────────────────────────────────────

class CatalogState(TypedDict):
    """Estado de LangGraph para el agente de generación de catálogos."""

    # ===== ENTRADA =====
    file_path: str                          # Ruta absoluta al fichero del dataset
    dataset_id: str                         # Identificador único de este dataset

    # ===== CONVERSACIÓN =====
    messages: Annotated[list, add_messages]

    # ===== INSPECCIÓN DE DATOS =====
    raw_columns: List[Dict[str, Any]]       # Información extraída de columnas (nombre, tipo, ejemplos)
    row_count: int                          # Total de filas del dataset
    sample_rows: List[Dict[str, Any]]       # Primeras N filas como diccionarios
    detected_format: str                    # csv | json | xlsx | xls

    # ===== CATÁLOGO GENERADO =====
    catalog: Optional[Dict[str, Any]]       # DataspaceCatalog serializado como dict JSON-LD
    catalog_status: str                     # Estado actual de procesamiento

    # ===== CONTROL =====
    is_approved: bool                       # Si el usuario aprobó el catálogo
    iterations: int                         # Intentos de generación con LLM hasta el momento
    max_iterations: int                     # Tope máximo de reintentos de generación

    # ===== SEGUIMIENTO DE GOBERNANZA =====
    missing_attrs: List[str]                # Campos de gobernanza aún vacíos (se rellenan en generate_metadata)
    governance_plan: List[Dict[str, Any]]   # Grupos de preguntas generados por el LLM; persiste entre interrupciones
    total_groups: int                       # Longitud total del governance_plan original


# ─── 2) Utilidades de carga de datasets ────────────────────────────────────────

def detect_format(file_path: str) -> str:
    """Detecta el formato del dataset a partir de la extensión del fichero.

    Raises:
        ValueError: si la extensión no está en SUPPORTED_FORMATS.
    """
    ext = Path(file_path).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: '.{ext}'. Supported: {SUPPORTED_FORMATS}"
        )
    return ext


def load_dataframe(file_path: str, detected_format: str) -> pd.DataFrame:
    """Carga un fichero de dataset en un DataFrame de pandas."""
    if detected_format == "csv":
        try:
            # Se intenta leer con el separador por defecto (coma)
            df = pd.read_csv(file_path)
            # Si todo se parsea en una única columna, puede ir separado por punto y coma
            if len(df.columns) == 1 and ";" in df.columns[0]:
                df = pd.read_csv(file_path, sep=";")
        except Exception:
            # Se recurre al engine de python para detectar el delimitador
            df = pd.read_csv(file_path, sep=None, engine="python")
        return df
    elif detected_format == "json":
        return pd.read_json(file_path)
    elif detected_format in ("xlsx", "xls"):
        return pd.read_excel(file_path, engine="openpyxl")
    raise ValueError(f"No loader available for format: {detected_format}")


def infer_column_type(series: pd.Series) -> ColumnType:
    """Infiere el valor del enum ColumnType a partir de una Series de pandas.

    Delega en utils.type_inference.infer_column_type, que implementa un
    pipeline de detección temporal multiseñal (formatos de fecha, patrones
    de período/trimestre, reclasificación de enteros como año/mes y
    palabras clave del nombre de columna). Véase utils/type_inference.py
    para la metodología completa y las referencias bibliográficas.
    """
    col_name = series.name if series.name is not None else ""
    col_type, hint = _infer_column_type(series)
    if hint:
        logger.debug(f"'{col_name}': {col_type.value} [{hint}]")
    else:
        logger.debug(f"'{col_name}': {col_type.value}")
    return col_type


def extract_examples(
    series: pd.Series,
    max_examples: int = MAX_EXAMPLES_PER_COLUMN,
) -> list[str]:
    """Extrae valores de ejemplo únicos y representativos de una columna."""
    unique_values = series.dropna().unique()
    return [str(v) for v in unique_values[:max_examples]]


def format_catalog_for_review(catalog: Dict[str, Any]) -> str:
    """Formatea un dict de catálogo JSON-LD como cadena legible para revisión humana."""
    lines = [
        "# Generated Catalog Entry (JSON-LD / Dataspace format)",
        "",
        f"**Asset ID:** {catalog.get('@id', 'N/A')}",
        f"**Title:** {catalog.get('dct:title', 'N/A')}",
        f"**Description:** {catalog.get('dct:description', 'N/A')}",
        f"**Issued at:** {catalog.get('dct:issued', 'N/A')}",
        "",
        "## Distributions",
        "",
    ]
    for dist in catalog.get("dcat:distribution", []):
        fmt = dist.get("dct:format", {}).get("@id", "?")
        lines.append(f"### {fmt}")
        data_dict = dist.get("cbm:hasDataDictionary", {})
        for field in data_dict.get("cbm:hasField", []):
            name = field.get("schema:name", "?")
            dtype = field.get("cbm:datatype", "?")
            sample = field.get("cbm:sampleValue", "")
            desc = field.get("dct:description", "")
            lines.append(f"  - **{name}** ({dtype}): {desc}")
            if sample:
                lines.append(f"    -> Sample: {sample}")
        lines.append("")
    return "\n".join(lines)


# ─── 3) Nodos ──────────────────────────────────────────────────────────────────

def node_load_and_inspect(state: CatalogState) -> Dict[str, Any]:
    """Carga el fichero del dataset e inspecciona su estructura.

    Detecta el formato del fichero, carga los datos en un DataFrame,
    infiere los tipos de columna y extrae valores de muestra para cada
    columna.
    """
    logger.info("--- node_load_and_inspect ---")
    file_path: str = state["file_path"]

    # ── Se comprueba que el fichero exista ──
    if not os.path.exists(file_path):
        error_msg = f"File not found: {file_path}"
        logger.error(error_msg)
        return {
            "catalog_status": CatalogStatus.DATASET_INVALID,
            "messages": [AIMessage(content=f"Error: {error_msg}")],
            "raw_columns": [],
            "row_count": 0,
            "sample_rows": [],
            "detected_format": "",
        }

    # ── Carga del dataset ──
    try:
        detected_format = detect_format(file_path)
        df = load_dataframe(file_path, detected_format)
    except Exception as exc:
        error_msg = f"Failed to load dataset: {exc}"
        logger.error(error_msg)
        return {
            "catalog_status": CatalogStatus.DATASET_INVALID,
            "messages": [AIMessage(content=f"Error: {error_msg}")],
            "raw_columns": [],
            "row_count": 0,
            "sample_rows": [],
            "detected_format": "",
        }

    # ── Comprobación de dataset vacío ──
    row_count: int = len(df)
    if row_count == 0:
        logger.warning("Dataset is empty")
        return {
            "catalog_status": CatalogStatus.DATASET_EMPTY,
            "messages": [AIMessage(content="The dataset is empty (0 rows).")],
            "raw_columns": [],
            "row_count": 0,
            "sample_rows": [],
            "detected_format": detected_format,
        }

    # ── Inspección de columnas a partir de las primeras N filas ──
    sample_df = df.head(MAX_SAMPLE_ROWS)
    raw_columns: list[Dict[str, Any]] = []
    for col_name in df.columns:
        col_type, temporal_hint = _infer_column_type(df[col_name])
        if temporal_hint:
            logger.debug(f"'{col_name}': {col_type.value} [{temporal_hint}]")
        else:
            logger.debug(f"'{col_name}': {col_type.value}")
        examples = extract_examples(sample_df[col_name])
        entry: Dict[str, Any] = {
            "name": str(col_name),
            "type": col_type.value,
            "cbm_datatype": col_type.to_cbm_datatype(),
            "examples": examples,
        }
        if temporal_hint:
            entry["temporal_hint"] = temporal_hint
        raw_columns.append(entry)

    # Primeras 5 filas como datos de muestra para el prompt del LLM
    sample_rows = sample_df.head(5).to_dict(orient="records")

    logger.info(
        f"Dataset loaded: {row_count} rows, {len(raw_columns)} columns, "
        f"format={detected_format}"
    )

    info_msg = (
        f"Dataset loaded successfully.\n"
        f"- Format: {detected_format.upper()}\n"
        f"- Rows: {row_count:,}\n"
        f"- Columns: {len(raw_columns)}\n"
        f"- Column names: {[c['name'] for c in raw_columns]}"
    )
    return {
        "raw_columns": raw_columns,
        "row_count": row_count,
        "sample_rows": sample_rows,
        "detected_format": detected_format,
        "catalog_status": "inspected",
        "messages": [AIMessage(content=info_msg)],
    }


def node_generate_metadata(
    state: CatalogState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Genera descripciones de metadatos usando el LLM local.

    El LLM genera un JSON simple con título, descripción y descripciones
    por columna. El agente construye luego, por código, la estructura
    completa del catálogo JSON-LD (dcat:distribution, cbm:hasDataDictionary,
    @context, etc.).
    """
    logger.info("--- node_generate_metadata ---")
    iterations: int = int(str(state.get("iterations", 0))) + 1
    raw_columns = list(state.get("raw_columns", []))
    sample_rows = list(state.get("sample_rows", []))
    row_count = state.get("row_count", 0)
    file_path = state.get("file_path", "")
    dataset_id = state.get("dataset_id", "")
    detected_format = state.get("detected_format", "")

    if not raw_columns:
        return {
            "catalog_status": CatalogStatus.METADATA_GENERATION_FAILED,
            "iterations": iterations,
            "messages": [AIMessage(content="Cannot generate metadata: no columns detected.")],
        }

    # ── Se busca feedback del usuario de una revisión anterior ──
    has_user_feedback: bool = False
    user_feedback: str = ""
    if iterations > 1:
        messages = state.get("messages", [])
        if isinstance(messages, list):
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage):
                    user_feedback = msg.content
                    has_user_feedback = True
                    break

    # ── Prompt de sistema ──
    system_prompt = (
        "You are a metadata specialist for open data catalogs. "
        "Your task is to generate descriptive metadata for a dataset.\n\n"
        "You MUST respond with ONLY a valid JSON object. "
        "No markdown fences, no explanation, no extra text.\n\n"
        "JSON structure:\n"
        "{\n"
        '  "title": "Human-readable title for the dataset",\n'
        '  "description": "Clear description of what data this dataset contains, '
        'its scope and potential uses",\n'
        '  "columns": [\n'
        "    {\n"
        '      "name": "column_name_as_in_the_dataset",\n'
        '      "description": "What this column represents, including units if applicable"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Language: detect the dominant natural language used in the column "
        "names and sample values of the input, and write the title, "
        "description and column descriptions in THAT language. If the input "
        'is in Spanish, respond in Spanish. If in Catalan, respond in Catalan. '
        "If in English, respond in English. Never translate the user content; "
        "match the language of the data itself.\n"
        "- Title: descriptive and concise\n"
        "- Description: explain content, scope, and potential uses\n"
        "- Column descriptions: explain meaning and units if applicable\n"
        "- Keep column order and names exactly as provided in the input\n"
        "- If a column name is cryptic and context is unknown, use exactly "
        '"Undetermined data pattern"\n'
        "- Respond ONLY with the JSON object"
    )

    # ── Prompt de usuario ──
    columns_json = json.dumps(
        [{"name": c["name"], "type": c["type"], "examples": c["examples"]}
         for c in raw_columns],
        indent=2,
        ensure_ascii=False,
    )
    samples_json = json.dumps(
        sample_rows[:3], indent=2, ensure_ascii=False, default=str,
    )

    user_prompt = (
        f"Generate metadata for this dataset:\n\n"
        f"File: {os.path.basename(file_path)}\n"
        f"Format: {detected_format.upper()}\n"
        f"Total rows: {row_count:,}\n"
        f"Dataset ID: {dataset_id}\n\n"
        f"Columns detected:\n{columns_json}\n\n"
        f"Sample data (first 3 rows):\n{samples_json}"
    )

    if has_user_feedback:
        user_prompt += (
            f"\n\nUser feedback from previous review "
            f"(incorporate these changes):\n{user_feedback}"
        )

    # ── Llamada al LLM ──
    llm: ChatOllama = config["configurable"]["llm"]

    try:
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        logger.info(f"LLM responded successfully (iteration={iterations})")
        response_text: str = response.content.strip()

        # Extracción robusta de JSON: localizar el primer '{' y el último '}'
        start_idx = response_text.find("{")
        end_idx = response_text.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
            response_text = response_text[start_idx:end_idx + 1]

        metadata: dict = json.loads(response_text)

    except json.JSONDecodeError as exc:
        logger.error(f"LLM returned invalid JSON: {exc}")
        return {
            "catalog_status": CatalogStatus.METADATA_GENERATION_FAILED,
            "iterations": iterations,
            "messages": [
                AIMessage(
                    content=f"LLM returned invalid JSON (attempt {iterations}). Retrying..."
                )
            ],
        }
    except Exception as exc:
        logger.error(f"LLM call failed: {exc}")
        return {
            "catalog_status": CatalogStatus.METADATA_GENERATION_FAILED,
            "iterations": iterations,
            "messages": [AIMessage(content=f"Error calling LLM: {exc}")],
        }

    # ── Construcción del mapa de descripciones de columna desde la respuesta del LLM ──
    # Parseo defensivo: los modelos pequeños con format="json" de Ollama
    # (grammar-constrained) producen JSON válido pero a veces simplifican el
    # schema — emiten "columns" como una lista plana de nombres (strings)
    # en vez de una lista de dicts {"name", "description"}. Se aceptan ambas
    # formas, de modo que un modelo más débil solo pierde calidad en la
    # descripción, no el catálogo entero.
    llm_col_descriptions: Dict[str, str] = {}
    for col in metadata.get("columns", []):
        if isinstance(col, dict):
            llm_col_descriptions[col.get("name", "")] = col.get("description", "")
        elif isinstance(col, str):
            llm_col_descriptions[col] = ""

    # ── Construcción de la lista CbmField a partir de las columnas inspeccionadas + descripciones del LLM ──
    cbm_fields: List[CbmField] = []
    for col in raw_columns:
        name = col["name"]
        cbm_fields.append(
            CbmField(
                schema_name=name,
                dct_description=llm_col_descriptions.get(name, ""),
                dct_title=name,
                cbm_sample_value=col["examples"][0] if col["examples"] else "",
                cbm_datatype=col["cbm_datatype"],
            )
        )

    # ── Construcción del DataspaceCatalog con dos distribuciones (PULL + PUSH) ──
    now_iso = datetime.now(timezone.utc).isoformat()
    distributions = [
        DcatDistribution(
            format_id=fmt,
            access_service_id="",   # placeholder — lo rellena la infraestructura EDC
            fields=cbm_fields,
        )
        for fmt in DISTRIBUTION_FORMATS
    ]

    catalog_model = DataspaceCatalog(
        asset_id=dataset_id,
        title=metadata.get("title", os.path.basename(file_path)),
        description=metadata.get("description", ""),
        issued=now_iso,
        modified=now_iso,
        # Campos de gobernanza vacíos — se rellenan en node_collect_governance
        license="",
        access_rights="",
        participant_id="",
        is_sample_of="",
        odrl_policy=None,
        distributions=distributions,
        catalog_status=CatalogStatus.COMPLETED,
    )

    catalog_jsonld = catalog_model.to_jsonld()
    catalog_summary = format_catalog_for_review(catalog_jsonld)

    # ── Se registra qué campos de gobernanza siguen vacíos ──
    # NOTA: se guardan los nombres de atributo (coincidiendo con `GovernanceParsed`
    # y `_ATTR_LABELS`), no las claves JSON-LD del catálogo. El mapeo a claves
    # del catálogo vive en `_ATTR_TO_CATALOGKEY` y solo se aplica al inyectar
    # en el catálogo.
    missing_attrs: List[str] = [
        attr for catalog_key, attr in (
            ("dspace:participantId", "participant_id"),
            ("dct:license",          "license"),
            ("dct:accessRights",     "access_rights"),
            ("cbm:isSampleOf",       "is_sample_of"),
        )
        if not catalog_jsonld.get(catalog_key, "")
    ]
    logger.debug(f"Missing governance attrs: {missing_attrs}")

    return {
        "catalog": catalog_jsonld,
        "catalog_status": "generated",
        "iterations": iterations,
        "missing_attrs": missing_attrs,
        "messages": [AIMessage(content=catalog_summary)],
    }


def node_review(state: CatalogState) -> Command:
    """Revisión human-in-the-loop de la estructura del catálogo generado.

    Presenta el catálogo y espera la aprobación o el feedback del usuario.
    Se enruta a ``collect_governance`` ante aprobación, o de vuelta a
    ``generate_metadata`` con el feedback del usuario para refinarlo.
    """
    logger.info("--- node_review ---")

    catalog = state.get("catalog")
    if not catalog:
        return Command(goto="generate_metadata")

    # Se pausa la ejecución para que un humano revise
    user_response: str = interrupt(
        "Review the generated catalog above.\n"
        "Type 'ok' to approve, or provide feedback to improve it."
    )

    is_approved: bool = user_response.strip().lower() in (
        "ok", "yes", "sí", "si", "approve", "lgtm",
    )

    if is_approved:
        logger.info("Catalog approved by user — proceeding to governance collection")
        return Command(
            goto="collect_governance",
            update={
                "is_approved": True,
                "messages": [HumanMessage(content=user_response)],
            },
        )

    # El usuario rechaza — se comprueba el límite de iteraciones
    iterations = state.get("iterations", 0)
    max_iterations = state.get("max_iterations", 3)

    if iterations >= max_iterations:
        logger.warning(f"Max review iterations reached ({max_iterations})")
        return Command(
            goto="collect_governance",
            update={
                "is_approved": True,
                "messages": [
                    HumanMessage(content=user_response),
                    AIMessage(content="Max review iterations reached. Proceeding to governance."),
                ],
            },
        )

    logger.info(f"User requested changes (iteration {iterations}): {user_response[:100]}")
    return Command(
        goto="generate_metadata",
        update={
            "is_approved": False,
            "messages": [HumanMessage(content=user_response)],
        },
    )



# ── Mapeo campo de gobernanza → clave de catálogo ───────────────────────────

_ATTR_TO_CATALOGKEY: Dict[str, str] = {
    "participant_id": "dspace:participantId",
    "license":        "dct:license",
    "access_rights":  "dct:accessRights",
    "is_sample_of":   "cbm:isSampleOf",
}
_ATTR_LABELS: Dict[str, str] = {
    "participant_id": "Participant ID (ej: urn:dataspace:ayto-alicante)",
    "license":        "Licencia (ej: CC-BY-4.0, proprietary, https://...)",
    "access_rights":  "Acceso (public / restricted / confidential)",
    "is_sample_of":   "Es muestra de (ID del asset padre, o vacío)",
}


def node_collect_governance(state: CatalogState, config: RunnableConfig) -> Dict[str, Any]:
    """Recopila metadatos de gobernanza — Patrón 3: bucle conversacional.

    Flujo por invocación de nodo:
    1. En la PRIMERA llamada (governance_plan vacío): se llama una vez al LLM para
       producir un plan — una lista JSON de grupos {fields, question} que cubre
       TODOS los missing_attrs. Se guarda este plan.
    2. Se extrae el primer grupo del plan y se muestra su pregunta predefinida
       mediante interrupt().
    3. El usuario responde en texto libre (o deja en blanco para saltar el grupo).
    4. Si responde: UNA llamada al LLM (structured_output) para extraer los valores
       de los campos del texto libre.
    5. Se eliminan los atributos rellenados de missing_attrs, se actualiza el plan
       y se retorna.
    6. El router de aristas vuelve a este nodo mientras missing_attrs no esté vacío,
       o avanza a define_policy.

    Diseño clave: el LLM genera TODAS las preguntas en el paso 1, de modo que las
    iteraciones siguientes NO requieren una llamada extra al LLM para generar
    preguntas — solo una llamada para la extracción.
    """
    logger.info("--- node_collect_governance ---")

    missing_attrs: List[str] = list(state.get("missing_attrs") or [])
    catalog: Dict[str, Any] = dict(state.get("catalog") or {})
    gov_plan: List[Dict[str, Any]] = list(state.get("governance_plan") or [])
    llm: ChatOllama = config["configurable"]["llm"]

    if not missing_attrs:
        logger.info("No missing governance attrs — skipping node")
        return {"missing_attrs": [], "governance_plan": []}

    total_groups = state.get("total_groups", 0)
    
    # ── Paso 1 (solo en la primera llamada): se genera el plan de preguntas completo ──
    if not gov_plan:
        field_descriptions = "\n".join(
            f"- {attr}: {_ATTR_LABELS.get(attr, attr)}"
            for attr in missing_attrs
        )
        planning_prompt = (
            f"Eres el asistente de un catálogo de datos en un dataspace federado.\n"
            f"Necesitas obtener del usuario estos {len(missing_attrs)} campos de gobernanza:\n"
            f"{field_descriptions}\n\n"
            f"Agrupa los campos en bloques de 2-3 campos por afinidad temática y escribe "
            f"una pregunta amigable en español para cada bloque.\n"
            f"Indica al usuario que puede dejar campos en blanco si no los conoce."
        )
        try:
            structured_llm = llm.with_structured_output(
                GovernancePlan, method="json_schema"
            )
            plan: GovernancePlan = structured_llm.invoke(planning_prompt)
            gov_plan = [{"fields": g.fields, "question": g.question} for g in plan.groups]
            logger.debug(f"Governance plan generated: {len(gov_plan)} groups")
            logger.debug(f"Governance plan: {gov_plan}")
        except Exception as exc:
            logger.warning(f"Plan generation failed ({exc}) — falling back to one group per field")
            gov_plan = [
                {"fields": [attr], "question": f"¿Cuál es el valor de {_ATTR_LABELS.get(attr, attr)}?"}
                for attr in missing_attrs
            ]
        total_groups = len(gov_plan)
        
        logger.debug(f"Saving newly generated plan with {total_groups} groups to state before asking.")
        return {
            "governance_plan": gov_plan,
            "total_groups": total_groups
        }

    # ── Paso 2: se extrae el primer grupo pendiente ──
    current_group: Dict[str, Any] = gov_plan.pop(0)
    group_fields: List[str] = list(current_group.get("fields", []))
    group_question: str = str(current_group.get("question", ""))

    done_groups = total_groups - len(gov_plan) - 1

    question_display = (
        f"\n[Gobernanza {done_groups + 1}/{total_groups}]\n\n"
        f"{group_question}"
    )

    # ── Paso 3: interrupt — el usuario responde en texto libre (vacío = saltar) ──
    user_response: str = interrupt(question_display)

    remaining_attrs = list(missing_attrs)

    # ── Paso 4: se extraen valores (o se eliminan los campos saltados) ──
    if not user_response.strip():
        # El usuario lo dejó en blanco (saltado): se deja de preguntar por estos campos
        for field in group_fields:
            if field in remaining_attrs:
                remaining_attrs.remove(field)
    else:
        logger.debug(f"Respuesta del usuario para los campos de gobernanza (It: {done_groups + 1}): {user_response}")
        fields_with_labels = "\n".join(
            f"- {attr}: {_ATTR_LABELS.get(attr, attr)}"
            for attr in group_fields
        )
        extraction_prompt = (
            f"Extrae los siguientes campos de gobernanza del texto del usuario.\n\n"
            f"Campos a extraer (clave JSON: descripción):\n{fields_with_labels}\n\n"
            f"Texto del usuario: {user_response}\n\n"
            f"Devuelve SOLO un JSON con las claves: "
            f"participant_id, license, access_rights, is_sample_of.\n"
            f"Usa cadena vacía o null si el campo no se menciona."
        )
        logger.debug(f"Extraction prompt for LLM: {extraction_prompt}")
        try:
            structured_llm = llm.with_structured_output(
                GovernanceParsed, method="json_schema"
            )
            parsed: GovernanceParsed = structured_llm.invoke(extraction_prompt)
            logger.debug(f"Parsed governance fields by structured LLM: {parsed}")
        except Exception as exc:
            logger.warning(f"Structured output extraction failed ({exc}) — skipping group")
            parsed = GovernanceParsed()

        # Se inyectan los valores rellenados en el catálogo y se eliminan de la lista de pendientes
        for attr, catalog_key in _ATTR_TO_CATALOGKEY.items():
            if attr not in group_fields:
                continue  # Campo no preguntado en este grupo

            value = getattr(parsed, attr, "")
            if isinstance(value, str):
                value = value.strip()
            logger.debug(f"Extracted value for '{attr}': {value!r}")

            if value and attr in remaining_attrs:
                catalog[catalog_key] = value
                logger.debug(f"Governance filled: {catalog_key} = {value!r}")

        # También se eliminan los campos saltados dentro de este grupo (no solo el grupo entero).
        # Por ejemplo, si el usuario solo respondió 1 de los 2 campos del grupo, no se vuelve a
        # preguntar por el campo saltado salvo decisión activa contraria. Para evitar bucles
        # infinitos, se eliminan todos los campos de `group_fields` de `remaining_attrs`.
        for field in group_fields:
            if field in remaining_attrs:
                logger.debug(f"Removing field '{field}' from remaining_attrs regardless of whether it was filled or not.")
                remaining_attrs.remove(field)

    summary_parts = [
        f"- {_ATTR_LABELS[a]}: {catalog.get(_ATTR_TO_CATALOGKEY[a], '(vacío)')}"
        for a in _ATTR_TO_CATALOGKEY
        if a in group_fields
    ]
    gov_summary = "Gobernanza actualizada en este paso:\n" + "\n".join(summary_parts) if summary_parts else "Sin cambios en este paso."
    # DEBUG (no INFO): el bucle CLI ya imprime el AIMessage con este mismo contenido,
    # y duplicaría el mensaje por consola al elevar LOG_LEVEL a INFO.
    logger.debug(gov_summary)

    return {
        "catalog": catalog,
        "missing_attrs": remaining_attrs,
        "governance_plan": gov_plan,
        "total_groups": total_groups,
        "messages": [
            HumanMessage(content=user_response),
            AIMessage(content=gov_summary),
        ],
    }


# ── Menú de patrones ODRL ────────────────────────────────────────────────────

_PATTERN_LIST = list(POLICY_PATTERNS.keys())

# Cadena precomputada con todos los valores de acción ODRL válidos (se usa en el prompt LLM de política personalizada)
_ODRL_ACTIONS_STR: str = ", ".join(a.value for a in Action)


def _build_policy_menu() -> str:
    """Devuelve la cadena del menú numerado para el interrupt de política."""
    lines = ["\nElige una política de acceso para este dataset:\n"]
    for i, (name, info) in enumerate(POLICY_PATTERNS.items(), start=1):
        lines.append(f"  {i:>2}. {name:<22} — {info['description']}")
    lines.append("")
    lines.append("  Escribe el número o el nombre del patrón.")
    lines.append("  Escribe 'custom' para describir una política personalizada.")
    lines.append("  Deja en blanco (Enter) para dejar sin política.")
    return "\n".join(lines)


def node_define_policy(state: CatalogState, config: RunnableConfig) -> Dict[str, Any]:
    """Permite al usuario definir la política ODRL — Patrón 4: menú + LLM personalizado.

    Fase 1 (interrupt 1):
        Se presenta un menú numerado de ``POLICY_PATTERNS`` predefinidos.
        - Número/nombre → se aplica el patrón predefinido → fin.
        - Vacío        → se omite; queda como placeholder → fin.
        - 'custom'     → se pasa a la Fase 2.

    Fase 2 (interrupt 2, solo si 'custom'):
        El usuario describe la política en español.
        El LLM convierte la descripción a ``CustomPolicySpec`` (structured output).
        Python construye ``ODRLPolicy`` a partir de la spec y serializa a JSON-LD.
    """
    logger.info("--- node_define_policy ---")

    catalog = state.get("catalog") or {}
    asset_id = catalog.get("@id", state.get("dataset_id", ""))
    llm: ChatOllama = config["configurable"]["llm"]

    # ── Fase 1: menú de patrones ──
    user_choice: str = interrupt(_build_policy_menu())
    choice = user_choice.strip().lower()

    updated_catalog = dict(catalog)

    # ── Vacío → omitir ──
    if not choice:
        logger.info("User skipped policy — leaving placeholder")
        return {
            "catalog": updated_catalog,
            "messages": [
                HumanMessage(content=user_choice),
                AIMessage(content="Política omitida — se dejará como placeholder."),
            ],
        }

    # ── Se resuelve número o nombre → clave de patrón ──
    pattern_key: Optional[str] = None
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(_PATTERN_LIST):
            pattern_key = _PATTERN_LIST[idx]
    elif choice in POLICY_PATTERNS:
        pattern_key = choice

    if pattern_key:
        # Se aplica el patrón predefinido
        policy = DataSpaceProfile.create_policy_from_pattern(
            pattern_name=pattern_key, asset_id=asset_id
        )
        policy_jsonld = to_dataspace_jsonld(policy, asset_id=asset_id)
        updated_catalog["odrl:hasPolicy"] = policy_jsonld

        info = POLICY_PATTERNS[pattern_key]
        summary = (
            f"Política aplicada: **{pattern_key}**\n"
            f"- Descripción: {info['description']}\n"
            f"- Permisos: {[p['action'] for p in info.get('permissions', [])]}\n"
            f"- Prohibiciones: {info.get('prohibitions', [])}"
        )
        logger.info(f"Predefined policy applied: {pattern_key} → asset {asset_id}")
        return {
            "catalog": updated_catalog,
            "messages": [
                HumanMessage(content=user_choice),
                AIMessage(content=summary),
            ],
        }

    if choice != "custom":
        # Entrada no reconocida → se trata como skip
        logger.warning(f"Unrecognised policy choice '{choice}' — leaving empty")
        return {
            "catalog": updated_catalog,
            "messages": [
                HumanMessage(content=user_choice),
                AIMessage(content=f"Entrada no reconocida ('{choice}'). Política omitida."),
            ],
        }

    # ── Fase 2: política personalizada vía LLM ──
    actions_list = _ODRL_ACTIONS_STR
    custom_question = (
        "Describe en lenguaje natural la política de acceso que quieres.\n"
        "Ejemplos:\n"
        "  - 'Solo lectura para investigadores, prohibido vender o exportar'\n"
        "  - 'Acceso libre con atribución obligatoria y borrado a los 30 días'\n"
        "  - 'Solo uso comercial con compensación, prohibido distribuir'\n"
        "  - 'Solo poder acceder a la media de las columnas numéricas'\n"
    )
    user_policy_text: str = interrupt(custom_question)

    if not user_policy_text.strip():
        logger.info("User gave empty custom policy — leaving placeholder")
        return {
            "catalog": updated_catalog,
            "messages": [
                HumanMessage(content=user_policy_text),
                AIMessage(content="Política personalizada vacía — omitida."),
            ],
        }

    # El LLM convierte lenguaje natural → CustomPolicySpec (modelo ODRL completo)
    extraction_prompt = (
        f"Eres un experto en ODRL (Open Digital Rights Language).\n"
        f"Convierte la siguiente descripción de política en una especificación ODRL.\n\n"
        f"Descripción: {user_policy_text}\n\n"
        f"Acciones disponibles: {_ODRL_ACTIONS_STR}\n\n"
        f"Devuelve un JSON con esta estructura:\n"
        f"{{\n"
        f"  \"permissions\": [{{\n"
        f"    \"action\": \"read\",\n"
        f"    \"duties\": [\"attribute\"],\n"
        f"    \"constraints\": [{{\"left_operand\": \"purpose\", \"operator\": \"isAnyOf\", \"right_operand\": [\"research\"]}}],\n"
        f"    \"transformations\": [{{\"action\": \"anonymize\", \"target\": \"nombre\", \"method\": \"\"}}]\n"
        f"  }}],\n"
        f"  \"prohibitions\": [\"sell\", \"export\"]\n"
        f"}}\n\n"
        f"REGLAS MUY IMPORTANTES:\n"
        f"1. Usa solo acciones válidas de la lista disponible.\n"
        f"2. duties: obligaciones (ej: attribute si dicen 'con atribución').\n"
        f"3. constraints: restricciones (ej: purpose isAnyOf research si dicen 'para investigacion').\n"
        f"4. transformations: Si el usuario pide acceder solo a medias, promedios, agregaciones, o anonimizar columnas concretas (no datos de filas), DEBES incluir un bloque 'transformations' con action='aggregate' o 'anonymize'.\n"
        f"Ej: si dicen 'media de columnas', anade: {{\"action\": \"aggregate\", \"target\": \"all_numeric\", \"method\": \"mean\"}}\n"
        f"5. Si algún campo no aplica, usa lista vacía."
    )
    try:
        structured_llm = llm.with_structured_output(
            CustomPolicySpec, method="json_schema"
        )
        spec: CustomPolicySpec = structured_llm.invoke(extraction_prompt)
    except Exception as exc:
        logger.warning(f"Custom policy LLM extraction failed: {exc} — skipping")
        return {
            "catalog": updated_catalog,
            "messages": [
                HumanMessage(content=user_policy_text),
                AIMessage(content=f"No se pudo procesar la política: {exc}. Se omite."),
            ],
        }

    # Se delega la construcción a builder.py — maneja todos los tipos ODRL
    custom_policy = build_policy_from_spec(spec, asset_id=asset_id)
    policy_jsonld = to_dataspace_jsonld(custom_policy, asset_id=asset_id)
    updated_catalog["odrl:hasPolicy"] = policy_jsonld

    perm_actions = [p.action for p in spec.permissions]
    proh_actions = list(spec.prohibitions)
    
    # Renderizamos transformaciones y restricciones de forma amigable
    friendly_permissions = []
    for p in spec.permissions:
        txt = f"- Puede {p.action}"
        if p.constraints:
            cstr = [f"{c.left_operand} {c.operator} {c.right_operand}" for c in p.constraints]
            txt += f" (Restricciones: {', '.join(cstr)})"
        if p.duties:
            txt += f" (Deberes: {', '.join(p.duties)})"
        if p.transformations:
            tstr = [f"{t.action} sobre {t.target}" for t in p.transformations]
            txt += f" [Se modificará aplicando: {', '.join(tstr)}]"
        friendly_permissions.append(txt)
        
    friendly_permissions_str = "\n".join(friendly_permissions) if friendly_permissions else "- Ninguno"
    friendly_prohibitions_str = "\n".join(f"- {p}" for p in proh_actions) if proh_actions else "- Ninguna"

    summary = (
        f"Política ODRL personalizada definida:\n\n"
        f"Permisos detallados:\n{friendly_permissions_str}\n\n"
        f"Prohibiciones absolutas:\n{friendly_prohibitions_str}\n\n"
        f"Política inyectada en el catálogo correctamente."
    )
    logger.info(f"Custom policy built for asset {asset_id}: perms={perm_actions}, prohib={proh_actions}")

    return {
        "catalog": updated_catalog,
        "messages": [
            HumanMessage(content=user_policy_text),
            AIMessage(content=summary),
        ],
    }


def node_save_catalog(state: CatalogState) -> Dict[str, Any]:
    """Valida la estructura del catálogo y la guarda en disco como JSON-LD.

    El catálogo se persiste en ``schemas/catalogs/{asset_id}_v1.json``.
    El fichero respeta la estructura JSON-LD exacta del dataspace.
    """
    logger.info("--- node_save_catalog ---")
    catalog_jsonld = state.get("catalog")

    if not isinstance(catalog_jsonld, dict):
        return {
            "catalog_status": CatalogStatus.METADATA_GENERATION_FAILED,
            "messages": [AIMessage(content="Error: no catalog data to save.")],
        }

    # ── Validación estructural básica ──
    required_keys = {"@id", "@type", "dct:title", "dcat:distribution", "@context"}
    missing = required_keys - set(catalog_jsonld.keys())
    if missing:
        logger.error(f"Catalog missing required JSON-LD keys: {missing}")
        return {
            "catalog_status": CatalogStatus.METADATA_GENERATION_FAILED,
            "messages": [
                AIMessage(content=f"Validation error: missing keys: {missing}")
            ],
        }

    # ── Política ODRL por defecto en modo headless ──
    # Si el catálogo no trae política con permisos declarados (caso típico
    # del modo batch sin revisión humana, en el que ``to_jsonld()`` deja un
    # esqueleto ``odrl:hasPolicy`` vacío), se aplica ``open_access`` por
    # defecto. Sin esto, el agente de extracción evaluaría una política sin
    # permisos y denegaría todas las acciones. ``open_access`` permite
    # ``read``, ``query`` y ``aggregate`` con atribución como única
    # obligación, lo cual coincide con la semántica esperada para datasets
    # abiertos.
    existing_policy = catalog_jsonld.get("odrl:hasPolicy") or {}
    perms = existing_policy.get("odrl:permission") or existing_policy.get("permission")
    has_permissions = bool(perms) if not isinstance(perms, dict) else bool(perms)
    if not has_permissions:
        from utils.odrl.profile import DataSpaceProfile
        from utils.odrl.serializer import to_dataspace_jsonld
        asset_id_for_policy = catalog_jsonld.get("@id", "unknown")
        default_policy = DataSpaceProfile.create_policy_from_pattern(
            pattern_name="open_access",
            asset_id=asset_id_for_policy,
        )
        catalog_jsonld["odrl:hasPolicy"] = to_dataspace_jsonld(default_policy)
        logger.info(
            f"Política ODRL ausente o sin permisos; aplicado patrón 'open_access' "
            f"por defecto a '{asset_id_for_policy}'."
        )

    # ── Se guarda en fichero JSON ──
    asset_id = catalog_jsonld.get("@id", "unknown")
    output_dir = Path("schemas/catalogs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{asset_id}_v1.json"

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(catalog_jsonld, fh, indent=2, ensure_ascii=False)

    logger.info(f"Catalog saved to {output_path}")

    dist_count = len(catalog_jsonld.get("dcat:distribution", []))
    field_count = 0
    if catalog_jsonld.get("dcat:distribution"):
        data_dict = catalog_jsonld["dcat:distribution"][0].get("cbm:hasDataDictionary", {})
        field_count = len(data_dict.get("cbm:hasField", []))

    return {
        "catalog_status": CatalogStatus.COMPLETED,
        "messages": [
            AIMessage(
                content=(
                    f"Catalog saved successfully!\n"
                    f"- File: {output_path}\n"
                    f"- Asset ID: {asset_id}\n"
                    f"- Title: {catalog_jsonld.get('dct:title', '')}\n"
                    f"- Distributions: {dist_count}\n"
                    f"- Fields: {field_count}"
                )
            )
        ],
    }


# ─── 4) Enrutamiento ───────────────────────────────────────────────────────────

def route_after_load(state: CatalogState) -> str:
    """Enrutamiento tras la carga: continuar a la generación de metadatos o terminar en error."""
    status = state.get("catalog_status", "")
    if status in (
        CatalogStatus.DATASET_INVALID,
        CatalogStatus.DATASET_EMPTY,
        CatalogStatus.DATASET_UNREACHABLE,
    ):
        return END
    return "generate_metadata"


def route_after_generate(state: CatalogState) -> str:
    """Enrutamiento tras la generación: revisión si éxito, reintento o fin si falla."""
    status = state.get("catalog_status", "")
    iterations = state.get("iterations", 0)
    max_iterations = state.get("max_iterations", 3)

    if status == CatalogStatus.METADATA_GENERATION_FAILED:
        if iterations < max_iterations:
            return "generate_metadata"  # reintentar llamada al LLM
        return END
    return "review"


def route_after_generate_headless(state: CatalogState) -> str:
    """Enrutamiento usado en modo batch headless — omite revisión y gobernanza."""
    status = state.get("catalog_status", "")
    iterations = state.get("iterations", 0)
    max_iterations = state.get("max_iterations", 3)
    if status == CatalogStatus.METADATA_GENERATION_FAILED:
        if iterations < max_iterations:
            return "generate_metadata"
        return END
    return "save_catalog"


def route_after_governance(state: CatalogState) -> str:
    """Bucle de collect_governance mientras queden atributos pendientes; después avanza."""
    missing = list(state.get("missing_attrs") or [])
    if missing:
        return "collect_governance"   # bucle: aún hay campos por rellenar
    return "define_policy"            # todo listo: se procede a la política


def build_graph(skip_review: bool = False) -> StateGraph:
    """Construye el LangGraph para la generación de catálogos.

    Flujo (skip_review=False, interactivo):
        START → load_and_inspect → generate_metadata → review
        review → save_catalog  (aprobado)  → END
        review → generate_metadata  (bucle de feedback)

    Flujo (skip_review=True, batch headless):
        START → load_and_inspect → generate_metadata → save_catalog → END
    """
    builder = StateGraph(CatalogState)

    # ── Nodos ──
    builder.add_node("load_and_inspect", node_load_and_inspect)
    builder.add_node("generate_metadata", node_generate_metadata)
    builder.add_node("review", node_review)
    builder.add_node("collect_governance", node_collect_governance)
    builder.add_node("define_policy", node_define_policy)
    builder.add_node("save_catalog", node_save_catalog)

    # ── Aristas ──
    builder.add_edge(START, "load_and_inspect")
    builder.add_conditional_edges("load_and_inspect", route_after_load)

    if skip_review:
        builder.add_conditional_edges("generate_metadata", route_after_generate_headless)
    else:
        # Modo interactivo: se pasa al nodo de revisión humana.
        builder.add_conditional_edges("generate_metadata", route_after_generate)
        # Gobernanza vuelve sobre sí mientras missing_attrs no esté vacío,
        # y luego avanza a define_policy.
        builder.add_conditional_edges("collect_governance", route_after_governance)
        builder.add_edge("define_policy", "save_catalog")

    # El nodo de revisión usa Command(goto=...) para enrutado dinámico internamente.
    builder.add_edge("save_catalog", END)

    return builder


# ─── 5) Punto de entrada CLI ───────────────────────────────────────────────────

def main() -> None:
    """Ejecuta el agente de generación de catálogos desde la línea de comandos.

    Uso:
        Fichero único: uv run python catalog_agent.py <dataset_file_path> [dataset_id]
        Modo batch:    uv run python catalog_agent.py --batch [--with-review]
    """
    import argparse

    parser = argparse.ArgumentParser(description="Catalog Generation Agent")
    parser.add_argument("file_path", nargs="?", help="Path to a single dataset file")
    parser.add_argument("dataset_id", nargs="?", default="", help="Optional specific ID for the dataset")
    parser.add_argument("--batch", action="store_true", help="Run in batch mode over datasets/raw-data/")
    parser.add_argument("--with-review", action="store_true", help="Enable interactive human review in batch mode")
    parser.add_argument(
        "--model",
        default="llama3.1",
        help=(
            "Identificador de modelo en eval/models.yaml (o un tag Ollama directo). "
            "Por defecto 'llama3.1' (8B): mejor balance latencia/calidad para "
            "la extracción de gobernanza. qwen3 da resultados algo mejores pero "
            "es notablemente más lento."
        ),
    )

    args = parser.parse_args()

    print("=== Catalog Generation Agent ===")
    print("Generates dataspace-compatible JSON-LD catalogs from dataset files.\n")

    if args.batch:
        from utils.batch_catalog import run_batch_catalog
        base_dir = "datasets/raw-data/"
        skip_review = not args.with_review

        mode_str = "Headless Auto-Approve" if skip_review else "Interactive Review"
        print(f"Running in BATCH mode ({mode_str})")
        print(f"Target directory: {base_dir}\n")

        stats = run_batch_catalog(
            base_dir=base_dir, skip_review=skip_review, model_id=args.model
        )
        print("\n=== Batch Complete ===")
        print(f"Total processed : {stats['processed']}")
        print(f"Total skipped   : {stats['skipped']} (cache match)")
        print(f"Total failed    : {stats['failed']}")
        sys.exit(0 if stats["failed"] == 0 else 1)

    # ── Modo fichero único ──
    if not args.file_path:
        parser.print_help()
        sys.exit(1)

    file_path: str = args.file_path
    dataset_id: str = args.dataset_id or f"dataset-{uuid.uuid4().hex[:8]}"

    if not os.path.exists(file_path):
        print(f"Error: file not found: {file_path}")
        sys.exit(1)

    # ── Modo interactivo: se usan los nodos de revisión + gobernanza + política ──
    skip_review = not args.with_review

    llm = build_llm(args.model)

    # ── Se construye el grafo con checkpointer en memoria ──
    memory = MemorySaver()
    graph = build_graph(skip_review=skip_review).compile(checkpointer=memory)

    # ── Estado inicial ──
    initial_state: CatalogState = {
        "file_path": os.path.abspath(file_path),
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
        "missing_attrs": [],
        "governance_plan": [],
        "total_groups": 0,
    }

    thread_id = f"catalog_{dataset_id}"
    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id,
            "llm": llm,
        },
    }

    printed_messages: set[tuple] = set()
    input_data: Union[CatalogState, Command] = initial_state

    print(f"Processing: {file_path}")
    print(f"Dataset ID: {dataset_id}")
    print(f"Mode: {'Interactive (with review, governance & policy)' if not skip_review else 'Headless'}\n")

    while True:
        try:
            final_state = None

            for chunk in graph.stream(
                input_data, config=config, stream_mode="values",
            ):
                final_state = chunk

                # Se imprimen los nuevos mensajes del agente
                for idx, msg in enumerate(final_state.get("messages", [])):
                    msg_key = (idx, getattr(msg, "content", "")[:50])
                    if isinstance(msg, AIMessage) and msg_key not in printed_messages:
                        print(f"\n{msg.content}")
                        printed_messages.add(msg_key)

            if not final_state:
                break

            # ── Comprobación de estados terminales ──
            status = final_state.get("catalog_status", "")

            if status == CatalogStatus.COMPLETED:
                print("\n=== Done ===")
                break

            if status in (
                CatalogStatus.DATASET_INVALID,
                CatalogStatus.DATASET_EMPTY,
                CatalogStatus.DATASET_UNREACHABLE,
                CatalogStatus.METADATA_GENERATION_FAILED,
            ):
                print(f"\n=== Terminated: {status} ===")
                break

            # ── Gestión del interrupt (human-in-the-loop) ──
            interrupt_data = final_state.get("__interrupt__")
            if interrupt_data:
                prompt = (
                    interrupt_data[0].value
                    if hasattr(interrupt_data[0], "value")
                    else str(interrupt_data[0])
                )
                print(f"\n>>> {prompt}")
                user_input = input(">>> You: ")
                input_data = Command(resume=user_input)
                continue

            break  # Grafo completado correctamente

        except KeyboardInterrupt:
            print("\n\nSession interrupted by user.")
            break
        except Exception as exc:
            logger.error(f"Error: {exc}")
            import traceback
            traceback.print_exc()
            break


if __name__ == "__main__":
    main()
