"""
Inferencia multi-señal del tipo de columna, con énfasis en la detección de tipos
temporales.

Metodología
-----------
El pipeline de detección combina tres señales complementarias siguiendo la
filosofía de feature-engineering descrita en la literatura sobre detección
semántica de tipos:

[1] Hulsebos et al. "Sherlock: A Deep Learning Approach to Semantic Data
    Type Detection." KDD 2019. https://doi.org/10.1145/3292500.3330993
    → Motiva el uso de rasgos del *encabezado de columna* junto a las
      estadísticas de los valores. Las palabras clave del encabezado son
      una señal fuerte para columnas temporales (p.ej. "fecha", "año",
      "periodo") incluso cuando los valores son enteros ambiguos como
      1, 2 … 12.

[2] van den Burg et al. "Wrangling Messy CSV Files by Detecting Row and Type
    Patterns." Data Mining and Knowledge Discovery, 2019.
    https://doi.org/10.1007/s10618-019-00646-y
    → Motiva el *coverage threshold*: una columna se clasifica como tipo T
      si ≥ COVERAGE_THRESHOLD de sus valores no nulos parsea como T,
      tolerando una pequeña fracción de entradas sucias/nulas sin descartar
      la señal.

[3] Zhang et al. "Sato: Contextual Semantic Type Detection in Tables."
    PVLDB 2020. https://doi.org/10.14778/3407790.3407793
    → Motiva comprobar múltiples formatos candidatos por columna y combinar
      rasgos estadísticos con contexto estructural (nombre de columna).

El resultado es un detector ligero, sin dependencias, que supera a una
llamada ingenua a pd.to_datetime() en:
  - Formatos de fecha españoles (dd/mm/yyyy, dd-mm-yyyy)
  - Cadenas de período / trimestre (T1 2024, 2024Q1, 2024-01)
  - Columnas de año implícitas (enteros en [1900, 2100] + nombre temporal)
  - Columnas de mes implícitas (enteros en [1, 12] + "mes"/"month" en el nombre)
"""
from __future__ import annotations

import re
from datetime import datetime as _dt
from typing import Optional, Tuple

import pandas as pd

from models.catalog import ColumnType

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

COVERAGE_THRESHOLD: float = 0.80  # ≥80 % de los valores no nulos debe encajar [2]

# Formatos strptime explícitos probados en orden (de más específico a menos).
# Inspirado en el catálogo de formatos de van den Burg et al. [2].
DATE_FORMATS: list[str] = [
    "%Y-%m-%d",    # ISO 8601             2024-03-15
    "%d/%m/%Y",    # Europeo              15/03/2024
    "%d-%m-%Y",    # Europeo con guión    15-03-2024
    "%d/%m/%y",    # Europeo año corto    15/03/24
    "%m/%d/%Y",    # Americano            03/15/2024
    "%Y/%m/%d",    # Asiático             2024/03/15
    "%d.%m.%Y",    # Centroeuropeo        15.03.2024
    "%d.%m.%y",    # Centroeuropeo corto  15.03.24
    "%Y%m%d",      # Compacto             20240315
]

DATETIME_FORMATS: list[str] = [
    "%Y-%m-%d %H:%M:%S",       # 2024-03-15 14:30:00
    "%Y-%m-%dT%H:%M:%S",       # ISO 8601 separador T
    "%Y-%m-%dT%H:%M:%SZ",      # ISO 8601 UTC
    "%Y-%m-%dT%H:%M:%S.%f",    # con microsegundos
    "%d/%m/%Y %H:%M:%S",       # Europeo + hora
    "%d/%m/%Y %H:%M",          # Europeo + hora (sin segundos)
]

# Patrones regex para cadenas de período/trimestre (case-insensitive).
# Cubre los formatos usados en el dataset del agua de Alicante (T1 2024, etc.).
PERIOD_PATTERNS: list[str] = [
    r"^T[1-4]\s*[/\-]?\s*\d{4}$",          # T1 2024 | T1/2024 | T1-2024
    r"^\d{4}\s*[/\-]?\s*T[1-4]$",          # 2024 T1 | 2024/T1
    r"^\d{4}\s*Q[1-4]$",                    # 2024Q1 | 2024 Q1
    r"^Q[1-4]\s*[/\-]\s*\d{4}$",           # Q1/2024 | Q1-2024
    r"^\d{4}[/\-](0[1-9]|1[0-2])$",        # 2024-01 | 2024/01 (year-month)
    r"^(0[1-9]|1[0-2])[/\-]\d{4}$",        # 01/2024 | 01-2024 (month-year)
]

# Palabras clave temporales en español e inglés para detección por encabezado [1].
# Hace match por substring: "fecha_factura" → match en "fecha".
TEMPORAL_KEYWORDS: frozenset[str] = frozenset({
    # Español
    "fecha", "año", "mes", "dia", "trimestre", "periodo",
    "hora", "tiempo", "momento", "plazo", "emision", "vencimiento",
    "inicio", "fin", "desde", "hasta", "registro", "lectura",
    # Inglés
    "date", "year", "month", "day", "quarter", "period",
    "hour", "time", "timestamp", "datetime",
})

# Subconjunto de palabras clave que indican fuertemente una columna de solo mes.
MONTH_KEYWORDS: frozenset[str] = frozenset({"mes", "month"})

# Tokens temporales cortos — se hacen match SOLO como *tokens enteros* (tras
# trocear el nombre de la columna por separadores no-alfanuméricos) para
# evitar falsos positivos como "humano" / "verano" / "company" haciendo
# match por substring.
TEMPORAL_SHORT_TOKENS: frozenset[str] = frozenset({"ano", "anyo", "any"})

# Se usa para tokenizar los nombres de columna en la comprobación de tokens cortos.
_TOKEN_SPLIT = re.compile(r"[^a-z0-9áéíóúñü]+")

# Literales booleanos reconocidos en columnas de cadena. Comparación en minúsculas.
# "1"/"0" se excluye intencionadamente: esas columnas se autocoercen a int por
# pd.read_csv mucho antes de llegar al detector, y tratarlas como booleano
# entraría en conflicto con flags / IDs enteros genuinos.
BOOLEAN_STRINGS: frozenset[str] = frozenset({
    "true", "false",
    "yes", "no",
    "si", "sí", "no",
    "verdadero", "falso",
    "t", "f",
})

# Rango de año plausible para reclasificación entero→año.
YEAR_MIN: int = 1900
YEAR_MAX: int = 2100


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _has_temporal_name(col_name: str) -> bool:
    """Devuelve True si el nombre de columna lleva una señal temporal.

    Implementa la señal de header-feature de Sherlock [1] con dos capas:
    1. Match por substring contra ``TEMPORAL_KEYWORDS`` (fecha, year, month…).
    2. Match por token entero contra ``TEMPORAL_SHORT_TOKENS`` (ano, anyo, any)
       — son demasiado cortos para hacer substring de forma segura (chocan
       con "humano", "verano", "company"…), así que se tokeniza el nombre
       de la columna por separadores no-alfanuméricos y se comparan los
       tokens individualmente.
    """
    lower = col_name.lower()
    if any(kw in lower for kw in TEMPORAL_KEYWORDS):
        return True
    tokens = {t for t in _TOKEN_SPLIT.split(lower) if t}
    return bool(tokens & TEMPORAL_SHORT_TOKENS)


def _has_month_name(col_name: str) -> bool:
    """Devuelve True si el nombre de columna se refiere explícitamente a una dimensión de mes."""
    lower = col_name.lower()
    return any(kw in lower for kw in MONTH_KEYWORDS)


def _format_coverage(values: pd.Series, formats: list[str]) -> float:
    """Fracción de valores parseables con *alguno* de los formatos strptime dados.

    Implementa el enfoque de umbral de cobertura de van den Burg et al. [2]:
    se clasifica como tipo T cuando la cobertura es ≥ COVERAGE_THRESHOLD,
    tolerando ruido.
    """
    if values.empty:
        return 0.0
    hits = 0
    for raw in values:
        s = str(raw).strip()
        for fmt in formats:
            try:
                _dt.strptime(s, fmt)
                hits += 1
                break
            except (ValueError, TypeError):
                continue
    return hits / len(values)


def _period_coverage(values: pd.Series) -> float:
    """Fracción de valores que matchean algún patrón regex de período/trimestre."""
    if values.empty:
        return 0.0
    compiled = [re.compile(p, re.IGNORECASE) for p in PERIOD_PATTERNS]
    hits = sum(
        1 for v in values if any(pat.match(str(v).strip()) for pat in compiled)
    )
    return hits / len(values)


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def detect_date_type(
    series: pd.Series,
    col_name: str = "",
) -> Optional[Tuple[ColumnType, str]]:
    """Detector multi-señal del tipo temporal.

    Aplica tres señales complementarias por orden de prioridad y devuelve
    ``(ColumnType, hint_string)`` cuando la columna es temporal, ``None``
    en caso contrario. El ``hint_string`` se reenvía al prompt del LLM en
    ``node_generate_metadata`` para mejorar las descripciones semánticas.

    Señales (de mayor a menor prioridad)
    -------------------------------------
    1. Cobertura de formato DATETIME ≥ COVERAGE_THRESHOLD
    2. Cobertura de formato DATE ≥ COVERAGE_THRESHOLD
    3. Cobertura de patrón período/trimestre ≥ COVERAGE_THRESHOLD
    4. Nombre de columna temporal + valores enteros en rango plausible [1900-2100]
    5. Nombre de columna de mes + valores enteros en [1, 12]

    Las señales 4 y 5 se activan solo cuando el nombre de la columna
    contiene una palabra clave temporal, siguiendo la metodología de
    header-feature de Sherlock [1].
    """
    clean = series.dropna().astype(str).str.strip()
    if clean.empty:
        return None

    # ── Señal 1: DATETIME ─────────────────────────────────────────────────
    dt_cov = _format_coverage(clean, DATETIME_FORMATS)
    if dt_cov >= COVERAGE_THRESHOLD:
        return (ColumnType.DATETIME, f"datetime — coverage {dt_cov:.0%}")

    # ── Señal 2: DATE ─────────────────────────────────────────────────────
    d_cov = _format_coverage(clean, DATE_FORMATS)
    if d_cov >= COVERAGE_THRESHOLD:
        return (ColumnType.DATE, f"date — coverage {d_cov:.0%}")

    # ── Señal 3: Período / trimestre ──────────────────────────────────────
    p_cov = _period_coverage(clean)
    if p_cov >= COVERAGE_THRESHOLD:
        return (ColumnType.PERIOD, f"period/quarter — coverage {p_cov:.0%}")

    # Las señales 4 y 5 requieren un nombre de columna temporal (header signal Sherlock [1])
    if not _has_temporal_name(col_name):
        return None

    # ── Señal 4: enteros que representan año ──────────────────────────────
    try:
        nums = pd.to_numeric(series.dropna(), errors="coerce").dropna()
        if not nums.empty:
            year_mask = (nums >= YEAR_MIN) & (nums <= YEAR_MAX) & (nums % 1 == 0)
            if year_mask.sum() / len(nums) >= COVERAGE_THRESHOLD:
                return (ColumnType.PERIOD, "year — integer reclassified via temporal name")
    except Exception:
        pass

    # ── Señal 5: enteros que representan mes [1, 12] ──────────────────────
    if _has_month_name(col_name):
        try:
            nums = pd.to_numeric(series.dropna(), errors="coerce").dropna()
            if not nums.empty:
                month_mask = (nums >= 1) & (nums <= 12) & (nums % 1 == 0)
                if month_mask.sum() / len(nums) >= COVERAGE_THRESHOLD:
                    return (ColumnType.PERIOD, "month — integer reclassified via month name")
        except Exception:
            pass

    return None


def infer_column_type(series: pd.Series) -> Tuple[ColumnType, Optional[str]]:
    """Infiere ColumnType y una pista temporal opcional para una Series de pandas.

    Returns
    -------
    col_type : ColumnType
    temporal_hint : str or None
        No-None solo para columnas DATE / DATETIME / PERIOD. Describe qué
        señal se disparó y el formato detectado (p.ej. "date — coverage 95%").
        Se pasa al prompt del LLM para que pueda generar descripciones precisas.

    Orden de detección
    ------------------
    1. Series vacía → UNKNOWN
    2. infer_dtype de pandas para boolean / float → mapeo directo
    3. datetime/date de pandas → DATETIME
    4. Rama de enteros:
       a. Se intenta reclasificación temporal (year/month vía detect_date_type)
       b. Si no, INTEGER
    5. Rama de string/mixto:
       a. Formato numérico español (1.234,56 → FLOAT/INTEGER)
       b. Detección temporal vía detect_date_type
       c. Si no, STRING
    6. Cualquier otra cosa → UNKNOWN
    """
    col_name = str(series.name) if series.name is not None else ""
    non_null = series.dropna()

    if non_null.empty:
        return ColumnType.UNKNOWN, None

    inferred = pd.api.types.infer_dtype(non_null, skipna=True)

    # ── boolean ───────────────────────────────────────────────────────────
    if inferred == "boolean":
        return ColumnType.BOOLEAN, None

    # ── float ─────────────────────────────────────────────────────────────
    if inferred in ("floating", "mixed-integer-float", "decimal"):
        return ColumnType.FLOAT, None

    # ── datetime nativo de pandas ─────────────────────────────────────────
    if inferred in ("datetime", "datetime64", "date"):
        return ColumnType.DATETIME, "datetime — pandas native"

    # ── rama de enteros ──────────────────────────────────────────────────
    if inferred in ("integer", "mixed-integer"):
        result = detect_date_type(non_null, col_name)
        if result:
            return result
        return ColumnType.INTEGER, None

    # ── rama de string / mixto ────────────────────────────────────────────
    if inferred in ("string", "mixed"):
        stringified = non_null.astype(str).str.strip()

        # 1. Literales booleanos ("true"/"false", "sí"/"no", …) por encima
        #    del umbral de cobertura. Se ejecuta primero porque, de lo
        #    contrario, las cadenas booleanas caerían a STRING. "1"/"0" no
        #    están en el conjunto intencionadamente (se autocoercen a int
        #    por pd.read_csv y nunca llegan aquí).
        lowered = stringified.str.lower()
        bool_hits = lowered.isin(BOOLEAN_STRINGS).sum()
        if bool_hits / len(lowered) >= COVERAGE_THRESHOLD:
            return ColumnType.BOOLEAN, None

        # 2. Formato numérico español ("1.234,56"). Se gatilla por presencia
        #    de coma: la coma es la marca *distintiva* de la notación
        #    europea; sin ella, una pasada que elimine puntos corrompería
        #    fechas ("15.03.2024"), IPs o códigos postales ("03001" → 3001).
        #    flt-04 en el corpus ejercita el caso legítimo ("850,25",
        #    "1.234,56" — ambos llevan coma).
        if stringified.str.contains(",", regex=False).any():
            try:
                clean = (
                    stringified
                    .str.replace(r"\.", "", regex=True)
                    .str.replace(",", ".", regex=False)
                )
                numeric = pd.to_numeric(clean, errors="raise")
                if pd.api.types.is_float_dtype(numeric):
                    return ColumnType.FLOAT, None
                return ColumnType.INTEGER, None
            except (ValueError, TypeError):
                pass

        # 3. Detección temporal multi-señal
        result = detect_date_type(non_null, col_name)
        if result:
            return result

        return ColumnType.STRING, None

    return ColumnType.UNKNOWN, None
