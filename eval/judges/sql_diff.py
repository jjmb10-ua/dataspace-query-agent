"""Juez de similitud SQL basado en comparación de firmas AST (sqlglot).

Por qué una firma y no igualdad de AST completa
-----------------------------------------------
Dos cadenas SQL pueden ser sintácticamente distintas pero semánticamente
equivalentes ("SELECT COUNT(*) FROM t" vs "SELECT COUNT(1) FROM t"), y
también pueden ser sintácticamente idénticas pero escritas con SELECT
items reordenados, alias distintos o identificadores entre comillas o
sin ellas. Exigir igualdad estricta de AST penalizaría respuestas
correctas que tomen un camino distinto.

En su lugar este juez extrae una *firma* — un conjunto de rasgos
estructurales que cualquier SQL equivalente debe compartir — y reporta
F1 componente a componente contra la firma gold. Los rasgos capturados son:

  * **tables**       : el conjunto de tablas/alias referenciados (FROM/JOIN)
  * **select_cols**  : las columnas no agregadas del SELECT
  * **aggregations** : parejas (función, columna_objetivo) (COUNT(*), AVG(Edad)…)
  * **group_by**     : columnas listadas en GROUP BY
  * **has_join**     : booleano — hay algún JOIN
  * **has_where**    : booleano — hay alguna cláusula WHERE

Los identificadores se normalizan (minúsculas, sin acentos, sin comillas,
sin prefijos de tabla) de modo que ``"t.Distrito"`` casa con ``"Distrito"``
y ``"Distrito"`` casa con ``"distrito"``. El macro score promedia los
cuatro componentes F1 con los dos indicadores binarios.

Para las consultas ambiguas / summarizability-invalid el SQL gold es
``None``; en ese caso el bench trata el caso como "no puntuado" y el juez
no se invoca en absoluto.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import sqlglot
from sqlglot import expressions as exp


# ─── Normalización ────────────────────────────────────────────────────────────


def _normalize_id(text: Optional[str]) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    stripped = no_accents.strip().strip('"').strip("'").strip("`")
    # Se descarta el prefijo de tabla: "t.distrito" → "distrito"
    if "." in stripped:
        stripped = stripped.split(".")[-1]
    return stripped.lower()


# ─── Extracción de firma ──────────────────────────────────────────────────────


@dataclass
class SQLSignature:
    tables: Set[str]
    select_cols: Set[str]
    aggregations: Set[Tuple[str, str]]  # (func_name, normalised_target)
    group_by: Set[str]
    has_join: bool
    has_where: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tables": sorted(self.tables),
            "select_cols": sorted(self.select_cols),
            "aggregations": sorted([list(a) for a in self.aggregations]),
            "group_by": sorted(self.group_by),
            "has_join": self.has_join,
            "has_where": self.has_where,
        }


def _aggregate_signature(node: exp.Func) -> Optional[Tuple[str, str]]:
    """Mapea un nodo de función sqlglot a (FUNC, target_normalizado) si es agregado."""
    name = node.__class__.__name__.upper()
    aggregates = {"COUNT", "SUM", "AVG", "MIN", "MAX"}
    if name not in aggregates:
        return None
    # COUNT(*) o COUNT(<literal>) → semánticamente equivalentes; se canoniza a "*".
    if isinstance(node.this, exp.Star) or (
        name == "COUNT" and isinstance(node.this, exp.Literal)
    ):
        target = "*"
    else:
        target = _normalize_id(node.this.sql() if node.this else "")
    return (name, target)


_BARE_IDENT_RE = re.compile(r"(?<![\"\'\`\w])([A-Za-z0-9_][\w\-]*-[\w\-]+)(?![\"\'\`\w])")
_BARE_NUMERIC_START_RE = re.compile(r"(?<![\"\'\`\w])(\d[\w\-]+)(?![\"\'\`\w])")


def _sanitise_for_sqlglot(sql_text: str) -> str:
    """Reescribe identificadores SQL que el dialecto por defecto de sqlglot no tokeniza.

    Aparecen dos patrones en este corpus que rompen el parseo con el
    dialecto por defecto:

    1. Identificadores con guiones (``dataset-343017ba``): sqlglot los lee
       como la expresión binaria ``dataset - 343017ba``.
    2. Identificadores que empiezan por dígito (``00a3d3a086b43c...``):
       sqlglot rechaza el token directamente.

    Ambas formas aparecen en dadesobertes / en los catálogos IDs. El LLM
    hace lo correcto al copiar el catalog id verbatim del prompt; el juez
    no puede castigar eso. Se saneapred y gold de forma idéntica antes de
    tokenizar, así:

        dataset-343017ba  →  dataset_343017ba
        00a3d3a...d3529   →  t_00a3d3a...d3529

    Las formas entre comillas (``"dataset-343017ba"``, `` `id` ``) se dejan
    intactas, ya que sqlglot las maneja correctamente.
    """
    out = sql_text
    out = _BARE_IDENT_RE.sub(lambda m: m.group(1).replace("-", "_"), out)
    out = _BARE_NUMERIC_START_RE.sub(
        lambda m: ("t_" + m.group(1)).replace("-", "_"),
        out,
    )
    return out


def extract_signature(sql_text: str) -> Optional[SQLSignature]:
    """Parsea una cadena SQL y devuelve su firma, o ``None`` si falla el parseo.

    El parseo usa el dialecto por defecto de sqlglot (similar a sqlite,
    permisivo con comillas). Los identificadores con guiones o que empiezan
    por dígito se reescriben previamente — son catalog IDs válidos en este
    proyecto pero el dialecto por defecto de sqlglot no los tokeniza.
    """
    sanitised = _sanitise_for_sqlglot(sql_text)
    try:
        tree = sqlglot.parse_one(sanitised)
    except Exception:  # noqa: BLE001
        return None
    if tree is None:
        return None
    # sqlglot es permisivo y acepta cadenas como "this is not sql" como una
    # expresión Column desnuda. Se exige un SELECT real para que el juez no
    # puntúe basura silenciosamente como parse_ok.
    if tree.find(exp.Select) is None:
        return None

    tables: Set[str] = set()
    select_cols: Set[str] = set()
    aggregations: Set[Tuple[str, str]] = set()
    group_by: Set[str] = set()
    has_join = False
    has_where = False

    for table in tree.find_all(exp.Table):
        tables.add(_normalize_id(table.name))

    for join in tree.find_all(exp.Join):
        has_join = True
        break

    for where in tree.find_all(exp.Where):
        has_where = True
        break

    # Proyecciones SELECT: se distinguen agregados de columnas planas.
    select_node = tree.find(exp.Select)
    if select_node is not None:
        for proj in select_node.expressions:
            inner = proj.unalias() if isinstance(proj, exp.Alias) else proj
            agg = None
            if isinstance(inner, exp.Func):
                agg = _aggregate_signature(inner)
            else:
                # El agregado puede estar anidado (p.ej. ROUND(AVG(x))) — se busca.
                for fn in inner.find_all(exp.Func):
                    candidate = _aggregate_signature(fn)
                    if candidate:
                        agg = candidate
                        break
            if agg:
                aggregations.add(agg)
            elif isinstance(inner, exp.Column):
                select_cols.add(_normalize_id(inner.name))
            elif isinstance(inner, exp.Star):
                select_cols.add("*")

    # Columnas GROUP BY
    for group in tree.find_all(exp.Group):
        for g_expr in group.expressions:
            if isinstance(g_expr, exp.Column):
                group_by.add(_normalize_id(g_expr.name))
            else:
                # Posiblemente un alias o función — se recurre a su nombre serializado.
                group_by.add(_normalize_id(g_expr.sql()))

    return SQLSignature(
        tables=tables,
        select_cols=select_cols,
        aggregations=aggregations,
        group_by=group_by,
        has_join=has_join,
        has_where=has_where,
    )


# ─── Diff ─────────────────────────────────────────────────────────────────────


def _f1(pred: Set[Any], gold: Set[Any]) -> Dict[str, float]:
    if not pred and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


@dataclass
class SQLDiff:
    parse_ok_pred: bool
    parse_ok_gold: bool
    tables: Dict[str, float]
    select_cols: Dict[str, float]
    aggregations: Dict[str, float]
    group_by: Dict[str, float]
    join_match: bool
    where_match: bool
    macro_score: float
    pred_signature: Optional[Dict[str, Any]]
    gold_signature: Optional[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parse_ok_pred": self.parse_ok_pred,
            "parse_ok_gold": self.parse_ok_gold,
            "tables": self.tables,
            "select_cols": self.select_cols,
            "aggregations": self.aggregations,
            "group_by": self.group_by,
            "join_match": self.join_match,
            "where_match": self.where_match,
            "macro_score": round(self.macro_score, 4),
            "pred_signature": self.pred_signature,
            "gold_signature": self.gold_signature,
        }


def diff_sql(predicted_sql: Optional[str], gold_sql: Optional[str]) -> SQLDiff:
    """Compara dos cadenas SQL vía sus firmas AST.

    Cualquiera de los argumentos puede ser ``None``. Si gold es None el
    llamador debería tratar el caso como no puntuado — el juez devuelve
    igualmente un SQLDiff poblado con métricas a cero para que el bench
    pueda registrar lo ocurrido.
    """
    pred_sig = extract_signature(predicted_sql) if predicted_sql else None
    gold_sig = extract_signature(gold_sql) if gold_sql else None

    parse_ok_pred = pred_sig is not None
    parse_ok_gold = gold_sig is not None

    if not parse_ok_pred or not parse_ok_gold:
        # _f1(set(), set()) devuelve 1.0 por convención (ambos lados vacíos =
        # match trivial). Esa convención es correcta para verdaderos vacíos
        # pero ERRÓNEA cuando el parseo falla: no se produjo SQL, por lo que
        # los componentes deben ser cero, no un 1.0 vacuo. De lo contrario
        # la media de F1 por componente en report.py leería 100% en un modelo
        # que no emitió ningún SQL parseable.
        zero = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        return SQLDiff(
            parse_ok_pred=parse_ok_pred,
            parse_ok_gold=parse_ok_gold,
            tables=zero,
            select_cols=zero,
            aggregations=zero,
            group_by=zero,
            join_match=False,
            where_match=False,
            macro_score=0.0,
            pred_signature=pred_sig.to_dict() if pred_sig else None,
            gold_signature=gold_sig.to_dict() if gold_sig else None,
        )

    tables_f1 = _f1(pred_sig.tables, gold_sig.tables)
    select_cols_f1 = _f1(pred_sig.select_cols, gold_sig.select_cols)
    aggregations_f1 = _f1(pred_sig.aggregations, gold_sig.aggregations)
    group_by_f1 = _f1(pred_sig.group_by, gold_sig.group_by)
    join_match = pred_sig.has_join == gold_sig.has_join
    where_match = pred_sig.has_where == gold_sig.has_where

    indicators = [
        tables_f1["f1"],
        select_cols_f1["f1"],
        aggregations_f1["f1"],
        group_by_f1["f1"],
        float(join_match),
        float(where_match),
    ]
    macro = sum(indicators) / len(indicators)

    return SQLDiff(
        parse_ok_pred=True,
        parse_ok_gold=True,
        tables=tables_f1,
        select_cols=select_cols_f1,
        aggregations=aggregations_f1,
        group_by=group_by_f1,
        join_match=join_match,
        where_match=where_match,
        macro_score=macro,
        pred_signature=pred_sig.to_dict(),
        gold_signature=gold_sig.to_dict(),
    )
