"""
safe_eval.py - Runs the one-line pandas expressions the chat LLM writes.

The expression comes from an LLM that has read the user's question and file, so it is
untrusted. Only a pure expression over a COPY of the data is allowed: no imports, no
file or network access, no private attributes, no statements.
"""

import ast

import numpy as np
import pandas as pd

_BUILTINS = {f.__name__: f for f in (len, str, int, float, round, min, max, sum, dict, list, set,
                                     abs, sorted, bool, tuple, zip, enumerate, range)}
_PD = {"to_datetime", "to_numeric", "cut", "qcut", "crosstab", "concat", "Series", "DataFrame",
       "Timestamp", "Timedelta", "pivot_table", "isna", "notna", "Grouper", "NamedAgg", "merge"}
_NP = {"mean", "median", "sum", "std", "var", "min", "max", "abs", "round", "where", "percentile",
       "quantile", "corrcoef", "number", "nan", "isnan", "unique", "log", "log1p", "sqrt", "count_nonzero",
       "argmax", "argmin", "select", "histogram", "inf", "float64", "int64", "integer", "floating"}
_TO_OK = {"to_dict", "to_list", "to_period", "to_timestamp", "to_numpy", "to_frame", "to_string",
          "to_datetime", "to_numeric"}
_BLOCKED = {"eval", "query", "pipe", "format", "format_map", "plot", "hist", "boxplot", "style", "attrs"}


def safe_eval(expr: str, df: pd.DataFrame):
    tree = ast.parse(expr.strip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            name = node.attr
            if name.startswith("_") or name in _BLOCKED or (name.startswith("to_") and name not in _TO_OK):
                raise ValueError(f"'{name}' is not allowed in a data query")
            if isinstance(node.value, ast.Name):
                allowed = {"pd": _PD, "np": _NP}.get(node.value.id)
                if allowed is not None and name not in allowed:
                    raise ValueError(f"'{node.value.id}.{name}' is not allowed in a data query")
        elif isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private names are not allowed in a data query")
        elif isinstance(node, ast.Name) and node.id in ("pd", "np"):
            # only as pd.something / np.something, checked above; never passed around
            if not any(isinstance(p, ast.Attribute) and p.value is node for p in ast.walk(tree)):
                raise ValueError(f"'{node.id}' may only be used as {node.id}.function")
    scope = {"__builtins__": {}, **_BUILTINS, "df": df.copy(), "pd": pd, "np": np}
    return eval(compile(tree, "<data query>", "eval"), scope)


def columns_tested(expr: str, df: pd.DataFrame) -> list[str]:
    """
    Columns with empty values that the expression compares, as in df['Age'] < 18.
    pandas answers False for an empty value, so an unknown age would count as "not under 18".
    Empty if the expression already deals with missing values itself.
    """
    tree = ast.parse(expr.strip(), mode="eval")
    handled = {"isna", "isnull", "notna", "notnull", "dropna", "fillna"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in handled:
            return []
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in {"between", "isin", "eq", "ne", "lt", "le", "gt", "ge"}):
            sides = [node.func.value]
        else:
            continue
        for side in sides:
            for part in ast.walk(side):
                name = None
                if isinstance(part, ast.Subscript) and isinstance(part.slice, ast.Constant):
                    name = part.slice.value
                elif isinstance(part, ast.Attribute):
                    name = part.attr
                if isinstance(name, str) and name in df.columns and name not in found and df[name].isna().any():
                    found.append(name)
    return found


def match_values(expr: str, df: pd.DataFrame) -> tuple[str, list[str]]:
    """
    Make the values an expression compares fit the column they are compared with. pandas finds
    nothing, without any error, when df['Pclass'] holds the number 1 and the expression says '1'.
    Returns the corrected expression, and a note for each value the column really does not contain.
    """
    tree = ast.parse(expr.strip(), mode="eval")
    notes = []

    def column(node):
        name = None
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            name = node.slice.value
        elif isinstance(node, ast.Attribute):
            name = node.attr
        return name if isinstance(name, str) and name in df.columns else None

    def fix(node, col, exact):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for item in node.elts:
                fix(item, col, exact)
            return
        if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(node.value, (str, int, float)):
            return
        s, value = df[col], node.value
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            return
        if pd.api.types.is_numeric_dtype(s):
            if isinstance(value, str):
                try:
                    number = float(value.replace(",", ""))
                except ValueError:
                    return
                node.value = int(number) if number.is_integer() else number
            if exact and not (s == node.value).any():
                notes.append(f"no row has {col} = {node.value}")
            return
        known = s.dropna().unique()
        if not exact or any(type(v) is type(value) and v == value for v in known):
            return
        same = [v for v in known if str(v).strip().lower() == str(value).strip().lower()]
        if len(same) == 1 and isinstance(same[0], (str, int, float)):
            node.value = same[0]
        elif not same:
            notes.append("no row has {} = {}; its values include {}".format(
                col, value, ", ".join(str(v)[:40] for v in known[:10])))

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = node.left, node.comparators[0]
            exact = isinstance(node.ops[0], (ast.Eq, ast.NotEq))
            if column(left):
                fix(right, column(left), exact)
            elif column(right):
                fix(left, column(right), exact)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and column(node.func.value)
              and node.func.attr in {"isin", "between", "eq", "ne", "lt", "le", "gt", "ge"}):
            for arg in node.args:
                fix(arg, column(node.func.value), node.func.attr in {"isin", "eq", "ne"})
    return ast.unparse(tree), notes
