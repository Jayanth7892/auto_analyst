"""
column_utils.py - PLAIN CODE. One shared answer to "what kind of column is this?"

Names are compared word by word, never as substrings: 'shipping_paid' contains
the letters "id" but is not an ID, and 'monthly_charges' is not a month.
"""

import re

import numpy as np
import pandas as pd

ID_WORDS = {"id", "ids", "uuid", "guid", "code", "zip", "zipcode", "pincode", "postcode",
            "phone", "serial", "sku", "barcode", "ticket"}
YEAR_WORDS = {"year", "yr", "launched", "released", "founded", "established", "built", "vintage"}
POSITIVE_LABELS = {"yes", "y", "true", "t", "1", "positive", "churned", "churn", "default",
                   "defaulted", "fraud", "malignant", "returned", "success", "approved"}


def name_words(name) -> list[str]:
    """'orderID' / 'order_id' / 'Order Id' -> ['order', 'id']"""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.findall(r"[a-z]+|\d+", s.lower())


def has_id_name(name) -> bool:
    words = name_words(name)
    if not words:
        return False
    if words[0] == "unnamed" or words == ["index"]:
        return True
    if words[-1] in ("number", "no", "num") and len(words) > 1:
        words = words[:-1]
        return words[-1] in ID_WORDS or words[-1] in {"order", "invoice", "account", "roll", "customer"}
    return words[-1] in ID_WORDS


def is_identifier(name, series: pd.Series) -> bool:
    """A label for a row (order ID, phone, row number), not a measurement."""
    if has_id_name(name):
        return True
    vals = series.dropna()
    if len(vals) < 20:
        return False
    if pd.api.types.is_bool_dtype(vals):
        return False
    if pd.api.types.is_integer_dtype(vals):
        # An unnamed row counter: 1, 2, 3, ...
        return bool((vals.diff().dropna() == 1).all())
    if pd.api.types.is_numeric_dtype(vals) or pd.api.types.is_datetime64_any_dtype(vals):
        return False
    # e.g. ORD10001, ORD10002: every value different, one word, letters then digits
    text = vals.astype(str)
    return bool(text.nunique() == len(text) and text.str.fullmatch(r"[A-Za-z]{1,6}[-_#]?\d+").mean() > .95)


def is_calendar(name, series: pd.Series) -> bool:
    """A numeric column holding a year / month number / day number rather than a quantity."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    vals = series.dropna()
    if vals.empty or not np.all(np.equal(np.mod(vals.astype(float), 1), 0)):
        return False
    words, lo, hi = set(name_words(name)), vals.min(), vals.max()
    if words & YEAR_WORDS and lo >= 1800 and hi <= 2200:
        return True
    if "month" in words and lo >= 1 and hi <= 12:
        return True
    if "day" in words and lo >= 0 and hi <= 31:
        return True
    return bool(words & {"date", "timestamp"} and lo >= 18000101)


def parse_dates(series: pd.Series) -> pd.Series:
    """
    Parse a date column using ONE day/month order for the whole column.

    Guessing per value silently turns 05/03 into May while 25/03 stays March.
    A part above 12 anywhere settles the order; if nothing settles it we assume
    day-first (DD/MM), the usual convention in India and most countries.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype("string").str.strip()
    parts = text.str.extract(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}(?:\D.*)?$")
    kwargs = {}
    if parts[0].notna().mean() > .5:
        first, second = pd.to_numeric(parts[0]), pd.to_numeric(parts[1])
        month_first = (second > 12).sum() > (first > 12).sum()
        kwargs["dayfirst"] = not month_first
    return pd.to_datetime(text, errors="coerce", format="mixed", **kwargs)


def date_columns(df: pd.DataFrame) -> list[str]:
    """Text or datetime columns whose values really are dates."""
    found = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            found.append(col)
            continue
        if pd.api.types.is_numeric_dtype(s):
            continue
        sample = s.dropna().astype(str).head(50)
        looks = sample.str.contains(
            r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|^\d{4}-\d{2}$|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b.*\d{2,4}",
            case=False, regex=True)
        if sample.empty or looks.mean() < .7:
            continue
        try:
            if parse_dates(s.dropna()).notna().mean() >= .7:
                found.append(col)
        except (ValueError, TypeError, OverflowError):
            pass
    return found


def positive_class(values):
    """Which of two text labels should count as 1, so a correlation sign has a stated meaning."""
    labels = sorted(pd.Series(values).dropna().unique(), key=str)
    known = [v for v in labels if str(v).strip().lower() in POSITIVE_LABELS]
    return known[0] if len(known) == 1 else labels[-1]


def is_coded(series: pd.Series) -> bool:
    """Whole numbers with only 3 to 7 different values (class 1/2/3, rating 1-5): each value is a group."""
    s = series.dropna()
    return (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            and 3 <= s.nunique() <= 7 and bool((np.mod(s.astype(float), 1) == 0).all()))


def yes_no_value(series: pd.Series):
    """The 'it happened' value of a yes/no column (1, True, 'Yes', 'Churned'...), or None if it is not one."""
    values = series.dropna().unique()
    if len(values) != 2:
        return None
    if pd.api.types.is_numeric_dtype(series.dropna()):
        return max(values) if set(map(float, values)) == {0.0, 1.0} else None
    known = [v for v in values if str(v).strip().lower() in POSITIVE_LABELS]
    return known[0] if len(known) == 1 else None


def value_text(value) -> str:
    """3.0 -> '3', so codes read the way they appear in the file."""
    return f"{value:g}" if isinstance(value, (float, np.floating)) else str(value)


def infer_problem_type(target: pd.Series, requested: str | None = None) -> str:
    """
    Decide classification vs regression from the values. A 0/1 target that contains a
    blank is stored as 0.0/1.0 by pandas; it is still a class, not a continuous number.
    """
    y = target.dropna()
    n = y.nunique()
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    fractional = bool((np.mod(y.astype(float), 1) != 0).any())
    if n > 20 or (fractional and n > 10):
        return "regression"
    if n <= 10:
        return "classification"
    return requested if requested in ("classification", "regression") else ("regression" if n > 15 else "classification")
