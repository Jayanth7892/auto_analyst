"""
Cleaning module — PLAIN CODE execution, with Recovery Agent integration.
"""

import re
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from core.column_utils import has_id_name


def generate_fixed_rule_plan(profile: dict) -> dict:
    plan = {"drop_duplicates": True, "columns": {}}
    for col, info in profile["columns"].items():
        null_pct = info["null_pct"]
        col_type = info["inferred_type"]
        if null_pct == 0:
            action = "none"
        elif col_type == "numeric":
            action = "impute_median" if null_pct <= 30 else "drop_column"
        elif col_type in ("categorical", "text"):
            action = "impute_mode" if null_pct <= 30 else "drop_column"
        else:
            action = "none"
        plan["columns"][col] = {"action": action, "null_pct": null_pct}
    return plan


def _execute_single_column_action(df_clean, col, action, action_info):
    if action == "none":
        return df_clean, "no action needed", True
    elif action == "impute_median":
        median_val = df_clean[col].median()
        n_filled = int(df_clean[col].isnull().sum())
        df_clean[col] = df_clean[col].fillna(median_val)
        return df_clean, f"filled {n_filled} missing values with median ({median_val:.2f})", True
    elif action == "impute_mean":
        mean_val = df_clean[col].mean()
        n_filled = int(df_clean[col].isnull().sum())
        df_clean[col] = df_clean[col].fillna(mean_val)
        return df_clean, f"filled {n_filled} missing values with mean ({mean_val:.2f})", True
    elif action == "impute_mode":
        mode_val = df_clean[col].mode(dropna=True)
        mode_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
        n_filled = int(df_clean[col].isnull().sum())
        df_clean[col] = df_clean[col].fillna(mode_val)
        return df_clean, f"filled {n_filled} missing values with mode ({mode_val})", True
    elif action == "drop_column":
        empty_pct = df_clean[col].isna().mean() * 100
        df_clean = df_clean.drop(columns=[col])
        return df_clean, f"dropped column (too many missing values: {empty_pct:.1f}%)", True
    elif action == "flag_low_variance":
        return df_clean, "flagged as low-variance (kept, no changes made)", True
    else:
        return df_clean, f"unknown action '{action}' — skipped", True


# Unit families: multiply by the factor to reach a common unit.
_UNIT_FAMILIES = [
    {"mg": 1e-3, "g": 1, "gm": 1, "gram": 1, "kg": 1e3, "kilogram": 1e3},
    {"mm": 1e-3, "cm": 1e-2, "m": 1, "meter": 1, "metre": 1, "km": 1e3},
    {"kb": 1e-6, "mb": 1e-3, "gb": 1, "tb": 1024},
    {"ml": 1e-3, "l": 1, "ltr": 1, "litre": 1, "liter": 1},
    {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "m": 1e6, "million": 1e6,
     "cr": 1e7, "crore": 1e7, "b": 1e9, "bn": 1e9, "billion": 1e9},
    {"min": 1, "minute": 1, "hr": 60, "h": 60, "hour": 60},
]
_CURRENCY = (r"(?:rs\.?|inr|pkr|usd|us\$|eur|gbp|aed|cny|rmb|jpy|cad|aud|sgd|bdt|lkr|npr|"
             r"[$\u20b9\u20ac\u00a3\u00a5])")
_MEASUREMENT = re.compile(
    r"^\s*(?:" + _CURRENCY + r"\s*)?([-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?)\s*([a-z%\"\u00b0/ .]*?)\.?\s*$",
    re.IGNORECASE)


def _unit_key(unit: str) -> str:
    u = re.sub(r"\s+", " ", unit.strip().lower())
    if re.fullmatch(_CURRENCY, u, re.IGNORECASE):
        return ""
    if u == "inches":
        return "inch"
    return u[:-1] if len(u) > 2 and u.endswith("s") else u


def extract_numeric_from_units(series: pd.Series) -> pd.Series | None:
    """
    Convert text measurements ('190g', '5,000mAh', 'PKR 79,999', '6.7 inches') to numbers.

    Only a number with an optional currency before it and an optional unit after it
    counts. Labels that merely contain a digit ('Q1', 'ORD1001', 'A17 Bionic') stay text.
    Mixed units of one family are converted ('1.5kg' and '500g' become 1500 and 500);
    a column mixing unrelated units is left as text, because its numbers are not comparable.
    Returns None when the column should not be converted.
    """
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return None
    valid = series.dropna().astype(str)
    if len(valid) < 5 or valid.str.len().mean() > 40:
        return None

    # '-$3' -> '$-3' so the sign sits next to the number
    valid = valid.str.replace(r"(?i)^\s*-\s*(" + _CURRENCY + r")\s*", r"\1-", regex=True)
    parsed = valid.str.extract(_MEASUREMENT)
    matched = parsed[0].notna()
    if matched.mean() < 0.70:
        return None

    numbers = pd.to_numeric(parsed.loc[matched, 0].str.replace(",", "", regex=False), errors="coerce")
    units = parsed.loc[matched, 1].fillna("").map(_unit_key)
    named = units[units != ""]
    if named.nunique() > 1:
        main_unit = named.value_counts().index[0]
        family = next((f for f in _UNIT_FAMILIES if set(named.unique()) <= set(f)), None)
        if family:
            is_magnitude = "lakh" in family           # 5M / 500K: a bare number means itself
            base = 1 if is_magnitude else family[main_unit]
            numbers = numbers * units.map(lambda u: family[u] / base if u else 1.0)
        elif (named == main_unit).mean() >= 0.95:
            numbers = numbers[(units == main_unit) | (units == "")]   # odd ones out become missing
        else:
            return None
    return numbers.reindex(series.index).astype(float)


def execute_cleaning_plan(df, plan, target_col=None):
    """
    Execute the Cleaning Agent's plan.

    target_col is never imputed or dropped: a filled-in target is an invented answer,
    and a model trained on it would be scored on invented answers too.
    The log also records missing values as they were BEFORE filling, so the Insight
    Agent can still report them, and which rows were filled for each column.
    """
    from agents.recovery_agent import handle_error, apply_recovery_to_column

    log = {"duplicates_removed": 0, "columns": {}, "recoveries": [], "missing_before": {}, "imputed_rows": {}}
    df_clean = df.copy()

    if plan.get("drop_duplicates", True):
        before = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        log["duplicates_removed"] = before - len(df_clean)

    # Pre-cleaning: automatically detect and convert text columns containing units into real numbers
    for col in list(df_clean.columns):
        if not pd.api.types.is_numeric_dtype(df_clean[col]):
            if has_id_name(col):
                continue
            converted = extract_numeric_from_units(df_clean[col])
            if converted is not None:
                first_val = df_clean[col].dropna().iloc[0] if not df_clean[col].dropna().empty else ""
                first_conv = converted.dropna().iloc[0] if not converted.dropna().empty else ""
                was_missing = int(df_clean[col].isna().sum())
                df_clean[col] = converted
                log["columns"][col] = f"parsed formatted measurement to numeric (e.g. '{first_val}' -> {first_conv})"
                lost = int(converted.isna().sum() - was_missing)
                if lost:
                    log["columns"][col] += f"; {lost} unreadable values set to missing"

    n = max(len(df_clean), 1)
    for col in df_clean.columns:
        n_missing = int(df_clean[col].isna().sum())
        if n_missing:
            log["missing_before"][col] = {"count": n_missing, "pct": round(n_missing / n * 100, 2)}

    for col, action_info in plan["columns"].items():
        if col not in df_clean.columns:
            continue
        action = action_info["action"]
        if col == target_col and action not in ("none", "flag_low_variance"):
            log["columns"][col] = "target column: missing values left blank (never invented)"
            continue
        # If column was converted to numeric, use numeric median imputation instead of mode
        if pd.api.types.is_numeric_dtype(df_clean[col]) and action == "impute_mode":
            action = "impute_median"
        if action.startswith("impute_"):
            log["imputed_rows"][col] = df_clean.index[df_clean[col].isna()].tolist()
        try:
            df_clean, message, success = _execute_single_column_action(df_clean, col, action, action_info)
            if col in log["columns"]:
                log["columns"][col] += f"; {message}"
            else:
                log["columns"][col] = message
        except Exception as e:
            context = {
                "column": col,
                "attempted_action": action,
                "sample_values": df_clean[col].dropna().unique()[:6].tolist() if col in df_clean.columns else [],
            }
            decision = handle_error(stage=f"cleaning:{col}", error=e, context=context)
            log["recoveries"].append({
                "column": col,
                "original_action": action,
                "error": str(e),
                "recovery_action": decision["action"],
                "recovery_reason": decision.get("reason", ""),
            })
            if decision["action"] in ("coerce_to_numeric", "treat_as_categorical", "drop_column"):
                df_clean = apply_recovery_to_column(df_clean, col, decision)
                log["columns"][col] = f"RECOVERED: {decision['action']} ({decision.get('reason', '')})"
            else:
                log["columns"][col] = f"SKIPPED after failure: {decision.get('reason', 'unrecoverable')}"

    return df_clean, log


def observed_values(df_clean, log):
    """
    The cleaned table with filled-in values blanked again.

    Filled values keep models running, but they are guesses: counting them as facts
    shifts averages, shares and correlations. Insights, charts and chat use this table;
    modeling uses the filled one.
    """
    df = df_clean.copy()
    for col, rows in log.get("imputed_rows", {}).items():
        if rows and col in df.columns:
            df.loc[df.index.intersection(rows), col] = np.nan
    return df


def print_cleaning_log(log):
    print(f"Duplicate rows removed: {log['duplicates_removed']}")
    print("\nColumn actions:")
    for col, action in log["columns"].items():
        print(f"  - {col}: {action}")
    if log.get("recoveries"):
        print("\nRecovery Agent interventions:")
        for r in log["recoveries"]:
            print(f"  - {r['column']}: {r['original_action']} failed -> {r['recovery_action']} ({r['recovery_reason']})")


if __name__ == "__main__":
    from core.ingestion import load_dataset, profile_dataset
    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_fixed_rule_plan(profile)
    df_clean, log = execute_cleaning_plan(df, plan)
    print_cleaning_log(log)
    print(f"\nShape before: {df.shape}, after: {df_clean.shape}")
