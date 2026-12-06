"""
Cleaning module — PLAIN CODE execution, with Recovery Agent integration.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np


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
        df_clean = df_clean.drop(columns=[col])
        return df_clean, f"dropped column (too many missing values: {action_info.get('null_pct', '?')}%)", True
    elif action == "flag_low_variance":
        return df_clean, "flagged as low-variance (kept, no changes made)", True
    else:
        return df_clean, f"unknown action '{action}' — skipped", True


def extract_numeric_from_units(series: pd.Series) -> pd.Series | None:
    """
    If a text/object series contains mostly numeric values formatted with units or currency
    (e.g. '190g', '5,000mAh', 'PKR 79,999', '8GB', '6.7 inches', '$120.50'),
    extract the numeric component so pandas can analyze it mathematically.
    Returns the numeric series if >= 70% of non-null entries match, else None.
    """
    if pd.api.types.is_numeric_dtype(series):
        return None
    valid = series.dropna().astype(str).str.strip()
    if len(valid) < 5:
        return None
    if valid.str.len().mean() > 40:
        return None

    # Matches optional prefix, single number (with optional commas/decimals), optional unit suffix
    pattern = r'^[^\d\n\-+]*([-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?)\s*([a-zA-Z%"°\s]*)$'
    extracted = valid.str.extract(pattern)
    matched = extracted[0].dropna()
    if len(matched) / len(valid) < 0.70:
        return None

    # Ensure the remaining suffix doesn't contain digits (which would mean multi-token string like 'Pad 2 256GB')
    remaining = extracted[1].dropna().str.strip()
    has_digits = remaining.str.contains(r'\d').sum()
    if has_digits / len(valid) > 0.05:
        return None

    num_str = extracted[0].str.replace(',', '', regex=False)
    converted = pd.to_numeric(num_str, errors='coerce')
    if converted.notnull().sum() / len(valid) >= 0.70:
        full_series = series.astype(str).str.strip()
        full_extracted = full_series.str.extract(pattern)[0].str.replace(',', '', regex=False)
        return pd.to_numeric(full_extracted, errors='coerce')
    return None


def execute_cleaning_plan(df, plan):
    from agents.recovery_agent import handle_error, apply_recovery_to_column

    log = {"duplicates_removed": 0, "columns": {}, "recoveries": []}
    df_clean = df.copy()

    if plan.get("drop_duplicates", True):
        before = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        log["duplicates_removed"] = before - len(df_clean)

    # Pre-cleaning: automatically detect and convert text columns containing units into real numbers
    for col in list(df_clean.columns):
        if not pd.api.types.is_numeric_dtype(df_clean[col]):
            converted = extract_numeric_from_units(df_clean[col])
            if converted is not None:
                first_val = df_clean[col].dropna().iloc[0] if not df_clean[col].dropna().empty else ""
                first_conv = converted.dropna().iloc[0] if not converted.dropna().empty else ""
                df_clean[col] = converted
                log["columns"][col] = f"parsed formatted measurement to numeric (e.g. '{first_val}' -> {first_conv})"

    for col, action_info in plan["columns"].items():
        if col not in df_clean.columns:
            continue
        action = action_info["action"]
        # If column was converted to numeric, use numeric median imputation instead of mode
        if pd.api.types.is_numeric_dtype(df_clean[col]) and action == "impute_mode":
            action = "impute_median"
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
    from ingestion import load_dataset, profile_dataset
    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_fixed_rule_plan(profile)
    df_clean, log = execute_cleaning_plan(df, plan)
    print_cleaning_log(log)
    print(f"\nShape before: {df.shape}, after: {df_clean.shape}")