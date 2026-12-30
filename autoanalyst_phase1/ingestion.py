"""
Ingestion module — PLAIN CODE, no LLM/agent involved.
Reads a CSV, detects schema, and produces a structured profile that
downstream steps (cleaning, EDA) will consume.
"""

import os
import pandas as pd
import numpy as np


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Robust dataset loader.
    Handles:
    - CSV files in any encoding (utf-8, utf-8-sig, cp1252, latin1, iso-8859-1)
    - Excel spreadsheets (.xlsx, .xls)
    - Files with special characters or invalid UTF-8 bytes (like 0xa5)
    """
    ext = os.path.splitext(filepath)[1].lower()

    # 1. If it's explicitly an Excel spreadsheet
    if ext in [".xlsx", ".xls"]:
        try:
            return pd.read_excel(filepath)
        except Exception:
            pass  # Fall through to try CSV encodings in case it was misnamed

    # 2. Try CSV with encoding fallbacks (latin1 and cp1252 handle byte 0xa5)
    encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin1", "iso-8859-1"]
    last_err = None

    for enc in encodings_to_try:
        try:
            return pd.read_csv(filepath, encoding=enc)
        except (UnicodeDecodeError, UnicodeError) as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            break

    # 3. If CSV failed, check if it's an Excel file that had a .csv extension
    try:
        return pd.read_excel(filepath)
    except Exception:
        pass

    # 4. Ultimate CSV safety net: replace invalid bytes rather than crashing
    try:
        return pd.read_csv(filepath, encoding="utf-8", encoding_errors="replace")
    except Exception:
        pass

    if last_err:
        raise last_err
    raise ValueError(f"Could not load {filepath}. Please ensure it is a valid CSV or Excel file.")


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Produce a structured profile of the dataset:
    shape, per-column dtype, null %, unique count, sample values.
    This profile is what gets handed to the Cleaning Strategy Agent
    later — for now (plain-code phase) it's just descriptive output.
    """
    n_rows, n_cols = df.shape

    column_profiles = {}
    for col in df.columns:
        series = df[col]
        null_count = int(series.isnull().sum())
        null_pct = round((null_count / n_rows) * 100, 2) if n_rows else 0.0
        unique_count = int(series.nunique(dropna=True))

        # infer a simple semantic type on top of pandas dtype
        if pd.api.types.is_numeric_dtype(series):
            inferred_type = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            inferred_type = "datetime"
        else:
            inferred_type = "categorical" if unique_count <= max(20, n_rows * 0.05) else "text"

        raw_samples = series.dropna().unique()[:5].tolist()
        sample_values = [str(x) if isinstance(x, (pd.Timestamp, np.datetime64)) else x for x in raw_samples]

        column_profiles[str(col)] = {
            "dtype": str(series.dtype),
            "inferred_type": inferred_type,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": unique_count,
            "sample_values": sample_values,
        }

    duplicate_count = int(df.duplicated().sum())

    profile = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicate_count": duplicate_count,
        "columns": column_profiles,
    }
    return profile


def print_profile_summary(profile: dict) -> None:
    """Human-readable console summary (used for dev/debug, not the final UI)."""
    print(f"Rows: {profile['n_rows']}, Columns: {profile['n_cols']}")
    print(f"Duplicate rows: {profile['duplicate_count']}")
    print("\nColumn summary:")
    for col, info in profile["columns"].items():
        print(
            f"  - {col}: {info['inferred_type']:<11} "
            f"| nulls: {info['null_count']} ({info['null_pct']}%) "
            f"| unique: {info['unique_count']}"
        )


if __name__ == "__main__":
    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    print_profile_summary(profile)
