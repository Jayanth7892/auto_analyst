"""
agents/cleaning_agent.py — Agent 2: Cleaning Strategy Agent
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.llm_client import call_llm

SYSTEM_PROMPT = """You are a data cleaning strategist. You will be given a
profile of a dataset's columns (dtype, inferred type, null percentage,
unique value count, and sample values).
For EACH column, decide the best cleaning action from this exact set:
- "none"            -> no missing values, nothing to do
- "impute_median"   -> numeric column, moderate missing %, skew-safe fill
- "impute_mean"     -> numeric column, moderate missing %, roughly symmetric
- "impute_mode"     -> categorical column, moderate missing %
- "drop_column"     -> too much missing data to reliably impute (rule of
                       thumb: more than ~40% missing) OR the column is a
                       near-constant / low-variance column that adds
                       little value
- "flag_low_variance" -> column is valid but dominated by one value (e.g.
                       over 90% identical) — keep it, but flag it

Respond with ONLY a JSON object in exactly this shape (no other text):
{
  "drop_duplicates": true,
  "columns": {
    "<column_name>": {"action": "<one_of_the_actions_above>", "reason": "<short reason>"}
  }
}
"""


def build_user_prompt(profile: dict) -> str:
    lines = [f"Dataset has {profile['n_rows']} rows, {profile['n_cols']} columns, "
             f"{profile['duplicate_count']} duplicate rows.\n"]
    lines.append("Columns:")
    for col, info in profile["columns"].items():
        lines.append(
            f"- {col}: type={info['inferred_type']}, dtype={info['dtype']}, "
            f"null%={info['null_pct']}, unique={info['unique_count']}, "
            f"samples={info['sample_values']}"
        )
    return "\n".join(lines)


def generate_agent_cleaning_plan(profile: dict) -> dict:
    import json

    user_prompt = build_user_prompt(profile)

    try:
        raw_response = call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.2,
            expect_json=True,
        )
        plan = json.loads(raw_response)
    except Exception as e:
        print(f"[Cleaning Agent] LLM call failed ({e}) — falling back to safe defaults for all columns.")
        plan = {"drop_duplicates": True, "columns": {}}

    validated_columns = {}
    for col, info in profile["columns"].items():
        if col in plan.get("columns", {}) and "action" in plan["columns"][col]:
            validated_columns[col] = plan["columns"][col]
        else:
            null_pct = info["null_pct"]
            col_type = info["inferred_type"]
            if null_pct == 0:
                action = "none"
            elif col_type == "numeric":
                action = "impute_median" if null_pct <= 40 else "drop_column"
            else:
                action = "impute_mode" if null_pct <= 40 else "drop_column"
            validated_columns[col] = {"action": action, "reason": "fallback default (agent output missing/invalid for this column)"}

    return {
        "drop_duplicates": plan.get("drop_duplicates", True),
        "columns": validated_columns,
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from core.ingestion import load_dataset, profile_dataset
    from core.cleaning import execute_cleaning_plan, print_cleaning_log

    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_datasets/breast_cancer_classification.csv"
    print(f"Loading dataset: {dataset_path}...")
    df = load_dataset(dataset_path)
    profile = profile_dataset(df)

    print("Calling Cleaning Strategy Agent...\n")
    plan = generate_agent_cleaning_plan(profile)

    print("Agent's plan (first 5 columns):")
    for col, action in list(plan["columns"].items())[:5]:
        print(f"  - {col}: {action}")

    df_clean, log = execute_cleaning_plan(df, plan)
    print("\nExecuted cleaning log:")
    print_cleaning_log(log)
