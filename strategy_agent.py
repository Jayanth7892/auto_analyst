"""
agents/strategy_agent.py — Agent 1: Strategy Agent (Auto Mode)

Only runs when the user leaves preferences unset ("no preference" in the
UI). Decides: target column, problem type, which models to run, and
train/test split — the judgment calls a data scientist would make when
first looking at an unfamiliar dataset.

This agent is used BEFORE cleaning/EDA/modeling — its decisions feed into
the rest of the pipeline.
"""

import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_client import call_llm

SYSTEM_PROMPT = """You are a senior data scientist doing the first pass on
an unfamiliar dataset. You will be given the dataset's column profile
(dtype, inferred type, null %, unique count, sample values). The user has
NOT specified a target column, problem type, models, or train/test split —
you must decide sensible defaults.

Rules for your decisions:
1. Target column: pick the column that most plausibly represents an
   outcome to predict. Strong signals: column name contains words like
   "target", "label", "class", "outcome", "price", "diagnosis", "result",
   "churn", "score" — or it's the last column and looks like an outcome
   rather than an ID/index. If truly unclear, pick the LAST column that
   isn't obviously an ID.
2. Problem type: if the target column has <= 15 unique values OR is
   text/categorical, it's "classification". If it's numeric with many
   unique values, it's "regression".
3. Models: pick 3-4 models appropriate for the problem type and dataset
   size. For classification: choose from Logistic Regression, Random
   Forest, KNN, SVM. For regression: choose from Linear Regression, Random
   Forest, KNN, SVM. Prefer Random Forest + one linear model + one other,
   unless the dataset is very large (>50,000 rows), in which case avoid KNN/SVM.
4. Train/test split: default to 0.8 (80/20) unless the dataset is very
   small (<200 rows), in which case use 0.75 to keep a larger test set
   for reliable evaluation.

Respond with ONLY a JSON object in exactly this shape (no other text):
{
  "target_column": "<column_name>",
  "problem_type": "classification" or "regression",
  "models": ["Model Name 1", "Model Name 2", "Model Name 3"],
  "train_test_split": 0.8,
  "reasoning": "1-2 sentence explanation of the target/problem_type choice"
}
"""


def build_user_prompt(profile: dict) -> str:
    lines = [f"Dataset: {profile['n_rows']} rows, {profile['n_cols']} columns.\n"]
    lines.append("Columns:")
    for col, info in profile["columns"].items():
        lines.append(
            f"- {col}: type={info['inferred_type']}, dtype={info['dtype']}, "
            f"unique={info['unique_count']}, null%={info['null_pct']}, "
            f"samples={info['sample_values']}"
        )
    return "\n".join(lines)


def generate_strategy(profile: dict) -> dict:
    """
    Calls the Strategy Agent. Falls back to safe heuristics if the LLM
    call fails or returns something unusable — the pipeline must still be
    able to run even if this agent's call fails entirely.
    """
    user_prompt = build_user_prompt(profile)

    try:
        raw_response = call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.2,
            expect_json=True,
        )
        decision = json.loads(raw_response)

        # Validate the target column actually exists in the dataset —
        # never trust an LLM output blindly, especially for something this
        # critical (wrong target invalidates the whole run).
        if decision.get("target_column") not in profile["columns"]:
            raise ValueError(
                f"Agent suggested target '{decision.get('target_column')}' "
                f"which is not a real column — falling back."
            )
        if decision.get("problem_type") not in ("classification", "regression"):
            raise ValueError("Agent returned invalid problem_type — falling back.")

        # Validate suggested models against the real registry — never trust
        # this blindly, since an empty valid-models list would crash modeling.py
        valid_models = {
            "classification": ["Logistic Regression", "Random Forest", "Gradient Boosting", "KNN", "SVM"],
            "regression": ["Linear Regression", "Random Forest", "Gradient Boosting", "KNN", "SVM"],
        }[decision["problem_type"]]
        filtered = [m for m in decision.get("models", []) if m in valid_models]
        decision["models"] = filtered if filtered else valid_models[:3]

        return decision

    except Exception as e:
        print(f"[Strategy Agent] LLM call failed or gave invalid output ({e}) — using fallback heuristic.")
        return _fallback_strategy(profile)


def _fallback_strategy(profile: dict) -> dict:
    """Safe, deterministic fallback if the agent fails entirely."""
    columns = list(profile["columns"].keys())
    target_col = columns[-1]  # last column, simplest safe default
    target_info = profile["columns"][target_col]

    if target_info["inferred_type"] in ("categorical", "text") or target_info["unique_count"] <= 15:
        problem_type = "classification"
        models = ["Random Forest", "Logistic Regression", "KNN"]
    else:
        problem_type = "regression"
        models = ["Random Forest", "Linear Regression", "KNN"]

    return {
        "target_column": target_col,
        "problem_type": problem_type,
        "models": models,
        "train_test_split": 0.8,
        "reasoning": "Fallback heuristic used (agent unavailable): picked last column as target.",
    }


if __name__ == "__main__":
    from ingestion import load_dataset, profile_dataset

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)

    print("Calling Strategy Agent (simulating 'no preference' user)...\n")
    decision = generate_strategy(profile)

    print("Agent's strategy decision:")
    print(json.dumps(decision, indent=2))