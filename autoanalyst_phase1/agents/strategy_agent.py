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

from core.column_utils import has_id_name, name_words
from core.llm_client import call_llm

# Names that usually mean "this is the outcome"; used only when the LLM is unavailable.
OUTCOME_WORDS = {"target", "label", "class", "outcome", "result", "diagnosis", "survived", "churn", "churned",
                 "default", "defaulted", "fraud", "purchased", "returned", "approved", "price", "sales",
                 "revenue", "salary", "score"}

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
   Forest, Gradient Boosting, KNN, SVM. For regression: choose from Linear
   Regression, Random Forest, Gradient Boosting, KNN, SVM. Prefer Random Forest + one linear model + one other,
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
  "reasoning": "1-2 short sentences in plain words saying why this column is the outcome to predict"
}
"""


def target_problem(col: str, profile: dict) -> str | None:
    """Why this column cannot be a prediction target, or None if it can."""
    info = profile["columns"].get(col)
    if info is None:
        return "it is not a column in this dataset"
    if has_id_name(col):
        return "it is an ID, not an outcome"
    if info["unique_count"] < 2:
        return "it has the same value everywhere"
    if info["null_pct"] > 50:
        return "more than half of its values are missing"
    if info["inferred_type"] == "text":
        return "it is free text with too many different values"
    known = profile["n_rows"] * (1 - info["null_pct"] / 100)
    first = info["sample_values"]
    if (str(info["dtype"]).startswith(("int", "Int")) and info["unique_count"] >= known >= 20
            and all(y - x == 1 for x, y in zip(first, first[1:]))):
        return "it counts the rows 1, 2, 3, so it looks like an ID"
    return None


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
        # A rejected target is sent back once with the reason, then the fallback decides.
        for attempt in range(2):
            decision = json.loads(call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                expect_json=True,
            ))
            problem = target_problem(decision.get("target_column"), profile)
            if problem is None:
                break
            print(f"[Strategy Agent] Rejected target '{decision.get('target_column')}': {problem}.")
            user_prompt += (f"\n\nYou suggested '{decision.get('target_column')}', but {problem}. "
                            "Choose a different target column.")
        else:
            raise ValueError("no usable target after two attempts")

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
        try:
            split = float(decision.get("train_test_split"))
        except (TypeError, ValueError):
            split = 0.8
        decision["train_test_split"] = split if 0.6 <= split <= 0.9 else 0.8
        decision["decided_by"] = "agent"

        return decision

    except Exception as e:
        print(f"[Strategy Agent] LLM call failed or gave invalid output ({e}) — using fallback heuristic.")
        return _fallback_strategy(profile)


def _fallback_strategy(profile: dict) -> dict:
    """Safe, deterministic fallback if the agent fails entirely."""
    columns = list(profile["columns"].keys())
    usable = [c for c in columns if target_problem(c, profile) is None]
    named = [c for c in usable if name_words(c)[-1:] and name_words(c)[-1] in OUTCOME_WORDS]
    # An outcome-like name first, otherwise the last column that is not an ID, constant or free text
    target_col = named[0] if named else (usable or columns)[-1]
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
        "decided_by": "fallback",
        "reasoning": f"The AI was unavailable, so a simple rule chose '{target_col}' from the column names. "
                     "Please check that this is what you want to predict.",
    }


if __name__ == "__main__":
    from core.ingestion import load_dataset, profile_dataset

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)

    print("Calling Strategy Agent (simulating 'no preference' user)...\n")
    decision = generate_strategy(profile)

    print("Agent's strategy decision:")
    print(json.dumps(decision, indent=2))