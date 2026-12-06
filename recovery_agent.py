"""
agents/recovery_agent.py — Agent 5: Recovery Agent

Invoked ad-hoc whenever a pipeline stage throws an unexpected error.
Decides how to adapt and continue rather than crash — e.g. a column
expected to be numeric fails to parse, so treat it as categorical instead.

Guardrail: capped retries. If still failing after retries, the step is
skipped with a clear logged message rather than looping indefinitely.
"""

import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_client import call_llm

SYSTEM_PROMPT_CLEANING = """You are an autonomous pipeline recovery specialist handling a Data Cleaning failure.
A column cleaning transformation failed with an unexpected error. You will be given the stage, the error message, and context.

Decide ONE recovery action from this exact set:
- "coerce_to_numeric"    -> force convert column to numeric, setting unparseable text to NaN
- "treat_as_categorical" -> keep the column as text/categorical strings
- "drop_column"           -> column is corrupted/unusable; drop it entirely
- "skip_step"             -> skip this transformation step and continue
- "cannot_recover"        -> fatal error (use only if truly unavoidable)

Respond with ONLY a JSON object in exactly this shape:
{
  "action": "<one_of_the_actions_above>",
  "reason": "short explanation of the recovery decision"
}
"""

SYSTEM_PROMPT_MODELING = """You are an autonomous machine learning recovery specialist.
A model training or evaluation step just failed with an unexpected error. You will be given the model name, error message, and context.

Decide ONE recovery action from this exact set:
- "switch_to_regressor"  -> target has continuous numbers; switch to a regression algorithm
- "switch_to_classifier" -> target has discrete categories; switch to a classification algorithm
- "skip_model"           -> this specific algorithm is incompatible with data shape; skip it and evaluate remaining candidate models
- "cannot_recover"       -> fatal error that halts modeling entirely

Respond with ONLY a JSON object in exactly this shape:
{
  "action": "<one_of_the_actions_above>",
  "reason": "short explanation of the recovery decision"
}
"""

SYSTEM_PROMPT_GENERAL = """You are an autonomous pipeline recovery specialist.
A pipeline stage failed with an unexpected error. You will be given the stage name, error message, and context.

Decide ONE recovery action from this exact set:
- "skip_step"      -> skip this non-critical step and continue the pipeline
- "cannot_recover" -> fatal error that cannot be bypassed

Respond with ONLY a JSON object in exactly this shape:
{
  "action": "<one_of_the_actions_above>",
  "reason": "short explanation of the recovery decision"
}
"""


def handle_error(stage: str, error: Exception, context: dict, max_retries: int = 1) -> dict:
    """
    Calls the Recovery Agent to decide how to adapt to a pipeline error.
    Capped at max_retries — if the agent itself fails or gives an unusable
    answer, fall back to the safest possible action: skip_step.
    """
    stage_lower = stage.lower()
    if "clean" in stage_lower:
        sys_prompt = SYSTEM_PROMPT_CLEANING
        valid_actions = {
            "coerce_to_numeric", "treat_as_categorical",
            "drop_column", "skip_step", "cannot_recover"
        }
        default_fallback = "skip_step"
    elif "model" in stage_lower:
        sys_prompt = SYSTEM_PROMPT_MODELING
        valid_actions = {
            "switch_to_regressor", "switch_to_classifier",
            "skip_model", "cannot_recover", "treat_as_categorical"
        }
        default_fallback = "skip_model"
    else:
        sys_prompt = SYSTEM_PROMPT_GENERAL
        valid_actions = {"skip_step", "cannot_recover"}
        default_fallback = "skip_step"

    user_prompt = (
        f"Stage that failed: {stage}\n"
        f"Error message: {str(error)}\n"
        f"Context: {json.dumps(context, default=str)}"
    )

    for attempt in range(max_retries + 1):
        try:
            raw_response = call_llm(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                expect_json=True,
            )
            decision = json.loads(raw_response)
            if decision.get("action") in valid_actions:
                print(f"[Recovery Agent] Stage '{stage}' failed. "
                      f"Decision: {decision['action']} — {decision.get('reason', '')}")
                return decision
        except Exception:
            continue  # retry once, per max_retries

    # Safe fallback: skip the step rather than crash or loop indefinitely
    print(f"[Recovery Agent] Could not get a valid decision for stage '{stage}' "
          f"after {max_retries + 1} attempts — defaulting to {default_fallback}.")
    return {"action": default_fallback, "reason": "Recovery Agent fallback applied."}


def apply_recovery_to_column(df, col: str, decision: dict):
    """Executes the Recovery Agent's decision on a specific column (plain code)."""
    import pandas as pd

    action = decision["action"]
    if action == "coerce_to_numeric":
        df[col] = pd.to_numeric(df[col], errors="coerce")
    elif action == "treat_as_categorical":
        df[col] = df[col].astype(str)
    elif action == "drop_column":
        df = df.drop(columns=[col])
    # skip_step / cannot_recover: caller decides what to do (e.g. skip this column entirely)
    return df


if __name__ == "__main__":
    import pandas as pd
    from ingestion import load_dataset, profile_dataset

    df = load_dataset("data/sample_datasets/broken_dataset.csv")

    # Simulate the failure: try to treat 'age' as numeric, which will fail
    # because of the "unknown"/"N/A" text values mixed in
    print("Simulating a pipeline failure on the 'age' column...\n")
    try:
        df["age"].astype(float)
        print("No error occurred (unexpected) — column was already clean.")
    except Exception as e:
        context = {
            "column": "age",
            "sample_values": df["age"].unique()[:6].tolist(),
        }
        decision = handle_error(stage="cleaning", error=e, context=context)

        print("\nApplying recovery decision...")
        df_recovered = apply_recovery_to_column(df, "age", decision)
        print(f"\n'age' column after recovery:")
        print(df_recovered["age"].head(10))
        print(f"\nNull count after recovery: {df_recovered['age'].isnull().sum()}")