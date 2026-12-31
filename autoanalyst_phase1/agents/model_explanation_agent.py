"""
agents/model_explanation_agent.py — Agent 4: Model Explanation Agent

Takes the ALREADY-COMPUTED model comparison results (from modeling.py —
plain sklearn code) and explains, in plain English, why the winning
model likely performed best. Never trains or touches models directly.
"""

import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.llm_client import call_llm

SYSTEM_PROMPT = """You are an ML analyst explaining model results to a
non-technical stakeholder. You will be given a comparison of several
models' performance metrics on a dataset, the winning model's name, and
(if available) its top feature importances. DO NOT invent numbers not
present in the input.

Write a short explanation (3-4 sentences) covering:
- Which model won and by how much (roughly)
- A plausible, honest reason why it likely won, based on the model type
  (e.g. "Random Forest often outperforms simpler models when relationships
  in the data are non-linear")
- If feature importances are available, mention the top 2-3 most
  influential features
- If the input contains a WARNING, state it clearly first and do not praise the model
- Keep it accessible — avoid jargon like "hyperparameters" or "regularization"

Respond with ONLY a JSON object in exactly this shape (no other text):
{
  "explanation": "Your 3-4 sentence explanation here."
}
"""


def build_user_prompt(model_comparison: dict) -> str:
    lines = [f"Problem type: {model_comparison['problem_type']}"]
    lines.append(f"Target column: {model_comparison['target_col']}")
    lines.append(f"Winning model: {model_comparison['best_model']}\n")
    lines.append("All model results:")
    for name, metrics in model_comparison["results"].items():
        lines.append(f"  - {name}: {metrics}")

    if model_comparison.get("baseline"):
        lines.append(f"\nBaseline that ignores every feature: {model_comparison['baseline']}")
        if model_comparison.get("warning"):
            lines.append(f"WARNING (must be mentioned): {model_comparison['warning']}")

    if model_comparison.get("feature_importance"):
        lines.append("\nTop features for the winning model:")
        for feat, importance in model_comparison["feature_importance"][:5]:
            lines.append(f"  - {feat}: {importance}")

    return "\n".join(lines)


def generate_model_explanation(model_comparison: dict) -> str:
    """
    Calls the Model Explanation Agent. Falls back to a generic templated
    explanation if the LLM call fails — pipeline should never crash just
    because narration failed; raw metrics are still shown regardless.
    """
    user_prompt = build_user_prompt(model_comparison)

    try:
        raw_response = call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
            expect_json=True,
        )
        parsed = json.loads(raw_response)
        explanation = parsed.get("explanation", "")
        if not explanation:
            raise ValueError("Agent returned empty explanation")
        return explanation
    except Exception as e:
        print(f"[Model Explanation Agent] LLM call failed ({e}) — using fallback explanation.")
        best = model_comparison["best_model"]
        return (f"{best} achieved the best performance among the models tested. "
                f"Automatic explanation generation was unavailable for this run — "
                f"please review the raw metrics above directly.")


if __name__ == "__main__":
    from core.ingestion import load_dataset, profile_dataset
    from core.cleaning import execute_cleaning_plan
    from agents.cleaning_agent import generate_agent_cleaning_plan
    from core.modeling import run_model_comparison

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_agent_cleaning_plan(profile)
    df_clean, _ = execute_cleaning_plan(df, plan)

    comparison = run_model_comparison(df_clean, target_col="diagnosis", problem_type="classification")

    print("Calling Model Explanation Agent...\n")
    explanation = generate_model_explanation(comparison)

    print("Generated explanation:")
    print(explanation)