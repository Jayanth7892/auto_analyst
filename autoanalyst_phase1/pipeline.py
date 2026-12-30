"""
pipeline.py — End-to-end orchestrator.

Phase 4: Strategy Agent wired in — target column, problem type, and
models are now auto-detected when the user leaves them unset.
"""

import sys
import time
import json

# Force UTF-8 output so LLM-generated text with non-ASCII characters
# (e.g. narrow no-break space \u202f) never crashes the cp1252 Windows console.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from ingestion import load_dataset, profile_dataset
from cleaning import execute_cleaning_plan
from agents.cleaning_agent import generate_agent_cleaning_plan
from eda import compute_eda_summary
from agents.insight_agent import generate_insights
from modeling import run_model_comparison
from agents.model_explanation_agent import generate_model_explanation
from agents.strategy_agent import generate_strategy


def run_pipeline(
    filepath: str,
    target_col: str | None = None,
    problem_type: str | None = None,
    models_to_run: list[str] | None = None,
    test_size: float = 0.2,
) -> dict:
    """
    Run the full AutoAnalyst pipeline.

    If ``target_col`` or ``problem_type`` are omitted (None), the Strategy
    Agent is invoked to decide them automatically — "no preference" mode.
    ``models_to_run`` defaults to the Strategy Agent's recommendation when
    not explicitly supplied.
    """
    start_time = time.time()
    report = {"stages": {}}

    # 1. Ingestion
    df = load_dataset(filepath)
    df.columns = [str(c) for c in df.columns]
    profile = profile_dataset(df)
    report["stages"]["ingestion"] = {
        "n_rows": profile["n_rows"],
        "n_cols": profile["n_cols"],
        "duplicate_count": profile["duplicate_count"],
    }

    # 1b. Strategy Agent — auto-detect target/problem/models when not set
    auto_mode = target_col is None or problem_type is None
    if auto_mode:
        print("[Strategy Agent] No preferences supplied — running auto-detection...")
        strategy = generate_strategy(profile)
        target_col   = target_col   or strategy["target_column"]
        problem_type = problem_type or strategy["problem_type"]
        models_to_run = models_to_run or strategy["models"]
        report["stages"]["strategy"] = {
            "mode": "auto",
            "target_column": target_col,
            "problem_type": problem_type,
            "models": models_to_run,
            "train_test_split": strategy.get("train_test_split", 1 - test_size),
            "reasoning": strategy.get("reasoning", ""),
        }
        # Honour the agent's train/test split if the caller didn't specify one
        if test_size == 0.2:  # still at default — respect agent's recommendation
            agent_split = strategy.get("train_test_split", 0.8)
            test_size = round(1 - agent_split, 4)
    else:
        report["stages"]["strategy"] = {
            "mode": "manual",
            "target_column": target_col,
            "problem_type": problem_type,
            "models": models_to_run,
        }

    # 2. Cleaning (Cleaning Strategy Agent)
    plan = generate_agent_cleaning_plan(profile)
    df_clean, cleaning_log = execute_cleaning_plan(df, plan)
    report["stages"]["cleaning"] = cleaning_log
    report["stages"]["cleaning"]["shape_before"] = df.shape
    report["stages"]["cleaning"]["shape_after"] = df_clean.shape

    # 3. EDA + Insight Agent
    eda_summary = compute_eda_summary(df_clean, target_col=target_col)
    # Pass target & problem type so Insight Agent knows what NOT to say
    eda_summary["target_column"] = target_col
    eda_summary["problem_type"] = problem_type
    insights = generate_insights(eda_summary)
    eda_summary["generated_insights"] = insights
    report["stages"]["eda"] = eda_summary

    # 4. Modeling + Model Explanation Agent
    if target_col and problem_type in ["classification", "regression"]:
        model_comparison = run_model_comparison(
            df_clean, target_col=target_col, problem_type=problem_type,
            models_to_run=models_to_run, test_size=test_size,
        )
        explanation = generate_model_explanation(model_comparison)
        model_comparison["explanation"] = explanation
        report["stages"]["modeling"] = model_comparison
    else:
        report["stages"]["modeling"] = {
            "skipped": True,
            "problem_type": "exploratory",
            "reason": "Exploratory mode — no prediction target specified.",
            "results": {},
        }

    report["runtime_seconds"] = round(time.time() - start_time, 2)
    report["success"] = True
    return report


def print_full_report(report: dict) -> None:
    print("=" * 60)
    print("AUTOANALYST PIPELINE REPORT (Phase 4 — Strategy Agent live)")
    print("=" * 60)

    strat = report["stages"].get("strategy", {})
    mode_label = strat.get("mode", "manual").upper()
    print(f"\n[STRATEGY — {mode_label}] Target: '{strat.get('target_column')}' | "
          f"Problem: {strat.get('problem_type')} | "
          f"Models: {strat.get('models')}")
    if strat.get("reasoning"):
        print(f"  Reasoning: {strat['reasoning']}")

    ing = report["stages"]["ingestion"]
    print(f"\n[INGESTION] Rows: {ing['n_rows']}, Cols: {ing['n_cols']}, "
          f"Duplicates found: {ing['duplicate_count']}")

    clean = report["stages"]["cleaning"]
    print(f"\n[CLEANING] Duplicates removed: {clean['duplicates_removed']}")
    print(f"Shape: {clean['shape_before']} -> {clean['shape_after']}")
    changed_cols = {k: v for k, v in clean["columns"].items() if v != "no action needed"}
    if changed_cols:
        print("Columns modified:")
        for col, action in changed_cols.items():
            print(f"  - {col}: {action}")
    if clean.get("recoveries"):
        print("\n[RECOVERY AGENT — Interventions]")
        for r in clean["recoveries"]:
            print(f"  - {r['column']}: error '{r['error']}' -> action '{r['recovery_action']}' ({r.get('recovery_reason', '')})")

    eda = report["stages"]["eda"]
    print(f"\n[EDA] Numeric columns: {len(eda['numeric_columns'])}, "
          f"Categorical columns: {len(eda['categorical_columns'])}")
    if eda["correlations"].get("top_pairs"):
        print("Top inter-feature correlations:")
        for a, b, val in eda["correlations"]["top_pairs"][:3]:
            print(f"  - {a} <-> {b}: {val}")
    if eda.get("target_correlations"):
        print("Top features driving target:")
        for col, val in eda["target_correlations"][:3]:
            print(f"  - {col}: {val}")
    if eda["target_distribution"]:
        print(f"Target distribution: {eda['target_distribution']}")
    if eda.get("generated_insights"):
        print("\nGenerated Insights:")
        for i, insight in enumerate(eda["generated_insights"], 1):
            print(f"  {i}. {insight}")

    model = report["stages"]["modeling"]
    print(f"\n[MODELING] Problem type: {model.get('problem_type')}")
    if model.get("skipped"):
        print(f"  Modeling skipped: {model.get('reason')}")
    else:
        for name, metrics in model.get("results", {}).items():
            marker = " <-- BEST" if name == model.get("best_model") else ""
            print(f"  - {name}: {metrics}{marker}")
        if model.get("explanation"):
            print(f"\nModel Explanation:\n  {model['explanation']}")

    print(f"\n[RUNTIME] {report['runtime_seconds']} seconds")
    print("=" * 60)


if __name__ == "__main__":
    # --- AUTO MODE: Strategy Agent picks everything ---
    print("\n########## TEST 1: AUTO MODE (Strategy Agent) — Classification ##########\n")
    report1 = run_pipeline(
        filepath="data/sample_datasets/breast_cancer_classification.csv",
        # target_col, problem_type, models_to_run intentionally omitted
    )
    print_full_report(report1)
    with open("outputs/report_classification_auto.json", "w") as f:
        json.dump(report1, f, indent=2, default=str)

    # --- MANUAL MODE: caller supplies everything explicitly ---
    print("\n\n########## TEST 2: MANUAL MODE — Regression ##########\n")
    report2 = run_pipeline(
        filepath="data/sample_datasets/housing_regression.csv",
        target_col="price",
        problem_type="regression",
    )
    print_full_report(report2)
    with open("outputs/report_regression_manual.json", "w") as f:
        json.dump(report2, f, indent=2, default=str)
