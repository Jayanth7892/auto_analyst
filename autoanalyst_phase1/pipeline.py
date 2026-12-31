"""
pipeline.py - The whole AutoAnalyst flow without the website.

  python pipeline.py mydata.csv                       explore, and let the Strategy Agent choose what to predict
  python pipeline.py mydata.csv --target Survived     predict a column you choose
  python pipeline.py mydata.csv --explore             insights only, no predictions
  python pipeline.py                                  the breast cancer example

Prints the report and saves it in outputs/. evaluation/benchmark_system.py times this same flow.
"""

import argparse
import json
import os
import sys
import time

# Force UTF-8 output so LLM-generated text with non-ASCII characters
# (e.g. narrow no-break space \u202f) never crashes the cp1252 Windows console.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agents.cleaning_agent import generate_agent_cleaning_plan
from agents.insight_agent import generate_insights
from agents.model_explanation_agent import generate_model_explanation
from agents.organization_agent import organize_insights
from agents.strategy_agent import generate_strategy
from core.cleaning import execute_cleaning_plan, observed_values
from core.column_utils import infer_problem_type
from core.eda import compute_eda_summary
from core.ingestion import load_dataset, profile_dataset
from core.modeling import run_model_comparison

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SWAP = {"regression": {"Logistic Regression": "Linear Regression"},
        "classification": {"Linear Regression": "Logistic Regression"}}


def run_pipeline(
    filepath: str,
    target_col: str | None = None,
    problem_type: str | None = None,
    models_to_run: list[str] | None = None,
    test_size: float | None = None,
    explore_only: bool = False,
) -> dict:
    """
    Run every stage and return one report.

    Without ``target_col`` the Strategy Agent chooses the target, models and split.
    The problem type is always checked against the target's real values.
    """
    start = time.perf_counter()
    report = {"stages": {}, "timings_sec": {}}
    stages = report["stages"]
    mark = start

    def done(stage):
        nonlocal mark
        now = time.perf_counter()
        report["timings_sec"][stage] = round(now - mark, 3)
        mark = now

    # 1. Ingestion (Python)
    df = load_dataset(filepath)
    df.columns = [str(c) for c in df.columns]
    if target_col is not None and target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' is not in the file. Columns: {', '.join(df.columns)}")
    profile = profile_dataset(df)
    stages["ingestion"] = {k: profile[k] for k in ("n_rows", "n_cols", "duplicate_count")}
    done("ingestion")

    # 2. Strategy Agent: what to predict, with which models
    if explore_only:
        target_col, problem_type = None, "exploratory"
        stages["strategy"] = {"mode": "exploratory", "target_column": None, "problem_type": problem_type, "models": []}
    else:
        strategy, mode = {}, "manual"
        if target_col is None:
            mode, strategy = "auto", generate_strategy(profile)
            target_col = strategy["target_column"]
            problem_type = problem_type or strategy["problem_type"]
            models_to_run = models_to_run or strategy["models"]
            test_size = test_size or round(1 - strategy.get("train_test_split", 0.8), 2)
        problem_type = infer_problem_type(df[target_col], problem_type)
        if models_to_run:
            models_to_run = [SWAP[problem_type].get(m, m) for m in models_to_run]
        stages["strategy"] = {
            "mode": mode, "target_column": target_col, "problem_type": problem_type, "models": models_to_run,
            "decided_by": strategy.get("decided_by", "user"), "reasoning": strategy.get("reasoning", ""),
        }
    done("strategy")

    # 3. Cleaning Agent plans, Python executes (the Recovery Agent steps in on errors)
    plan = generate_agent_cleaning_plan(profile)
    df_clean, cleaning_log = execute_cleaning_plan(df, plan, target_col=target_col)
    stages["cleaning"] = {**cleaning_log, "shape_before": df.shape, "shape_after": df_clean.shape}
    done("cleaning")

    # 4. Statistics (Python). Filled-in values are left out, so they never distort a finding.
    eda = compute_eda_summary(observed_values(df_clean, cleaning_log), target_col=target_col,
                              raw_missing=cleaning_log["missing_before"])
    eda["target_column"], eda["problem_type"] = target_col, problem_type
    stages["eda"] = eda
    done("eda")

    # 5. Insight Agent writes the findings; Python checks every number in them
    insights = generate_insights(eda)
    stages["insights"] = insights
    done("insights")

    # 6. Organization Agent: topics and the column minimap
    stages["organization"] = organize_insights(insights, list(df_clean.columns), use_llm=True)
    done("organization")

    # 7. Models (Python) and the Model Explanation Agent
    if target_col:
        modeling = run_model_comparison(df_clean, target_col=target_col, problem_type=problem_type,
                                        models_to_run=models_to_run, test_size=test_size or 0.2)
        modeling["explanation"] = generate_model_explanation(modeling)
    else:
        modeling = {"skipped": True, "problem_type": "exploratory", "reason": "No prediction was requested.", "results": {}}
    stages["modeling"] = modeling
    done("modeling")

    report["runtime_seconds"] = round(time.perf_counter() - start, 2)
    report["success"] = True
    return report


def print_full_report(report: dict) -> None:
    stages = report["stages"]
    print("=" * 60 + "\nAUTOANALYST REPORT\n" + "=" * 60)

    ing = stages["ingestion"]
    print(f"\n[FILE] {ing['n_rows']} rows, {ing['n_cols']} columns, {ing['duplicate_count']} repeated rows")

    strat = stages["strategy"]
    if strat["target_column"]:
        print(f"\n[STRATEGY] Predict '{strat['target_column']}' ({strat['problem_type']}), chosen by: {strat['decided_by']}")
        if strat["reasoning"]:
            print(f"  Reason: {strat['reasoning']}")

    clean = stages["cleaning"]
    print(f"\n[CLEANING] {clean['duplicates_removed']} repeated rows removed. Shape: {clean['shape_before']} -> {clean['shape_after']}")
    for col, action in clean["columns"].items():
        if action != "no action needed":
            print(f"  - {col}: {action}")
    for r in clean.get("recoveries", []):
        print(f"  - Recovery Agent, {r['column']}: '{r['error']}' -> {r['recovery_action']} ({r.get('recovery_reason', '')})")

    eda = stages["eda"]
    if eda.get("target_correlations_strongest"):
        print(f"\n[STATISTICS] Number columns most linked to '{eda['target_column']}':")
        for col, val in eda["target_correlations_strongest"][:3]:
            print(f"  - {col}: {val}")

    if eda.get("executive_summary"):
        print(f"\n[SUMMARY] {eda['executive_summary']}")
    print("\n[INSIGHTS]")
    for i, item in enumerate(stages["insights"], 1):
        print(f"  {i}. {item['headline']}\n     {item['narrative']}")

    org = stages["organization"]
    cov = org["coverage_stats"]
    print("\n[TOPICS] " + ", ".join(f"{t['name']} ({t['total_count']})" for t in org["topic_tree"]))
    print(f"  Columns explored: {cov['explored_attributes']} of {cov['total_attributes']} ({cov['coverage_pct']}%)")

    model = stages["modeling"]
    if not model.get("skipped"):
        print("\n[MODELS]")
        for name, metrics in model["results"].items():
            print(f"  - {name}: {metrics}{'  <-- BEST' if name == model.get('best_model') else ''}")
        if model.get("warning"):
            print(f"  Use with care: {model['warning']}")
        print(f"  {model['explanation']}")

    print(f"\n[TIME] {report['runtime_seconds']} seconds\n" + "=" * 60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run AutoAnalyst on a file without the website.")
    ap.add_argument("file", nargs="?", default=os.path.join(BASE_DIR, "data", "sample_datasets", "breast_cancer_classification.csv"))
    ap.add_argument("--target", help="column to predict")
    ap.add_argument("--explore", action="store_true", help="insights only, no predictions")
    args = ap.parse_args()

    result = run_pipeline(args.file, target_col=args.target, explore_only=args.explore)
    print_full_report(result)
    name = os.path.splitext(os.path.basename(args.file))[0]
    out = os.path.join(BASE_DIR, "outputs", f"report_{name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str, ensure_ascii=False)
    print(f"Saved: {out}")
