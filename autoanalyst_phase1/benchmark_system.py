"""
benchmark_system.py — System-Level Performance & Reliability Evaluator for AutoAnalyst.

Measures system performance (not just dataset ML scores):
  1. Stage-wise latency (Ingestion, Strategy, Cleaning, EDA, Insights, Organization, Modeling)
  2. Peak memory usage (MB) via tracemalloc
  3. Pipeline completion rate (%) across sample + synthetic messy datasets
  4. Attribute Coverage (%) from Organization Agent (InsightLens minimap)
  5. Recovery Agent interventions & Visualization generation counts
  6. Best ML Model & Metric per dataset

Outputs:
  - Console summary table
  - benchmark_results.md (report-ready Markdown tables)
  - benchmark_results.json (raw metrics)
"""

import os
import sys
import glob
import time
import json
import tempfile
import tracemalloc
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"), override=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ingestion import load_dataset, profile_dataset
from cleaning import execute_cleaning_plan
from agents.cleaning_agent import generate_agent_cleaning_plan
from eda import compute_eda_summary
from agents.insight_agent import generate_insights
from agents.organization_agent import organize_insights
from agents.strategy_agent import generate_strategy
from modeling import run_model_comparison
from agents.model_explanation_agent import generate_model_explanation


def _create_messy_stress_csv(path: str) -> None:
    """Create a synthetic messy dataset with nulls, duplicates, and mixed types to test Recovery & Cleaning."""
    rng = np.random.default_rng(42)
    n = 250
    df = pd.DataFrame({
        "region": rng.choice(["North", "South", "East", "West", None], size=n, p=[0.28, 0.25, 0.22, 0.20, 0.05]),
        "units_sold": [None if i % 17 == 0 else int(rng.integers(5, 120)) for i in range(n)],
        "unit_price": [round(float(rng.uniform(10, 500)), 2) if i % 13 != 0 else np.nan for i in range(n)],
        "noisy_text": ["N/A" if i % 9 == 0 else f"item_{i % 12}" for i in range(n)],
        "churned": rng.choice([0, 1], size=n, p=[0.7, 0.3]),
    })
    # Inject exact duplicate rows
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    df.to_csv(path, index=False)


def evaluate_single_dataset(filepath: str, label: str) -> dict:
    """Run all AutoAnalyst stages with fine-grained timing and peak memory tracking."""
    record = {
        "dataset": label,
        "status": "failed",
        "rows": 0,
        "cols": 0,
        "timings_sec": {},
        "total_time_sec": 0.0,
        "peak_memory_mb": 0.0,
        "cleaning_actions": 0,
        "recoveries_triggered": 0,
        "insights_count": 0,
        "visualizations_count": 0,
        "attribute_coverage_pct": 0.0,
        "best_model": "N/A",
        "best_score": "N/A",
        "error": None,
    }

    tracemalloc.start()
    t_total_start = time.perf_counter()

    try:
        # 1. Ingestion
        t0 = time.perf_counter()
        df = load_dataset(filepath)
        df.columns = [str(c) for c in df.columns]
        profile = profile_dataset(df)
        record["timings_sec"]["ingestion"] = round(time.perf_counter() - t0, 3)
        record["rows"] = int(profile.get("n_rows", len(df)))
        record["cols"] = int(profile.get("n_cols", len(df.columns)))

        # 2. Strategy Agent
        t0 = time.perf_counter()
        strategy = generate_strategy(profile)
        target_col = strategy.get("target_column")
        problem_type = strategy.get("problem_type")
        models_to_run = strategy.get("models")
        record["timings_sec"]["strategy"] = round(time.perf_counter() - t0, 3)

        # 3. Cleaning Agent + Python Cleaning
        t0 = time.perf_counter()
        plan = generate_agent_cleaning_plan(profile)
        df_clean, cleaning_log = execute_cleaning_plan(df, plan)
        record["timings_sec"]["cleaning"] = round(time.perf_counter() - t0, 3)
        actions = {k: v for k, v in cleaning_log.get("columns", {}).items() if v != "no action needed"}
        record["cleaning_actions"] = len(actions)
        record["recoveries_triggered"] += len(cleaning_log.get("recoveries", []))

        # 4. EDA (Python)
        t0 = time.perf_counter()
        eda_summary = compute_eda_summary(df_clean, target_col=target_col)
        eda_summary["target_column"] = target_col
        eda_summary["problem_type"] = problem_type
        record["timings_sec"]["eda"] = round(time.perf_counter() - t0, 3)
        record["visualizations_count"] = len(eda_summary.get("visualizations", []))

        # 5. Insight Agent
        t0 = time.perf_counter()
        insights = generate_insights(eda_summary)
        record["timings_sec"]["insights"] = round(time.perf_counter() - t0, 3)
        record["insights_count"] = len(insights or [])

        # 6. Organization Agent (Topic Tree & Attribute Coverage Minimap)
        t0 = time.perf_counter()
        org = organize_insights(insights, list(df_clean.columns))
        record["timings_sec"]["organization"] = round(time.perf_counter() - t0, 3)
        cov = org.get("coverage_stats", {})
        record["attribute_coverage_pct"] = float(cov.get("coverage_pct", 0.0))

        # 7. Modeling + Model Explanation Agent
        t0 = time.perf_counter()
        if target_col and problem_type in ("classification", "regression"):
            mod = run_model_comparison(
                df_clean,
                target_col=target_col,
                problem_type=problem_type,
                models_to_run=models_to_run,
                test_size=0.2,
            )
            _ = generate_model_explanation(mod)
            record["recoveries_triggered"] += len(mod.get("skipped_models", []))
            best = mod.get("best_model", "N/A")
            record["best_model"] = best
            if best in mod.get("results", {}):
                m = mod["results"][best]
                if "accuracy" in m:
                    record["best_score"] = f"Acc {m['accuracy']*100:.1f}% / F1 {m.get('f1_score', 0)*100:.1f}%"
                else:
                    r2 = m.get("r2_score", m.get("r2", "N/A"))
                    record["best_score"] = f"R2 {r2:.4f}" if isinstance(r2, (int, float)) else str(r2)
        record["timings_sec"]["modeling"] = round(time.perf_counter() - t0, 3)

        record["status"] = "completed"
    except Exception as e:
        record["error"] = str(e)
    finally:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        record["peak_memory_mb"] = round(peak_bytes / (1024 * 1024), 2)
        record["total_time_sec"] = round(time.perf_counter() - t_total_start, 3)

    return record


def main():
    sample_dir = os.path.join(BASE_DIR, "data", "sample_datasets")
    csv_files = sorted(glob.glob(os.path.join(sample_dir, "*.csv")))

    targets = [(p, os.path.basename(p)) for p in csv_files]

    # Add synthetic messy stress-test dataset
    tmp_dir = tempfile.mkdtemp(prefix="autoanalyst_bench_")
    messy_path = os.path.join(tmp_dir, "synthetic_messy_stress.csv")
    _create_messy_stress_csv(messy_path)
    targets.append((messy_path, "synthetic_messy_stress.csv (Fault Test)"))

    print("=" * 78)
    print("AUTOANALYST SYSTEM PERFORMANCE BENCHMARK")
    print(f"Datasets queued: {len(targets)}")
    print("=" * 78)

    results = []
    for idx, (path, label) in enumerate(targets, 1):
        print(f"\n[{idx}/{len(targets)}] Evaluating: {label} ...")
        res = evaluate_single_dataset(path, label)
        results.append(res)
        print(
            f"  -> Status: {res['status'].upper()} | Time: {res['total_time_sec']}s | "
            f"Peak RAM: {res['peak_memory_mb']} MB | Coverage: {res['attribute_coverage_pct']}% | "
            f"Charts: {res['visualizations_count']} | Best: {res['best_model']} ({res['best_score']})"
        )
        if res["error"]:
            print(f"  -> Error: {res['error']}")

    # Aggregate System KPIs
    completed = [r for r in results if r["status"] == "completed"]
    completion_rate = round((len(completed) / len(results)) * 100, 1) if results else 0.0
    avg_time = round(sum(r["total_time_sec"] for r in completed) / len(completed), 2) if completed else 0.0
    avg_mem = round(sum(r["peak_memory_mb"] for r in completed) / len(completed), 2) if completed else 0.0
    avg_cov = round(sum(r["attribute_coverage_pct"] for r in completed) / len(completed), 1) if completed else 0.0

    # Save JSON
    json_out = os.path.join(BASE_DIR, "benchmark_results.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "datasets_tested": len(results),
                "completion_rate_pct": completion_rate,
                "avg_runtime_sec": avg_time,
                "avg_peak_memory_mb": avg_mem,
                "avg_attribute_coverage_pct": avg_cov,
            },
            "runs": results,
        }, f, indent=2)

    # Save Markdown Report
    md_lines = [
        "# AutoAnalyst System Performance Benchmark Report\n",
        "## 1. Overall System KPIs",
        f"- **Datasets Tested:** {len(results)}",
        f"- **Pipeline Completion Rate:** {completion_rate}% ({len(completed)}/{len(results)})",
        f"- **Average End-to-End Runtime:** {avg_time} s",
        f"- **Average Peak Python Memory:** {avg_mem} MB",
        f"- **Average Initial Attribute Coverage:** {avg_cov}%\n",
        "## 2. Per-Dataset System Performance",
        "| Dataset | Shape | Status | Total Time (s) | Peak RAM (MB) | Coverage (%) | Charts | Best Model | Best Score |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['dataset']} | {r['rows']}x{r['cols']} | {r['status']} | {r['total_time_sec']} | "
            f"{r['peak_memory_mb']} | {r['attribute_coverage_pct']}% | {r['visualizations_count']} | "
            f"{r['best_model']} | {r['best_score']} |"
        )

    md_lines.append("\n## 3. Stage-Wise Latency Breakdown (Seconds)")
    md_lines.append("| Dataset | Ingestion | Strategy | Cleaning | EDA | Insights | Organization | Modeling |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        t = r["timings_sec"]
        md_lines.append(
            f"| {r['dataset']} | {t.get('ingestion', '-')} | {t.get('strategy', '-')} | "
            f"{t.get('cleaning', '-')} | {t.get('eda', '-')} | {t.get('insights', '-')} | "
            f"{t.get('organization', '-')} | {t.get('modeling', '-')} |"
        )

    md_out = os.path.join(BASE_DIR, "benchmark_results.md")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 78)
    print(f"BENCHMARK COMPLETE | Completion Rate: {completion_rate}% | Avg Time: {avg_time}s | Avg RAM: {avg_mem} MB")
    print(f"Saved report: {md_out}")
    print(f"Saved JSON:   {json_out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
