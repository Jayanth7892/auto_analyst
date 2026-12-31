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

HERE = os.path.dirname(os.path.abspath(__file__))      # results are saved here
BASE_DIR = os.path.dirname(HERE)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"), override=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pipeline import run_pipeline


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
        report = run_pipeline(filepath)
        stages = report["stages"]
        record["timings_sec"] = report["timings_sec"]
        record["rows"], record["cols"] = stages["ingestion"]["n_rows"], stages["ingestion"]["n_cols"]
        record["cleaning_actions"] = sum(v != "no action needed" for v in stages["cleaning"]["columns"].values())
        record["recoveries_triggered"] = (len(stages["cleaning"].get("recoveries", []))
                                          + len(stages["modeling"].get("skipped_models", [])))
        record["insights_count"] = len(stages["insights"])
        record["visualizations_count"] = len(stages["eda"].get("visualizations", []))
        record["attribute_coverage_pct"] = float(stages["organization"]["coverage_stats"]["coverage_pct"])
        best = stages["modeling"].get("best_model")
        if best in stages["modeling"]["results"]:
            m = stages["modeling"]["results"][best]
            record["best_model"] = best
            record["best_score"] = (f"Acc {m['accuracy']*100:.1f}% / F1 {m['f1_score']*100:.1f}%" if "accuracy" in m
                                    else f"R2 {m['r2_score']:.4f}")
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
    json_out = os.path.join(HERE, "benchmark_results.json")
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

    md_out = os.path.join(HERE, "benchmark_results.md")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 78)
    print(f"BENCHMARK COMPLETE | Completion Rate: {completion_rate}% | Avg Time: {avg_time}s | Avg RAM: {avg_mem} MB")
    print(f"Saved report: {md_out}")
    print(f"Saved JSON:   {json_out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
