"""
evaluate_insights.py - Is what AutoAnalyst says actually TRUE?

benchmark_system.py measures speed and completion. This script measures
correctness, using datasets we generate ourselves so the right answers are
known in advance:

  Part 1  Ground-truth checks (no LLM): known facts are hidden in messy data
          and we check that the plain-code stages recover them.
  Part 2  Number grounding (LLM): every number written by the Insight Agent is
          looked up in the computed statistics the agent was given.
  Part 3  Planted-insight recall (LLM): how many of the facts we hid does the
          Insight Agent actually tell the user about?

Usage:
  python evaluation/evaluate_insights.py              # everything (uses LLM quota)
  python evaluation/evaluate_insights.py --no-llm     # Part 1 only, free and repeatable
  python evaluation/evaluate_insights.py --runs 3     # repeat the LLM parts 3 times

Limits of the method: Part 2 proves that a number exists in the computed
statistics, not that it is attached to the right entity. Read the saved
insights in insight_evaluation.json as well.
"""

import argparse
import json
import os
import re
import sys
import tempfile
from unittest import mock

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))            # results are saved here
sys.path.insert(0, os.path.dirname(BASE_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agents.cleaning_agent as cleaning_agent
import agents.insight_agent as insight_agent
from agents.organization_agent import organize_insights
from core.cleaning import execute_cleaning_plan, observed_values
from core.eda import compute_eda_summary
from core.grounding import extract_numbers, find_ungrounded
from core.ingestion import load_dataset, profile_dataset
from core.modeling import run_model_comparison


# ───────────────────────── datasets with known answers ─────────────────────────

def make_store_sales(n=1200, seed=7):
    """Indian retail orders. Returns (messy dataframe, dictionary of true facts)."""
    rng = np.random.default_rng(seed)
    month_weight = np.array([7, 4, 7, 7, 8, 7, 8, 8, 9, 17, 11, 7], float)  # Oct peak, Feb low
    month = rng.choice(np.arange(1, 13), n, p=month_weight / month_weight.sum())
    day = rng.integers(1, 29, n)
    dates = pd.to_datetime(dict(year=2025, month=month, day=day))
    region = rng.choice(["North", "South", "East", "West"], n, p=[.25, .25, .2, .3])
    category = rng.choice(["Electronics", "Clothing", "Grocery"], n, p=[.3, .3, .4])
    base = pd.Series(category).map({"Electronics": 2400, "Clothing": 900, "Grocery": 250}).to_numpy()
    price = np.round(base * rng.uniform(.8, 1.2, n), 0)
    units = rng.integers(1, 9, n) + (region == "West") * 3
    delivery = np.round(rng.gamma(4, 1.5, n), 1)
    # slow delivery causes returns
    returned = np.where(rng.random(n) < 1 / (1 + np.exp(-(delivery - 7))), "Yes", "No")
    clean = pd.DataFrame({
        "order_id": [f"ORD{10001 + i}" for i in range(n)],
        "order_date": dates,
        "region": region,
        "category": category,
        "units_sold": units,
        "unit_price": price,
        "revenue": units * price,
        "shipping_paid": np.round(np.where(category == "Electronics", 180, 60) * rng.uniform(.8, 1.2, n), 1),
        "delivery_days": delivery,
        "rating": np.round(np.clip(5 - delivery * .25 + rng.normal(0, .4, n), 1, 5), 1),
        "returned": returned,
    })
    # Make the first row a "Yes": the sign of a correlation must not depend on row order.
    first_yes = clean.index[clean["returned"] == "Yes"][0]
    clean = pd.concat([clean.loc[[first_yes]], clean.drop(first_yes)], ignore_index=True)

    missing_rating = rng.choice(np.arange(1, n), 144, replace=False)      # exactly 12%
    missing_target = rng.choice(np.arange(1, n), 30, replace=False)
    by_month = clean.groupby(clean["order_date"].dt.strftime("%Y-%m"))["revenue"].sum()
    truth = {
        "duplicates": 25,
        "peak_month": by_month.idxmax(), "peak_value": float(by_month.max()),
        "low_month": by_month.idxmin(), "low_value": float(by_month.min()),
        "top_region": clean.groupby("region")["revenue"].sum().idxmax(),
        "price_mean": float(clean["unit_price"].mean()),
        "missing_rating_pct": 12.0,
        "labelled_rows": n - 30,
        "delivery_corr_yes": float(clean["delivery_days"].corr((clean["returned"] == "Yes").astype(int))),
    }
    messy = clean.copy()
    messy["order_date"] = messy["order_date"].dt.strftime("%d/%m/%Y")     # Indian day-first dates
    messy["unit_price"] = messy["unit_price"].map(lambda v: f"Rs. {v:,.0f}")
    messy.loc[missing_rating, "rating"] = np.nan
    messy.loc[missing_target, "returned"] = np.nan
    truth["rating_mean"] = float(messy["rating"].mean())
    truth["rating_delivery_corr"] = float(messy["rating"].corr(messy["delivery_days"]))
    messy = pd.concat([messy, messy.iloc[100:125]], ignore_index=True)
    return messy, truth


def make_houses(n=600, seed=11):
    """House prices that follow a known formula, so a good model MUST score high."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(500, 3500, n).round(0)
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"], n)
    age = rng.integers(0, 40, n)
    locality = rng.choice(["Central", "Suburb", "Outskirts"], n)
    price = 5000 * area - 40000 * age + pd.Series(locality).map(
        {"Central": 3e6, "Suburb": 1e6, "Outskirts": 0}).to_numpy() + rng.normal(0, 4e5, n)
    df = pd.DataFrame({"house_id": np.arange(1, n + 1), "area_sqft": area, "house_age": age,
                       "locality": locality, "sale_quarter": quarter, "price": price.round(0)})
    df.loc[rng.choice(n, 40, replace=False), "price"] = np.nan
    return df, {"labelled_rows": n - 40}


def make_edge_cases(n=80, seed=3):
    """Awkward but realistic columns that often break pipelines."""
    rng = np.random.default_rng(seed)
    grams = rng.choice([250, 500, 750, 1500, 2000], n)
    df = pd.DataFrame({
        "product_code": [f"P{i:03d}" for i in range(n)],
        "weight": [f"{g / 1000:g}kg" if g >= 1000 else f"{g}g" for g in grams],
        "empty_col": [np.nan] * n,
        "constant": [5] * n,
        "in_stock": rng.random(n) < .6,
        "score": rng.normal(50, 10, n).round(1),
    })
    return df, {"weight_max_over_min": 8.0}


# ───────────────────────────── running the pipeline ─────────────────────────────

def run_stages(messy, target, use_llm):
    """Ingestion -> cleaning -> EDA through a real CSV file, exactly like an upload."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.csv")
        messy.to_csv(path, index=False)
        df = load_dataset(path)
    profile = profile_dataset(df)
    if use_llm:
        plan = cleaning_agent.generate_agent_cleaning_plan(profile)
    else:
        with mock.patch.object(cleaning_agent, "call_llm", side_effect=RuntimeError("LLM disabled for test")):
            plan = cleaning_agent.generate_agent_cleaning_plan(profile)
    df_clean, log = execute_cleaning_plan(df, plan, target_col=target)
    eda = compute_eda_summary(observed_values(df_clean, log), target_col=target, raw_missing=log["missing_before"])
    eda["target_column"] = target
    return df_clean, log, eda


def close(a, b, tol=0.005):
    return a is not None and b is not None and abs(a - b) <= tol * max(abs(b), 1e-9)


def ground_truth_checks():
    results = []

    def check(dataset, name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"crashed: {type(e).__name__}: {e}"
        results.append({"dataset": dataset, "check": name, "passed": bool(ok), "detail": str(detail)[:200]})

    # ── Store sales ──
    messy, t = make_store_sales()
    d, log, eda = run_stages(messy, None, use_llm=False)
    ts = eda.get("time_series_analysis") or {}
    s = "store_sales"
    check(s, "Exact duplicate rows removed", lambda: (log["duplicates_removed"] == t["duplicates"], log["duplicates_removed"]))
    check(s, "'Rs. 1,299' prices parsed to correct mean",
          lambda: (close(d["unit_price"].mean(), t["price_mean"]), f"{d['unit_price'].mean():.2f} vs true {t['price_mean']:.2f}"))
    check(s, "Order ID not treated as a measurement",
          lambda: ("order_id" not in eda["numeric_columns"], f"numeric={eda['numeric_columns']}"))
    check(s, "Peak month and its revenue correct",
          lambda: (ts.get("peak_period") == t["peak_month"] and close(ts.get("peak_value"), t["peak_value"]),
                   f"{ts.get('peak_period')} {ts.get('peak_value')} vs true {t['peak_month']} {t['peak_value']}"))
    check(s, "Lowest month and its revenue correct",
          lambda: (ts.get("low_period") == t["low_month"] and close(ts.get("low_value"), t["low_value"]),
                   f"{ts.get('low_period')} {ts.get('low_value')} vs true {t['low_month']} {t['low_value']}"))

    def top_region():
        bd = next(b for b in eda["category_breakdowns"] if b["column"] == "region")
        return bd["measure_labels"][0] == t["top_region"], f"{bd['measure_labels'][0]} vs true {t['top_region']}"
    check(s, "Top region by revenue correct", top_region)
    check(s, "Missing ratings (12%) reported to the Insight Agent",
          lambda: (abs(eda["missing_summary"].get("rating", {}).get("pct", 0) - 12) < .5, eda["missing_summary"]))
    def not_distorted():
        r = next(v for a, b, v in eda["correlations"]["top_pairs"] if {a, b} == {"rating", "delivery_days"})
        m = eda["descriptive_stats"]["rating"]["mean"]
        return abs(r - t["rating_delivery_corr"]) < .001 and abs(m - t["rating_mean"]) < .001, \
            f"mean {m} vs {t['rating_mean']:.3f}, r {r} vs {t['rating_delivery_corr']:.3f}"
    check(s, "Filled-in ratings do not distort averages or correlations", not_distorted)
    check(s, "Column 'shipping_paid' not mistaken for an ID",
          lambda: (any(g["numeric_column"] == "shipping_paid" for g in eda["group_by_insights"]),
                   sorted({g["numeric_column"] for g in eda["group_by_insights"]})))
    check(s, "Results are valid JSON for the browser", lambda: (json.dumps(eda, allow_nan=False, default=str) and True, "ok"))

    d2, _, eda2 = run_stages(messy, "returned", use_llm=False)

    def direction():
        r = dict(eda2["target_correlations_strongest"]).get("delivery_days")
        pos = eda2.get("target_positive_class")
        expected = t["delivery_corr_yes"] * (1 if pos == "Yes" else -1)
        return pos is not None and abs(r - expected) < .05, f"r={r}, stated for class={pos}, true r with 'Yes'={t['delivery_corr_yes']:.3f}"
    check(s, "Direction 'slow delivery -> returned' is correct and stated", direction)

    def classification():
        m = run_model_comparison(d2, "returned", "classification")
        n = m["train_size"] + m["test_size"]
        return n == t["labelled_rows"], f"trained/tested on {n} rows, truly labelled {t['labelled_rows']}, best {m['best_model']} {m['results'][m['best_model']]}"
    check(s, "Model does not learn from invented (imputed) labels", classification)

    def zero_one_target():
        m2 = messy.assign(returned=messy["returned"].map({"Yes": 1, "No": 0}))      # blanks make this 1.0 / 0.0
        d3, _, eda3 = run_stages(m2, "returned", use_llm=False)
        m = run_model_comparison(d3, "returned", "classification", ["Logistic Regression"])
        return (m["problem_type"] == "classification" and "returned" not in eda3["numeric_highlights"]
                and eda3["target_positive_class"] == "1"), f"{m['problem_type']}, class={eda3.get('target_positive_class')}"
    check(s, "0/1 target treated as yes/no, not as a quantity", zero_one_target)

    # ── Yes/no result by group, and number codes where 1 is the best ──
    rng = np.random.default_rng(5)
    plan, level = rng.choice(["Monthly", "Yearly"], 800), rng.choice([1, 2, 3], 800)
    left = (rng.random(800) < np.where(plan == "Monthly", .6, .15) - .05 * (level - 2)).astype(int)
    people = pd.DataFrame({"customer_id": range(1, 801), "plan": plan, "level": level, "spend": rng.normal(100, 20, 800).round(1), "left": left})
    _, _, peda = run_stages(people, None, use_llm=False)

    def group_rates():
        r = next(x for x in peda["outcome_rates"] if x["group_column"] == "plan")
        truth = (people.groupby("plan")["left"].mean() * 100).round(1).to_dict()
        shown = {g["value"]: g["pct"] for g in r["groups"]}
        return shown == truth and peda["outcome_rates"][0] is r, f"{shown} vs {truth}"
    check("customers", "Percentage per group is calculated and ranked first", group_rates)

    def never_missed():
        with mock.patch.object(insight_agent, "call_llm", return_value=json.dumps(
                {"insights": [{"topic": "x", "headline": "Spend varies", "narrative": "Nothing else."}]})):
            cards = insight_agent.generate_insights(peda)
        pct = str(peda["outcome_rates"][0]["groups"][0]["pct"])
        return pct in cards[0]["headline"] and len(cards) == 2, cards[0]["headline"]
    check("customers", "Biggest group difference is shown even if the LLM omits it", never_missed)
    check("customers", "'Higher level' is flagged for a number code",
          lambda: (peda["coded_columns"] == ["level"] and insight_agent._misread_codes("Higher level customers left", ["level"])
                   and not insight_agent._misread_codes("Level 1 had the highest spend", ["level"]), peda["coded_columns"]))

    # ── Houses ──
    messy, t = make_houses()
    h, _, heda = run_stages(messy, "price", use_llm=False)
    check("houses", "'Q1'..'Q4' stays a category",
          lambda: ("sale_quarter" in heda["categorical_columns"], heda["categorical_columns"]))
    m = run_model_comparison(h, "price", "regression")
    check("houses", "Known-formula price is learnable (R2 >= 0.95)",
          lambda: (m["results"][m["best_model"]]["r2_score"] >= .95, f"{m['best_model']} {m['results'][m['best_model']]}"))
    check("houses", "Scale-sensitive KNN gets a fair chance (R2 >= 0.80)",
          lambda: (m["results"]["KNN"]["r2_score"] >= .80, m["results"]["KNN"]))
    check("houses", "Missing prices not imputed as training answers",
          lambda: (m["train_size"] + m["test_size"] == t["labelled_rows"], f"{m['train_size'] + m['test_size']} vs {t['labelled_rows']}"))

    # ── Edge cases ──
    messy, t = make_edge_cases()

    def survives():
        e, _, eeda = run_stages(messy, None, use_llm=False)
        json.dumps(eeda, allow_nan=False, default=str)
        return True, "ok"
    check("edge_cases", "Empty/constant/true-false columns give valid JSON", survives)

    def units():
        e, _, _ = run_stages(messy, None, use_llm=False)
        w = e["weight"]
        if not pd.api.types.is_numeric_dtype(w):
            return True, "left as text"
        return close(w.max() / w.min(), t["weight_max_over_min"]), f"max/min={w.max() / w.min():.2f}, true 8.0"
    check("edge_cases", "Mixed '500g' and '1.5kg' not silently mixed up", units)
    return results


# ─────────────────────────────── LLM evaluation ───────────────────────────────

PLANTED = {
    "October is the peak month": r"2025-10|\boct(ober)?\b",
    "February is the weakest month": r"2025-02|\bfeb(ruary)?\b",
    "West leads on revenue": r"\bwest\b",
    "Electronics has the highest prices": r"\belectronics\b",
    "Slow delivery goes with returns or low ratings": r"delivery",
    "12% of ratings are missing": r"(missing|incomplete|gap|lack)[^.]*rating|rating[^.]*(missing|incomplete|gap|lack)",
}


def llm_evaluation(runs):
    messy, _ = make_store_sales()
    records = []
    for i in range(runs):
        df_clean, _, eda = run_stages(messy, "returned", use_llm=True)
        eda["problem_type"] = "classification"
        evidence = insight_agent.build_user_prompt(eda)
        used_fallback = []
        real = insight_agent._build_dynamic_fallback
        with mock.patch.object(insight_agent, "_build_dynamic_fallback",
                               side_effect=lambda s: used_fallback.append(1) or real(s)):
            cards = insight_agent.generate_insights(eda)
        org = organize_insights(cards, list(df_clean.columns))
        text = "\n".join(" ".join(str(c.get(k, "")) for k in ("headline", "narrative", "takeaway")) for c in cards)
        text += "\n" + eda.get("executive_summary", "")
        claims, bad = extract_numbers(text), find_ungrounded(text, evidence)
        report = eda.get("grounding", {})
        found = {k: bool(re.search(p, text, re.I)) for k, p in PLANTED.items()}
        records.append({
            "run": i + 1, "written_by": "fallback template" if used_fallback else "LLM",
            "numbers_total": len(claims), "numbers_ungrounded": bad,
            "grounding_pct": round(100 * (1 - len(bad) / max(len(claims), 1)), 1),
            "first_draft_ungrounded": report.get("ungrounded_in_first_draft"),
            "insights_removed": report.get("insights_removed"),
            "planted_found": found, "recall_pct": round(100 * sum(found.values()) / len(found), 1),
            "coverage_pct": org["coverage_stats"]["coverage_pct"],
            "executive_summary": eda.get("executive_summary"), "insights": cards,
        })
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "insight_evaluation"))
    args = ap.parse_args()

    checks = ground_truth_checks()
    passed = sum(c["passed"] for c in checks)
    lines = ["# AutoAnalyst Insight Correctness Evaluation", "",
             f"## 1. Ground-truth checks: {passed}/{len(checks)} passed", "",
             "| Dataset | Check | Result | Detail |", "|---|---|---|---|"]
    for c in checks:
        detail = c["detail"].replace("|", "/")
        lines.append(f"| {c['dataset']} | {c['check']} | {'PASS' if c['passed'] else '**FAIL**'} | {detail} |")

    records = []
    if not args.no_llm:
        records = llm_evaluation(args.runs)
        lines += ["", "## 2. Insight Agent output (store_sales)", "",
                  "| Run | Written by | Numbers cited | Grounded | Planted facts found | Attribute coverage |",
                  "|---:|---|---:|---:|---:|---:|"]
        for r in records:
            lines.append(f"| {r['run']} | {r['written_by']} | {r['numbers_total']} | {r['grounding_pct']}% | "
                         f"{r['recall_pct']}% | {r['coverage_pct']}% |")
        for r in records:
            missed = [k for k, v in r["planted_found"].items() if not v]
            lines.append(f"\nRun {r['run']}: ungrounded numbers shown to user = {r['numbers_ungrounded'] or 'none'}; "
                         f"caught in first draft = {r['first_draft_ungrounded'] or 'none'}; insights removed = {r['insights_removed']}; "
                         f"planted facts missed = {missed or 'none'}")
    report = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(report)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"checks": checks, "llm_runs": records}, f, indent=2, ensure_ascii=False, default=str)
    print("\n" + report)


if __name__ == "__main__":
    main()
