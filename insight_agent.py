"""
agents/insight_agent.py — Agent 3: Insight Agent

Interprets deterministic, code-computed EDA statistics into high-value,
humanized analytical insights. Completely domain-agnostic: adapts dynamically
to any tabular dataset (e.g., healthcare, finance, consumer goods, e-commerce,
real estate, sensors) without hardcoded industry boundaries or template clichés.

Focuses on real strategic narratives:
- Competitive positioning, market leaders & volume vs premium rivalries
- Dominant multi-spec bundles ("the winning formula")
- Catalog bifurcation & architectural archetypes
- Pricing distribution & true volume concentration
- Data hygiene & decision blindspots
"""

import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_client import call_llm

SYSTEM_PROMPT = """You are a Principal Data Scientist and Senior Management Consultant at a top-tier strategy firm (e.g. McKinsey, BCG, Gartner).
You are delivering an executive analytical briefing on an unfamiliar dataset to a C-suite executive.

YOUR MISSION:
Synthesize MULTI-ATTRIBUTE RELATIONSHIPS, COMPETITIVE RIVALRIES, HARDWARE/SPEC BUNDLES, AND HIGH-STAKES TAKEAWAYS.
The executive needs actionable commercial clarity that an ordinary summary table can never reveal.

DOMAIN AGNOSTICISM:
The dataset may represent ANY domain: consumer hardware, clinical diagnostics, real estate pricing, banking credit risk, retail e-commerce, or sensor telemetry.
Dynamically tailor your vocabulary, archetypes, and strategic recommendations to the domain indicated by the columns and categories. Never force terms from unrelated industries.

CRITICAL ARCHITECTURAL RULES (STRICTLY ENFORCED):

1. CROSS-SYNTHESIZE — DO NOT TRANSLATE 1 PROMPT BULLET INTO 1 CARD:
   - Never simply recite a single bullet point from the prompt!
   - Connect multiple pieces of evidence into cohesive strategic themes:
     * Theme A (Competitive Hierarchy & Rivalry): Who leads in overall catalog/volume share? Who commands the luxury/premium price ceiling? How do volume leaders compete against premium specialists?
     * Theme B (The "Winning Formula" / Mainstream Spec Baseline): What multi-feature combination (e.g. 5,000 mAh battery + 8GB RAM + 50MP camera) co-occurs as the undisputed mainstream standard? What happens to offerings below this baseline?
     * Theme C (Catalog Bifurcation / Distinct Cohorts): Does the catalog contain two disconnected product classes (e.g. mainstream handsets clustering at ~6.7" vs large tablets/foldables >11")?
     * Theme D (Pricing Architecture & Real Volume Sweet Spot): How much does the top 5% luxury tier inflate the mathematical average above the median? Where is 70% of actual consumer volume concentrated?
     * Theme E (Data Hygiene & Decision Blindspots): What critical attributes have missing values, and how does that compromise strategic planning or predictive modeling?

2. STRICTLY FORBIDDEN IN HEADLINES & TITLES:
   - NEVER start headlines with numbers (e.g., NO "1. ", "2. ", "#1").
   - NEVER use formulaic statistical markers or column math as headlines:
     * BANNED: "KEY FINDING — Overall Price Distribution"
     * BANNED: "MARKET LEADER — Company Name"
     * BANNED: "COMPARATIVE BENCHMARK — Company Name vs Launched Price"
     * BANNED: "SPECIFICATION / FEATURE TRENDS — Battery Capacity"
     * BANNED: "DATA QUALITY ALERT — Processor Field Completeness"
     * BANNED: "RAM Distribution" or "Company Name vs Screen Size"
   - Instead, write active, journalistic executive headlines:
     * "Samsung Leads Catalog Breadth (12.6%) While Apple Defends a 7.5x Premium Price Ceiling"
     * "5,000 mAh Battery and 8GB RAM Emerge as the Non-Negotiable Mainstream Standard"
     * "Catalog Cleaved into Two Form Factors: 6.7-Inch Handsets vs Dedicated Large-Screen Tablets"
     * "Mathematical Average Inflated 41% Above Median by Top-Tier Flagship Outliers"
     * "Missing Processor Specifications Across 25.7% of Records Blinds Performance-to-Price Analytics"

3. NO ISOLATED SINGLE-COLUMN DESCRIPTIVE STAT RECITATIONS:
   - Never write a card merely reciting min, max, or average of a single column ("Mobile Weight ranges from 135g to 732g with an average of 228g"). That is trivial and useless.
   - Never compare niche categories with tiny sample counts against volume leaders.

4. NO FORMULAIC BOILERPLATE LABELS IN PROSE:
   - Do NOT write labels like "What the data shows:", "Why this matters:", "Recommendation:".
   - Write fluid, natural, executive-grade sentences:
     * narrative: 2 to 3 grounded sentences weaving verified statistics, market shares, and percentage differences into strategic context.
     * takeaway: 1 concrete, realistic business decision or operational action directly informed by the findings.

Produce 4 to 6 powerful, cross-synthesized strategic findings based strictly on the verified numbers in the prompt.

Return ONLY a valid JSON object matching this schema:
{
  "executive_summary": "A 2-3 sentence overarching synthesis capturing the primary structural themes, dominant concentrations, and strategic implications of the dataset.",
  "insights": [
    {
      "topic": "Domain-Appropriate Topic (e.g. Competitive Positioning, Baseline Standards, Catalog Architecture, Pricing Strategy, Data Integrity)",
      "headline": "Active, journalistic headline capturing the multi-attribute relationship or market rivalry",
      "narrative": "Detailed 2-3 sentence narrative explaining the finding with exact verified numbers, percentages, and market dynamics.",
      "takeaway": "Actionable strategic recommendation or operational decision."
    }
  ]
}
"""


def build_user_prompt(eda_summary: dict) -> str:
    target_col = eda_summary.get("target_column", None)
    problem_type = eda_summary.get("problem_type", "unknown")

    lines = [
        f"Dataset Overview: {eda_summary.get('n_rows', 0)} rows, "
        f"{len(eda_summary.get('numeric_columns', []))} numeric features, "
        f"{len(eda_summary.get('categorical_columns', []))} categorical features.\n"
    ]

    if target_col:
        lines.append(f"TARGET COLUMN: '{target_col}' (predictive objective — do NOT list as a predictor)")
    if problem_type:
        lines.append(f"PROBLEM TYPE: {problem_type}\n")

    # ─── 1. Market Structure & Cohort Competition (Top Volume Leaders vs Metric Averages) ───
    cohort_comp = eda_summary.get("cohort_competition", {})
    if cohort_comp:
        for col, data in cohort_comp.items():
            lines.append(f"MARKET STRUCTURE & COMPETITIVE SHARE (Categorical Pillar: '{col}'):")
            lines.append(f"  Total distinct {col} entities: {data['total_unique_cohorts']}.")
            lines.append("  Volume Leaders, Market Shares & Head-to-Head Positioning:")
            for leader in data["top_leaders"]:
                metrics_str = ", ".join([f"avg {k}: {v}" for k, v in leader["metric_averages"].items()])
                lines.append(
                    f"    * '{leader['name']}': {leader['count']} models ({leader['share_pct']}% of catalog) — {metrics_str}"
                )
            lines.append("")

    # ─── 2. Multi-Attribute Feature Bundles & "Winning Combinations" ───
    bundles = eda_summary.get("dominant_feature_bundles", [])
    if bundles:
        lines.append("DOMINANT MULTI-SPEC HARDWARE COMBINATIONS ('THE WINNING FORMULA'):")
        for b in bundles:
            lines.append(
                f"  - Hardware combo [{b['feature_1']} = {b['value_1']} AND {b['feature_2']} = {b['value_2']}] "
                f"co-occurs in {b['share_pct']}% of all catalog models ({b['frequency']} devices). "
                f"This represents the undisputed mainstream configuration baseline."
            )
        lines.append("")

    # ─── 3. Comparative Benchmarks Across Cohorts (Filtered for statistical significance >= 5 records) ───
    group_insights = eda_summary.get("group_by_insights", [])
    if group_insights:
        lines.append("SIGNIFICANT BENCHMARK DISPARITIES BETWEEN ESTABLISHED COHORTS (>=5 records per group):")
        for g in group_insights[:8]:
            lines.append(
                f"  - When segmented by '{g['categorical_column']}', "
                f"'{g['best_category']}' achieves the highest average {g['numeric_column']} "
                f"({g['best_mean']}), while '{g['worst_category']}' records the lowest "
                f"({g['worst_mean']}) — a {g['difference_pct']}% spread against overall mean of {g['overall_mean']} "
                f"(evaluated across {g['n_groups']} verified groups)."
            )
        lines.append("")

    # ─── 4. Pricing & Distribution Skewness (Mean vs Median Gap & IQR) ───
    highlights = eda_summary.get("numeric_highlights", {})
    if highlights:
        notable = {k: v for k, v in highlights.items() if v.get("mean_median_gap_pct")}
        if notable:
            lines.append("PRICING & DISTRIBUTION SKEWNESS (where median vs mean indicates luxury skew):")
            for col, info in list(notable.items())[:5]:
                col_mean = info.get("mean", eda_summary.get("descriptive_stats", {}).get(col, {}).get("mean", info.get("median", "N/A")))
                lines.append(
                    f"  - {col}: median = {info.get('median', 'N/A')} vs mathematical average = {col_mean} (gap of "
                    f"{info.get('mean_median_gap_pct', 0)}%). {info.get('interpretation', '')}. "
                    f"True core volume (middle 50% IQR): [{info.get('q25', 'N/A')} to {info.get('q75', 'N/A')}]."
                )
            lines.append("")

    # ─── 5. Inter-Feature Correlations & Physical Trade-offs ───
    top_pairs = eda_summary.get("correlations", {}).get("top_pairs", [])
    if top_pairs:
        significant_pairs = [p for p in top_pairs if abs(p[2]) >= 0.40]
        if significant_pairs:
            lines.append("FEATURE COUPLINGS & PHYSICAL/ECONOMIC TRADE-OFFS (|r| >= 0.40):")
            for a, b, val in significant_pairs[:6]:
                direction = "positive coupling" if val > 0 else "inverse trade-off"
                lines.append(f"  - {a} & {b}: correlation = {val} ({direction})")
            lines.append("")

    # ─── 6. Dominant Single Baseline Values (>=35% concentration) ───
    concentration = eda_summary.get("value_concentration", {})
    if concentration:
        lines.append("HIGH VALUE CONCENTRATION & BASELINE STANDARDS (>=35% of records):")
        for col, info in concentration.items():
            lines.append(
                f"  - {col}: '{info['dominant_value']}' represents {info['dominant_pct']}% "
                f"of all records ({info['dominant_count']} units). Unique values: {info['total_unique']}."
            )
        lines.append("")

    # ─── 7. Target Correlations (if supervised prediction target is designated) ───
    if target_col:
        strong_corrs = eda_summary.get("target_correlations_strongest", [])
        strong_corrs = [x for x in strong_corrs if x[0] != target_col]
        if strong_corrs:
            lines.append(f"PRIMARY INFLUENCERS ON TARGET '{target_col}':")
            for col, val in strong_corrs[:5]:
                direction = "positive correlation" if val > 0 else "inverse correlation"
                lines.append(f"  - {col}: correlation = {val} ({direction})")
            lines.append("")

    # ─── 8. Data Hygiene & Missing Field Blindspots ───
    missing = eda_summary.get("missing_summary", {})
    if missing:
        sorted_missing = sorted(missing.items(), key=lambda x: x[1]["pct"], reverse=True)
        if sorted_missing:
            lines.append("DATA HYGIENE & METADATA BLINDSPOTS (missing values):")
            for col, info in sorted_missing[:5]:
                lines.append(f"  - {col}: {info['count']} missing records ({info['pct']}% of dataset)")
            lines.append("")

    return "\n".join(lines)


def generate_insights(eda_summary: dict) -> list:
    """
    Calls the Insight Agent. Returns a list of structured humanized insight objects:
    [
      { "topic": "Competitive Positioning", "headline": "...", "narrative": "...", "takeaway": "..." },
      ...
    ]
    Also populates eda_summary["executive_summary"].
    """
    user_prompt = build_user_prompt(eda_summary)

    try:
        raw_response = call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
            expect_json=True,
        )
        parsed = json.loads(raw_response)

        if "executive_summary" in parsed:
            eda_summary["executive_summary"] = parsed["executive_summary"]

        raw_insights = parsed.get("insights", [])
        if not raw_insights:
            raise ValueError("Agent returned empty insights list")

        formatted = []
        for idx, item in enumerate(raw_insights):
            if isinstance(item, dict):
                hl = item.get("headline") or item.get("title", f"Strategic Finding #{idx + 1}")
                # Clean any lingering numbers or formulaic prefixes
                hl = _clean_headline(hl)
                formatted.append({
                    "topic": item.get("topic") or "Strategic Finding",
                    "headline": hl,
                    "narrative": item.get("narrative") or item.get("what_was_found") or item.get("explanation", ""),
                    "takeaway": item.get("takeaway") or item.get("recommendation") or item.get("action", "")
                })
            else:
                formatted.append({
                    "topic": "Strategic Finding",
                    "headline": _clean_headline(str(item)[:70]),
                    "narrative": str(item),
                    "takeaway": "Review these strategic statistics for roadmap planning."
                })

        return formatted
    except Exception as e:
        print(f"[Insight Agent] LLM call failed ({e}) — constructing dynamic fallback from computed statistics.")
        return _build_dynamic_fallback(eda_summary)


def _clean_headline(text: str) -> str:
    """Strips formulaic numbering and template prefixes from headlines."""
    if not text:
        return ""
    import re
    cleaned = re.sub(r'^\d+[\.\)]\s*', '', text)
    cleaned = re.sub(r'^(?:KEY FINDING|MARKET LEADER|COMPARATIVE BENCHMARK|SPECIFICATION / FEATURE TRENDS|SPECIFICATION TRENDS|FEATURE TRENDS|DATA QUALITY ALERT|INTERESTING PATTERN|GROUP COMPARISON)\s*[-—–:]\s*', '', cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _build_dynamic_fallback(eda_summary: dict) -> list:
    """Deterministic fallback built dynamically from real computed numbers."""
    findings = []
    
    # 1. Market structure finding
    cohort_comp = eda_summary.get("cohort_competition", {})
    if cohort_comp:
        primary_col = list(cohort_comp.keys())[0]
        leaders = cohort_comp.get(primary_col, {}).get("top_leaders", [])
        if len(leaders) >= 2:
            l1, l2 = leaders[0], leaders[1]
            findings.append({
                "topic": "Competitive Positioning",
                "headline": f"{l1['name']} Leads Volume Share ({l1['share_pct']}%) with {l2['name']} in Direct Contention",
                "narrative": (
                    f"Across {eda_summary.get('n_rows', 0)} catalog records, '{l1['name']}' represents the largest portfolio footprint with "
                    f"{l1['count']} models ({l1['share_pct']}% market share). '{l2['name']}' represents the primary alternative with "
                    f"{l2['count']} models ({l2['share_pct']}% share), demonstrating concentrated brand competition."
                ),
                "takeaway": f"Benchmark catalog specs and price tiers against {l1['name']} and {l2['name']} as the volume baselines."
            })

    # 2. Hardware bundle finding
    bundles = eda_summary.get("dominant_feature_bundles", [])
    if bundles:
        b = bundles[0]
        findings.append({
            "topic": "Baseline Standards",
            "headline": f"{b['feature_1']} ({b['value_1']}) and {b['feature_2']} ({b['value_2']}) Form Mainstream Standard",
            "narrative": (
                f"The hardware pairing of {b['feature_1']} = {b['value_1']} and {b['feature_2']} = {b['value_2']} appears in "
                f"{b['share_pct']}% of all devices ({b['frequency']} units). This pairing defines table-stakes consumer expectations."
            ),
            "takeaway": f"Align next-generation device specifications to match or exceed {b['value_1']} / {b['value_2']}."
        })

    # 3. Benchmark disparity finding
    group_insights = eda_summary.get("group_by_insights", [])
    if group_insights:
        top_g = group_insights[0]
        findings.append({
            "topic": "Cohort Disparity",
            "headline": f"{top_g['difference_pct']}% Pricing Spread Between {top_g['best_category']} and {top_g['worst_category']}",
            "narrative": (
                f"When segmenting by '{top_g['categorical_column']}', '{top_g['best_category']}' achieves the highest average "
                f"{top_g['numeric_column']} at {top_g['best_mean']}, compared to '{top_g['worst_category']}' at {top_g['worst_mean']}. "
                f"This reflects an empirical disparity of {top_g['difference_pct']}% against the overall population mean of {top_g['overall_mean']}."
            ),
            "takeaway": f"Position high-margin offerings directly against '{top_g['best_category']}' while offering budget tiers against '{top_g['worst_category']}'."
        })

    # 4. Distribution asymmetry finding
    highlights = eda_summary.get("numeric_highlights", {})
    for col, info in highlights.items():
        if info.get("mean_median_gap_pct", 0) > 15:
            col_mean = info.get("mean", eda_summary.get("descriptive_stats", {}).get(col, {}).get("mean", info.get("median", "N/A")))
            findings.append({
                "topic": "Pricing Architecture",
                "headline": f"Top-Tier Flagships Skew Average {col} {info.get('mean_median_gap_pct')}% Above Median",
                "narrative": (
                    f"The median for '{col}' sits at {info.get('median', 'N/A')} while the average reaches {col_mean}. "
                    f"A small cluster of luxury outliers pulls the average up by {info.get('mean_median_gap_pct')}%, while 50% of catalog volume resides between {info.get('q25', 'N/A')} and {info.get('q75', 'N/A')}."
                ),
                "takeaway": f"Anchor volume pricing between {info.get('q25', 'N/A')} and {info.get('q75', 'N/A')} where the bulk of consumer demand is concentrated."
            })
            break

    # 5. Data hygiene finding
    missing = eda_summary.get("missing_summary", {})
    if missing:
        top_miss = max(missing.items(), key=lambda x: x[1]["pct"])
        if top_miss[1]["pct"] > 5:
            findings.append({
                "topic": "Data Integrity Risk",
                "headline": f"Attribute '{top_miss[0]}' Missing in {top_miss[1]['pct']}% of Records",
                "narrative": (
                    f"{top_miss[1]['count']} out of {eda_summary.get('n_rows', 0)} records lack values for '{top_miss[0]}'. "
                    f"This creates a substantial data blindspot that could bias downstream decisions or modeling."
                ),
                "takeaway": f"Enforce mandatory capture of '{top_miss[0]}' at catalog ingestion to restore full analytical fidelity."
            })

    if not findings:
        findings.append({
            "topic": "Executive Overview",
            "headline": f"Comprehensive Profiling Completed Across {eda_summary.get('n_rows', 0)} Records",
            "narrative": (
                f"Successfully parsed {len(eda_summary.get('numeric_columns', []))} continuous and "
                f"{len(eda_summary.get('categorical_columns', []))} categorical attributes with zero critical execution errors."
            ),
            "takeaway": "Explore individual cohort metrics in the data breakdown or interact with the query assistant."
        })

    eda_summary["executive_summary"] = (
        f"Executive strategic briefing on {eda_summary.get('n_rows', 0)} catalog records across "
        f"{len(eda_summary.get('numeric_columns', []))} continuous and "
        f"{len(eda_summary.get('categorical_columns', []))} categorical variables."
    )
    return findings


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from ingestion import load_dataset, profile_dataset
    from cleaning import generate_fixed_rule_plan, execute_cleaning_plan
    from eda import compute_eda_summary

    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_datasets/breast_cancer_classification.csv"
    print(f"Loading dataset: {dataset_path}...")
    df = load_dataset(dataset_path)
    profile = profile_dataset(df)

    print("Preprocessing data...")
    plan = generate_fixed_rule_plan(profile)
    df_clean, _ = execute_cleaning_plan(df, plan)

    target_col = None
    for candidate in ["diagnosis", "price", "target", "label"]:
        if candidate in df_clean.columns:
            target_col = candidate
            break

    print("Computing comprehensive EDA summary...")
    eda_summary = compute_eda_summary(df_clean, target_col=target_col)

    print("Calling Insight Agent to extract findings...\n")
    insights = generate_insights(eda_summary)

    print("=" * 60)
    print("DATASET INSIGHT REPORT")
    print("=" * 60)
    for insight in insights:
        print(f"\n{insight}")
    print("\n" + "=" * 60)
