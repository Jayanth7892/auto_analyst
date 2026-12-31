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
import re
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.grounding import extract_numbers, find_ungrounded
from core.llm_client import call_llm

SYSTEM_PROMPT = """You are a Principal Data Scientist and Senior Analytics Consultant.
You are delivering a clear, data-verified executive briefing on an unfamiliar tabular dataset.

YOUR MISSION:
Synthesize MULTI-ATTRIBUTE RELATIONSHIPS, TEMPORAL/MONTHLY TRENDS, SEGMENT LEADERS, AND STATISTICAL DRIVERS strictly from the verified numbers provided in the prompt.

DOMAIN ADAPTABILITY (CRITICAL):
- Adapt your terminology strictly to the dataset's real columns (e.g., Sales/Retail: revenue, orders, regions, months; Healthcare: diagnosis, patients, clinical metrics; Real Estate: price, sqft, neighborhoods; Finance: credit, defaults, income).
- NEVER invent domain terms or examples not present in the dataset.

ARCHITECTURAL RULES:
1. SYNTHESIZE MULTIPLE FACTS — DO NOT MERELY RECITE ONE NUMBER:
   - Combine related facts into cohesive analytical themes:
     * Temporal / Monthly Performance (when time/date data exists): Which month/period peaked vs. lagged, and what is the overall trajectory?
     * Segment / Category Leaders & Disparities: Which category leads in total volume/revenue vs. highest average per record?
     * Distribution Skew & Outliers: How much do top-tier outliers pull the mean above the median, and where does the middle 50% (IQR) sit?
     * Key Drivers & Correlations: Which numeric features strongly co-vary or correlate with the target variable?
     * Dominant Clusters & Data Hygiene: Which values dominate (>35% share) or have critical missing data affecting reliability?

2. STRICTLY FORBIDDEN IN HEADLINES:
   - NEVER start headlines with numbers (NO "1. ", "2. ", "#1").
   - NEVER use template prefixes like "KEY FINDING —", "MARKET LEADER —", "COMPARATIVE BENCHMARK —", "DATA QUALITY ALERT —".
   - Write active, clear, factual headlines grounded in the dataset's real entities and numbers.

3. PROSE & GROUNDING RULES:
   - Write fluid sentences without boilerplate labels ("What the data shows:", "Why this matters:").
   - Cite ONLY exact numbers present in the prompt. Never fabricate counts, percentages, or categories.
   - Do NOT calculate new numbers (differences, ratios, shares). If a comparison is not given, describe it in words.
   - Correlation is not causation: say "is associated with", never "causes" or "reduces".
   - RESULT RATES BY GROUP are the most important evidence when present. The first one listed must be an insight: give the
     percentage of the highest and the lowest group.
   - Some number columns are codes (listed under NUMBER CODES). You do not know which end is better: 1 can be the best.
     Always name the exact value ("Pclass 1", "Pclass 3") and never write "higher/lower/upper class" or similar.
   - A correlation with the target is stated for one named class. Keep that class and that direction.
   - You cannot see the charts. Never describe how a chart looks or what it "shows".
   - Say it in plain words a non-expert understands; explain any statistic you mention.
   - If a column has a notable share of missing values, one insight must say so.
   - Match each insight to the most relevant chart from AVAILABLE VISUALIZATIONS using its exact `chart_id` (or `null` if none fits).

Produce 4 to 6 high-value, non-redundant insights covering different aspects of the dataset.

Return ONLY a valid JSON object matching this schema:
{
  "executive_summary": "A 2-3 sentence overarching synthesis capturing the dataset's core structure, top trends/drivers, and key risks.",
  "insights": [
    {
      "topic": "Short Domain Topic (e.g. Monthly Performance, Segment Positioning, Pricing Distribution, Predictive Drivers, Data Integrity)",
      "headline": "Active, factual headline summarizing the multi-attribute finding",
      "narrative": "2 to 3 grounded sentences citing exact computed metrics, comparisons, and percentages.",
      "takeaway": "1 concrete, actionable decision or next step informed by the data.",
      "chart_id": "exact chart id from AVAILABLE VISUALIZATIONS or null"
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

    # ─── 0a. How often the yes/no result happens per group ───
    rates = eda_summary.get("outcome_rates", [])
    if rates:
        lines.append("RESULT RATES BY GROUP (strongest link first):")
        for r in rates[:6]:
            lines.append("  - {} = {} by '{}': {}. Overall {}%.".format(
                r["outcome_column"], r["outcome_value"], r["group_column"],
                "; ".join("{} {} -> {}% ({} of {})".format(r["group_column"], g["value"], g["pct"], g["count"], g["size"])
                          for g in r["groups"][:12]), r["overall_pct"]))
        lines.append("")
    coded = eda_summary.get("coded_columns", [])
    if coded:
        lines.append("NUMBER CODES (name the exact value, never 'higher' or 'lower'): " + ", ".join(map(str, coded)) + "\n")

    # ─── 0. Temporal / Monthly Performance Trends ───
    ts = eda_summary.get("time_series_analysis", {})
    if ts and ts.get("labels"):
        agg_word = "Total" if ts.get("agg") == "sum" else "Average"
        lines.append(f"PERFORMANCE BY {ts['granularity'].upper()} ({agg_word} {ts['measure_col']} via '{ts['time_col']}'):")
        lines.append(
            f"  - Peak {ts['granularity']}: '{ts['peak_period']}' ({agg_word} = {ts['peak_value']}) | "
            f"Lowest {ts['granularity']}: '{ts['low_period']}' ({agg_word} = {ts['low_value']})"
        )
        lines.append(
            f"  - First period vs last period only ({ts['labels'][0]} -> {ts['labels'][-1]}): {ts['overall_change_pct']:+.1f}%. "
            "This compares two periods; it does NOT mean a steady rise or decline."
            + (f" | Total {ts['measure_col']} over all periods: {ts.get('total_sum', 'N/A')}" if ts.get("agg") == "sum" else "")
        )
        period_pairs = ", ".join(f"{l}: {v}" for l, v in zip(ts["labels"], ts["values"]))
        lines.append(f"  - Period breakdown: {period_pairs}\n")

    # ─── 1. Segment & Category Structure ───
    cohort_comp = eda_summary.get("cohort_competition", {})
    if cohort_comp:
        for col, data in cohort_comp.items():
            lines.append(f"SEGMENT STRUCTURE & VOLUME SHARE (Category: '{col}'):")
            lines.append(f"  Total distinct {col} groups: {data['total_unique_cohorts']}.")
            lines.append("  Top Segments, Share & Metric Averages:")
            for leader in data["top_leaders"]:
                metrics_str = ", ".join([f"avg {k}: {v}" for k, v in leader["metric_averages"].items()])
                lines.append(
                    f"    * '{leader['name']}': {leader['count']} records ({leader['share_pct']}% share) — {metrics_str}"
                )
            lines.append("")

    # ─── 1b. Who leads on the main measure (not just on record count) ───
    for bd in eda_summary.get("category_breakdowns", []):
        if not bd.get("measure_labels"):
            continue
        word = "Total" if bd["agg"] == "sum" else "Average"
        shares = bd.get("measure_share_pct") or [None] * len(bd["measure_labels"])
        parts = [f"'{l}': {v}" + (f" ({s}% of total)" if s is not None else "")
                 for l, v, s in zip(bd["measure_labels"], bd["measure_values"], shares)]
        lines.append(f"{word.upper()} {bd['measure_col']} BY '{bd['column']}' (highest first): " + ", ".join(parts))
    if eda_summary.get("category_breakdowns"):
        lines.append("")

    # ─── 2. Dominant Multi-Attribute Combinations ───
    bundles = eda_summary.get("dominant_feature_bundles", [])
    if bundles:
        lines.append("DOMINANT MULTI-ATTRIBUTE COMBINATIONS:")
        for b in bundles:
            lines.append(
                f"  - Combination [{b['feature_1']} = {b['value_1']} AND {b['feature_2']} = {b['value_2']}] "
                f"co-occurs in {b['share_pct']}% of all records ({b['frequency']} rows)."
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
                f"({g['worst_mean']})"
                + (f" — '{g['best_category']}' is {g['difference_pct']}% higher ({g['ratio']} times '{g['worst_category']}')"
                   if g.get("difference_pct") is not None else "")
                + f". Overall mean {g['overall_mean']}, {g['n_groups']} groups compared."
            )
        lines.append("")

    # ─── 4. Pricing & Distribution Skewness (Mean vs Median Gap & IQR) ───
    highlights = eda_summary.get("numeric_highlights", {})
    if highlights:
        notable = {k: v for k, v in highlights.items() if v.get("mean_median_gap_pct")}
        if notable:
            lines.append("DISTRIBUTION SKEWNESS (where the mean and median differ):")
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
                if a in coded or b in coded:
                    direction = f"as the number in {a} goes up, {b} tends to go {'up' if val > 0 else 'down'}"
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
        strong_corrs = [x for x in strong_corrs if x[0] != target_col and abs(x[1]) >= 0.1]
        if strong_corrs:
            pos = eda_summary.get("target_positive_class")
            goal = f"'{target_col}' = '{pos}'" if pos else f"'{target_col}'"
            lines.append(f"NUMERIC FEATURES MOST ASSOCIATED WITH {goal}:")
            rated = {r["group_column"] for r in rates if r["outcome_column"] == target_col}
            for col, val in strong_corrs[:5]:
                if col in rated:
                    continue        # the exact rate of every value is given above, which cannot be misread
                if pos:
                    meaning = f"higher {col} goes with {'MORE' if val > 0 else 'FEWER'} {goal} records"
                else:
                    meaning = f"higher {col} goes with {'HIGHER' if val > 0 else 'LOWER'} {goal}"
                lines.append(f"  - {col}: correlation = {val} ({meaning})")
            lines.append("")

    # ─── 8. Data Hygiene & Missing Field Blindspots ───
    missing = eda_summary.get("missing_summary", {})
    if missing:
        sorted_missing = sorted(missing.items(), key=lambda x: x[1]["pct"], reverse=True)
        if sorted_missing:
            lines.append("MISSING VALUES IN THE ORIGINAL DATA (before cleaning):")
            for col, info in sorted_missing[:5]:
                lines.append(f"  - {col}: {info['count']} missing records ({info['pct']}% of dataset)")
            lines.append("")

    # ─── 9. Available Visualizations (for binding chart_id evidence) ───
    charts = eda_summary.get("visualizations", [])
    if charts:
        lines.append("AVAILABLE VISUALIZATIONS (use exact `chart_id` in each insight's `chart_id` field):")
        for c in charts:
            lines.append(
                f"  - id='{c['id']}' | type={c['chart_type']} | title='{c['title']}' | attributes={c.get('attributes', [])}"
            )
        lines.append("")

    return "\n".join(lines)


def _match_best_chart_id(item: dict, charts: list[dict]) -> str | None:
    """Match an insight card to the best supporting visualization if chart_id is missing/invalid."""
    if not charts:
        return None
    valid_ids = {c["id"]: c for c in charts}
    given_id = item.get("chart_id")
    if given_id and given_id in valid_ids:
        return given_id

    text = f"{item.get('topic', '')} {item.get('headline', '')} {item.get('narrative', '')}".lower()
    best_id = None
    best_score = 0
    for c in charts:
        score = 0
        for attr in c.get("attributes", []):
            if str(attr).lower() in text:
                score += 3
        if c.get("category") == "temporal" and any(k in text for k in ["month", "year", "trend", "peak", "period", "time", "quarter"]):
            score += 4
        if c.get("category") == "correlation" and any(k in text for k in ["correlat", "predict", "driver", "relationship", "scatter"]):
            score += 3
        if c.get("category") == "distribution" and any(k in text for k in ["median", "skew", "outlier", "iqr", "distribution"]):
            score += 3
        if c.get("category") in ("comparison", "composition") and any(k in text for k in ["share", "segment", "category", "highest", "lowest", "lead"]):
            score += 2
        if score > best_score:
            best_score = score
            best_id = c["id"]
    return best_id if best_score > 0 else None


def _card_text(card) -> str:
    if not isinstance(card, dict):
        return str(card)
    return " ".join(str(v) for k, v in card.items() if k != "chart_id")


def _misread_codes(text: str, coded_columns: list) -> list[str]:
    """Phrases such as 'higher class' for a code column 'Pclass', where the reader cannot tell which end is meant."""
    def is_code(word):
        word = (word or "").lower()
        stem = word[:-2] if word.endswith("sses") else word[:-1] if word.endswith("s") and not word.endswith("ss") else word
        return len(stem) >= 4 and any(stem in str(c).lower() for c in coded_columns)

    found = []
    for m in re.finditer(r"\b(higher|lower|upper|highest|lowest)[- ]([a-z]+)(?:[- ]([a-z]+))?", text, re.I):
        rank, first, second = m.groups()
        if is_code(first):
            found.append(f"{rank} {first}")
        elif is_code(second) and not first.lower().endswith("s"):      # 'higher ticket class', not 'lower fares class'
            found.append(f"{rank} {first} {second}")
    return found


def _rate_card(rate: dict) -> dict:
    """An insight written by code from one outcome rate; used when the LLM leaves the strongest one out."""
    top, low = max(rate["groups"], key=lambda g: g["pct"]), min(rate["groups"], key=lambda g: g["pct"])
    col, result = rate["group_column"], f"{rate['outcome_column']} = {rate['outcome_value']}"
    return {
        "topic": f"{rate['outcome_column']} by {col}",
        "headline": f"{result} for {top['pct']}% of {col} {top['value']}, but only {low['pct']}% of {col} {low['value']}",
        "narrative": (f"That is {top['count']} of {top['size']} records for {col} {top['value']}, and {low['count']} of "
                      f"{low['size']} for {col} {low['value']}. Across all records it is {rate['overall_pct']}%. "
                      "This shows a link, not a cause."),
        "takeaway": f"Look at {col} first when you want to understand {rate['outcome_column']}.",
        "chart_id": "chart_rate_1",
        "attributes_involved": [col, rate["outcome_column"]],
    }


def _ensure_top_rate(cards: list, eda_summary: dict) -> list:
    """The strongest group difference must reach the user, whatever the LLM chose to write about."""
    rates = eda_summary.get("outcome_rates") or []
    if not rates:
        return cards
    pcts = [g["pct"] for g in rates[0]["groups"]]
    for card in cards:
        shown = extract_numbers(_card_text(card))
        if all(any(abs(v - p) <= tol for v, tol, _ in shown) for p in (max(pcts), min(pcts))):
            card["attributes_involved"] = [rates[0]["group_column"], rates[0]["outcome_column"]]
            card["chart_id"] = "chart_rate_1"
            return [card] + [c for c in cards if c is not card]
    return [_rate_card(rates[0])] + cards


def _enforce_grounding(parsed: dict, user_prompt: str, eda_summary: dict) -> dict:
    """
    Check every number the LLM wrote against the statistics it was given. If any is
    unknown, ask once for a correction; remove insights that still contain one.
    Counts go to eda_summary["grounding"] so the effect of this step can be measured.
    """
    def problems(p):
        texts = [_card_text(c) for c in p.get("insights", [])] + [str(p.get("executive_summary", ""))]
        return [find_ungrounded(t, user_prompt) for t in texts], sum(len(extract_numbers(t)) for t in texts)

    bad, total = problems(parsed)
    first_bad = [n for b in bad for n in b]
    coded = eda_summary.get("coded_columns", [])
    def misread(p):
        return [w for c in p.get("insights", []) + [p.get("executive_summary", "")] for w in _misread_codes(_card_text(c), coded)]
    unclear = misread(parsed)
    report = {"numbers_checked": total, "ungrounded_in_first_draft": first_bad,
              "corrected": False, "insights_removed": 0, "unclear_codes": unclear}

    if first_bad or unclear:
        request = ""
        if first_bad:
            request += (f"These numbers do not appear in the statistics above: {', '.join(first_bad)}. Replace each one with "
                        "an exact number from the statistics, or describe it in words. ")
        if unclear:
            request += (f"These phrases are unclear because the column is a number code: {', '.join(unclear)}. Name the exact "
                        "values instead, with the figures given for them. ")
        try:
            fixed = json.loads(call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=(f"{user_prompt}\n\nYOUR PREVIOUS ANSWER:\n{json.dumps(parsed, ensure_ascii=False)}\n\n"
                             f"{request}Return the full JSON again. Change nothing else."),
                temperature=0.0, expect_json=True))
            if fixed.get("insights"):
                new_bad, _ = problems(fixed)
                if (sum(map(len, new_bad)) <= len(first_bad)
                        and sum(map(len, new_bad)) + len(misread(fixed)) < len(first_bad) + len(unclear)):
                    parsed, bad = fixed, new_bad
                    report["corrected"] = True
        except Exception as e:
            print(f"[Insight Agent] Correction request failed ({e}).")

    cards = parsed.get("insights", [])
    kept = [c for c, b in zip(cards, bad) if not b]
    report["insights_removed"] = len(cards) - len(kept)
    parsed = {**parsed, "insights": kept}
    if bad[-1]:
        parsed.pop("executive_summary", None)
    eda_summary["grounding"] = report
    return parsed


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
        parsed = _enforce_grounding(json.loads(raw_response), user_prompt, eda_summary)

        if "executive_summary" in parsed:
            eda_summary["executive_summary"] = parsed["executive_summary"]

        raw_insights = parsed.get("insights", [])
        if not raw_insights:
            raise ValueError("Agent returned empty insights list")

        charts = eda_summary.get("visualizations", [])
        formatted = []
        for idx, item in enumerate(raw_insights):
            if isinstance(item, dict):
                hl = item.get("headline") or item.get("title", f"Strategic Finding #{idx + 1}")
                hl = _clean_headline(hl)
                card = {
                    "topic": item.get("topic") or "Strategic Finding",
                    "headline": hl,
                    "narrative": item.get("narrative") or item.get("what_was_found") or item.get("explanation", ""),
                    "takeaway": item.get("takeaway") or item.get("recommendation") or item.get("action", ""),
                    "chart_id": item.get("chart_id"),
                }
                card["chart_id"] = _match_best_chart_id(card, charts)
                formatted.append(card)
            else:
                card = {
                    "topic": "Strategic Finding",
                    "headline": _clean_headline(str(item)[:70]),
                    "narrative": str(item),
                    "takeaway": "Review these computed statistics for planning.",
                    "chart_id": None,
                }
                card["chart_id"] = _match_best_chart_id(card, charts)
                formatted.append(card)

        return _ensure_top_rate(formatted, eda_summary)
    except Exception as e:
        print(f"[Insight Agent] LLM call failed ({e}) — constructing dynamic fallback from computed statistics.")
        return _ensure_top_rate(_build_dynamic_fallback(eda_summary), eda_summary)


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
    charts = eda_summary.get("visualizations", [])

    # 0. Temporal / Monthly trend finding (when time/date columns exist)
    ts = eda_summary.get("time_series_analysis", {})
    if ts and ts.get("labels"):
        agg_word = "total" if ts.get("agg") == "sum" else "average"
        findings.append({
            "topic": "Temporal Performance",
            "headline": f"{ts['measure_col']} Peaks in {ts['peak_period']} ({ts['peak_value']:,.2f}) vs. Low in {ts['low_period']}",
            "narrative": (
                f"Across {len(ts['labels'])} {ts['granularity']} periods tracked via '{ts['time_col']}', "
                f"{agg_word} {ts['measure_col']} reached its highest point in '{ts['peak_period']}' ({ts['peak_value']:,.2f}) "
                f"and dipped to its lowest level in '{ts['low_period']}' ({ts['low_value']:,.2f}), "
                f"reflecting a {ts['overall_change_pct']:+.1f}% net shift over the observed timeframe."
            ),
            "takeaway": f"Investigate the drivers behind '{ts['peak_period']}' performance to replicate peak conditions and mitigate '{ts['low_period']}' slowdowns.",
            "chart_id": _match_best_chart_id({"topic": "Temporal Performance", "headline": ts["measure_col"], "narrative": ts["time_col"]}, charts),
        })

    # 1. Segment structure finding
    cohort_comp = eda_summary.get("cohort_competition", {})
    if cohort_comp:
        primary_col = list(cohort_comp.keys())[0]
        leaders = cohort_comp.get(primary_col, {}).get("top_leaders", [])
        if len(leaders) >= 2:
            l1, l2 = leaders[0], leaders[1]
            findings.append({
                "topic": "Segment Positioning",
                "headline": f"{l1['name']} Leads {primary_col} Share ({l1['share_pct']}%) Ahead of {l2['name']} ({l2['share_pct']}%)",
                "narrative": (
                    f"Across {eda_summary.get('n_rows', 0)} records, '{l1['name']}' holds the largest footprint with "
                    f"{l1['count']} entries ({l1['share_pct']}% share), followed by '{l2['name']}' with "
                    f"{l2['count']} entries ({l2['share_pct']}% share)."
                ),
                "takeaway": f"Benchmark segment KPIs against '{l1['name']}' and '{l2['name']}' when prioritizing resource allocation.",
                "chart_id": _match_best_chart_id({"topic": "Segment Positioning", "headline": primary_col, "narrative": l1["name"]}, charts),
            })

    # 2. Group disparity finding
    group_insights = eda_summary.get("group_by_insights", [])
    if group_insights:
        top_g = group_insights[0]
        findings.append({
            "topic": "Segment Disparity",
            "headline": f"{top_g['best_category']} Has the Highest Average {top_g['numeric_column']}, {top_g['worst_category']} the Lowest",
            "narrative": (
                f"When grouped by '{top_g['categorical_column']}', '{top_g['best_category']}' achieves the highest average "
                f"{top_g['numeric_column']} at {top_g['best_mean']}, compared to '{top_g['worst_category']}' at {top_g['worst_mean']}. "
                f"The overall mean is {top_g['overall_mean']}."
            ),
            "takeaway": f"Examine what differentiates '{top_g['best_category']}' from '{top_g['worst_category']}' to close underperforming gaps.",
            "chart_id": _match_best_chart_id({"topic": "Segment Disparity", "headline": top_g["categorical_column"], "narrative": top_g["numeric_column"]}, charts),
        })

    # 3. Correlation / Target driver finding
    strong_target = eda_summary.get("target_correlations_strongest", [])
    top_pairs = eda_summary.get("correlations", {}).get("top_pairs", [])
    if strong_target and len(strong_target) >= 2:
        t_col = eda_summary.get("target_column", "target")
        if eda_summary.get("target_positive_class"):
            t_col = f"{t_col} = {eda_summary['target_positive_class']}"
        f1, r1 = strong_target[0]
        f2, r2 = strong_target[1]
        findings.append({
            "topic": "Predictive Drivers",
            "headline": f"{f1} (r={r1}) and {f2} (r={r2}) Are Most Associated With {t_col}",
            "narrative": (
                f"Correlation analysis identifies '{f1}' (r = {r1}) and '{f2}' (r = {r2}) as the strongest numeric indicators "
                f"associated with '{t_col}', showing clear directional coupling across the dataset."
            ),
            "takeaway": f"Prioritize monitoring '{f1}' and '{f2}' in predictive feature pipelines and operational dashboards.",
            "chart_id": _match_best_chart_id({"topic": "Predictive Drivers", "headline": f1, "narrative": f"{t_col} {f2}"}, charts),
        })
    elif top_pairs:
        a, b, r_val = top_pairs[0]
        findings.append({
            "topic": "Feature Relationships",
            "headline": f"Strong Coupling Observed Between {a} and {b} (r={r_val})",
            "narrative": (
                f"Numeric correlation analysis shows '{a}' and '{b}' move closely together with a Pearson correlation of {r_val}, "
                f"indicating shared underlying variance across {eda_summary.get('n_rows', 0)} records."
            ),
            "takeaway": f"Check for multicollinearity between '{a}' and '{b}' when building linear or distance-based models.",
            "chart_id": _match_best_chart_id({"topic": "Feature Relationships", "headline": f"{a} {b}", "narrative": "correlation"}, charts),
        })

    # 4. Distribution asymmetry finding
    highlights = eda_summary.get("numeric_highlights", {})
    for col, info in highlights.items():
        if (info.get("mean_median_gap_pct") or 0) > 15:
            col_mean = info.get("mean", eda_summary.get("descriptive_stats", {}).get(col, {}).get("mean", info.get("median", "N/A")))
            findings.append({
                "topic": "Distribution Structure",
                "headline": f"{'High' if info['mean'] > info['median'] else 'Low'} Values Pull Average {col} {info.get('mean_median_gap_pct')}% Away From Median",
                "narrative": (
                    f"The median for '{col}' sits at {info.get('median', 'N/A')} while the mean reaches {col_mean}. "
                    f"Extreme values shift the average by {info.get('mean_median_gap_pct')}%, whereas the core 50% of records fall between {info.get('q25', 'N/A')} and {info.get('q75', 'N/A')}."
                ),
                "takeaway": f"Use median and IQR ({info.get('q25', 'N/A')}–{info.get('q75', 'N/A')}) rather than raw averages when setting typical benchmarks for '{col}'.",
                "chart_id": _match_best_chart_id({"topic": "Distribution Structure", "headline": col, "narrative": "median distribution"}, charts),
            })
            break

    # 5. Data hygiene finding
    missing = eda_summary.get("missing_summary", {})
    if missing:
        top_miss = max(missing.items(), key=lambda x: x[1]["pct"])
        if top_miss[1]["pct"] >= 5:
            findings.append({
                "topic": "Data Integrity Risk",
                "headline": f"Attribute '{top_miss[0]}' Missing in {top_miss[1]['pct']}% of Records",
                "narrative": (
                    f"{top_miss[1]['count']} out of {eda_summary.get('n_rows', 0)} records lack values for '{top_miss[0]}'. "
                    f"This creates a substantial data gap that can affect downstream analytics or predictive modeling."
                ),
                "takeaway": f"Audit data collection for '{top_miss[0]}' to improve completeness and reduce imputation reliance.",
                "chart_id": None,
            })

    if not findings:
        findings.append({
            "topic": "Executive Overview",
            "headline": f"Comprehensive Profiling Completed Across {eda_summary.get('n_rows', 0)} Records",
            "narrative": (
                f"Successfully analyzed {len(eda_summary.get('numeric_columns', []))} numeric and "
                f"{len(eda_summary.get('categorical_columns', []))} categorical attributes with zero critical execution errors."
            ),
            "takeaway": "Inspect the Visualizations tab or ask the grounded analyst chat for deeper attribute breakdowns.",
            "chart_id": charts[0]["id"] if charts else None,
        })

    eda_summary["executive_summary"] = (
        f"Automated analysis completed on {eda_summary.get('n_rows', 0)} records across "
        f"{len(eda_summary.get('numeric_columns', []))} numeric and "
        f"{len(eda_summary.get('categorical_columns', []))} categorical variables."
    )
    return findings


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from core.ingestion import load_dataset, profile_dataset
    from core.cleaning import generate_fixed_rule_plan, execute_cleaning_plan
    from core.eda import compute_eda_summary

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
