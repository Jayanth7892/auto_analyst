"""
EDA module — PLAIN CODE.

Computes the actual statistics. The Insight Agent (added later) will take
this OUTPUT and turn it into natural-language insight sentences — this
module's job stops at computing numbers, not explaining them.
"""

import math

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

from core.column_utils import (
    date_columns, is_calendar, is_coded, is_identifier, name_words, parse_dates, positive_class,
    value_text, yes_no_value,
)


def _json_safe(obj):
    """NaN and infinity are not valid JSON and would break the browser; send null instead."""
    if isinstance(obj, dict):
        return {(k if isinstance(k, str) else str(k)): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _compute_outcome_rates(df: pd.DataFrame, group_cols: list, target_col: str | None) -> list[dict]:
    """
    How often a yes/no result happens in each group: 74.2% of women survived, 18.9% of men.
    Keeps only gaps of 10+ points that are very unlikely to be chance; strongest link first.
    """
    outcomes = {}
    for col in df.columns:
        value = yes_no_value(df[col])
        if value is None and col == target_col and df[col].nunique() == 2:
            value = positive_class(df[col]) if not pd.api.types.is_numeric_dtype(df[col]) else df[col].max()
        if value is not None:
            outcomes[col] = value

    found = []
    for outcome, value in outcomes.items():
        for col in group_cols:
            # Two yes/no columns would give the same link twice; the target is the one worth explaining
            if col == outcome or (col in outcomes and (col == target_col or
                                  (outcome != target_col and str(col) < str(outcome)))):
                continue
            rows = df[[col, outcome]].dropna()
            if not 2 <= rows[col].nunique() <= 60:
                continue
            hit = (rows[outcome] == value).astype(int)
            table = hit.groupby(rows[col]).agg(["sum", "count"])
            table = table[table["count"] >= max(10, len(rows) * 0.02)]
            if len(table) < 2 or table["sum"].sum() in (0, table["count"].sum()):
                continue
            rate = table["sum"] / table["count"]
            if rate.max() - rate.min() < 0.10:
                continue
            chi2, p, _, _ = chi2_contingency(np.column_stack([table["sum"], table["count"] - table["sum"]]))
            if p > 0.001:
                continue
            groups = [{"value": value_text(k), "pct": round(float(rate[k]) * 100, 1),
                       "count": int(table.loc[k, "sum"]), "size": int(table.loc[k, "count"])} for k in table.index]
            if not pd.api.types.is_numeric_dtype(rows[col]):
                groups.sort(key=lambda g: -g["pct"])
            found.append({
                "group_column": str(col), "outcome_column": str(outcome), "outcome_value": value_text(value),
                "overall_pct": round(float((df[outcome].dropna() == value).mean()) * 100, 1), "groups": groups,
                "strength": round(math.sqrt(chi2 / table["count"].sum()), 3),
            })
    found.sort(key=lambda f: (f["outcome_column"] != str(target_col), -f["strength"]))
    return found[:10]


def compute_eda_summary(df: pd.DataFrame, target_col: str | None = None,
                        raw_missing: dict | None = None) -> dict:
    """
    raw_missing: missing values per column as they were before cleaning filled them
    (cleaning log "missing_before"). Without it only still-missing values are known.
    """
    id_cols = [c for c in df.columns if c != target_col and is_identifier(c, df[c])]
    date_cols = date_columns(df)
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in id_cols]
    context_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    categorical_cols = [c for c in context_cols if c not in id_cols and c not in date_cols]
    calendar_cols = [c for c in numeric_cols if is_calendar(c, df[c])]
    # A 0/1 column is a yes/no answer, not an amount: group by it, never average or "skew" it.
    binary_cols = [c for c in numeric_cols if df[c].nunique() == 2]
    measure_cols = [c for c in numeric_cols if c not in calendar_cols and c not in binary_cols]
    # Few-valued codes (class 1/2/3) are compared value by value: which end is "high" is not known.
    coded_cols = [c for c in measure_cols if is_coded(df[c]) and c != target_col]
    group_cols = categorical_cols + binary_cols + coded_cols

    summary = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "identifier_columns": id_cols,
        "coded_columns": coded_cols,
        "outcome_rates": _compute_outcome_rates(df, group_cols, target_col),
        "date_columns": date_cols,
        "descriptive_stats": {},
        "correlations": {},
        "categorical_distributions": {},
        "target_distribution": None,
        "target_correlations_strongest": [],
        "target_correlations_weakest": [],
        "skewness": {},
        "outlier_details": {},
        "missing_summary": {},
        "low_variance_columns": [],
        # ─── NEW: Domain-agnostic data-driven insights ───
        "top_bottom_values": {},
        "group_by_insights": [],
        "value_concentration": {},
        "numeric_highlights": {},
        "cohort_competition": {},
        "dominant_feature_bundles": [],
        # ─── NEW: Temporal trends, category breakdowns & Chart.js visualization specs ───
        "time_series_analysis": {},
        "category_breakdowns": [],
        "visualizations": [],
    }

    # Descriptive stats for numeric columns
    if numeric_cols:
        desc = df[numeric_cols].describe().to_dict()
        summary["descriptive_stats"] = {
            col: {k: round(v, 3) for k, v in stats.items()}
            for col, stats in desc.items()
        }

    # Low variance columns (coefficient of variation < 10%)
    for col in measure_cols:
        try:
            mean_val = abs(float(df[col].mean()))
            std_val = float(df[col].std())
            if mean_val > 0:
                cv = std_val / mean_val
                if cv < 0.10:
                    summary["low_variance_columns"].append({
                        "column": col,
                        "mean": round(float(df[col].mean()), 3),
                        "std": round(std_val, 3),
                        "cv_pct": round(cv * 100, 2),
                    })
        except Exception:
            pass

    # Skewness for numeric columns (reveals distribution shape)
    for col in measure_cols:
        try:
            skew_val = float(df[col].skew())
            if abs(skew_val) > 0.5:
                summary["skewness"][col] = round(skew_val, 3)
        except Exception:
            pass

    # Outlier details per numeric column (values beyond 3 standard deviations)
    for col in measure_cols:
        try:
            mean_val = float(df[col].mean())
            std_val = float(df[col].std())
            if std_val > 0:
                lower_bound = round(mean_val - 3 * std_val, 3)
                upper_bound = round(mean_val + 3 * std_val, 3)
                outlier_mask = (df[col] - mean_val).abs() > 3 * std_val
                n_outliers = int(outlier_mask.sum())
                if n_outliers > 0:
                    outlier_vals = df.loc[outlier_mask, col]
                    summary["outlier_details"][col] = {
                        "count": n_outliers,
                        "normal_range": [lower_bound, upper_bound],
                        "outlier_min": round(float(outlier_vals.min()), 3),
                        "outlier_max": round(float(outlier_vals.max()), 3),
                    }
        except Exception:
            pass

    # Missing value summary
    if raw_missing:
        summary["missing_summary"] = {str(c): dict(v) for c, v in raw_missing.items()}
    missing = df.isnull().sum()
    for col in df.columns:
        if missing[col] > 0 and col not in summary["missing_summary"]:
            summary["missing_summary"][col] = {
                "count": int(missing[col]),
                "pct": round(float(missing[col]) / len(df) * 100, 2),
            }

    # Correlation matrix (top correlated pairs, excluding self-correlation)
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True)
        pairs = []
        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1:]:
                val = corr_matrix.loc[col_a, col_b]
                if pd.notnull(val):
                    pairs.append((col_a, col_b, round(float(val), 3)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        summary["correlations"]["top_pairs"] = pairs[:10]

    # Categorical distributions
    for col in categorical_cols:
        top_values = df[col].value_counts(normalize=True).head(5)
        summary["categorical_distributions"][col] = {
            k: round(float(v) * 100, 2) for k, v in top_values.items()
        }

    # ═══════════════════════════════════════════════════════════
    # NEW: Top/Bottom values per numeric column (data-driven)
    # "Highest sales = $450K", "Lowest price = $12" etc.
    # ═══════════════════════════════════════════════════════════
    for col in numeric_cols:
        try:
            max_idx = df[col].idxmax()
            min_idx = df[col].idxmin()
            max_val = round(float(df[col].max()), 3)
            min_val = round(float(df[col].min()), 3)
            mean_val = round(float(df[col].mean()), 3)
            total_val = round(float(df[col].sum()), 3)

            entry = {
                "max": max_val,
                "min": min_val,
                "mean": mean_val,
                "total": total_val,
                "range": round(max_val - min_val, 3),
                "max_context": {},
                "min_context": {},
            }

            # Add context: what other columns look like at the max/min row
            for cat_col in context_cols[:5]:
                try:
                    entry["max_context"][cat_col] = str(df.loc[max_idx, cat_col])
                    entry["min_context"][cat_col] = str(df.loc[min_idx, cat_col])
                except Exception:
                    pass

            summary["top_bottom_values"][col] = entry
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════
    # Domain-agnostic group-by benchmarks — for each categorical attribute,
    # aggregate numeric metrics to find best/worst cohorts
    # e.g., "Company A has highest average Price ($X) vs Company B ($Y)"
    # Works dynamically for ANY dataset (medical, housing, retail, tech)
    # ═══════════════════════════════════════════════════════════
    group_insights = []
    for cat_col in group_cols:
        try:
            n_unique = df[cat_col].nunique()
            # Allow attributes with 2 to 60 unique categories (e.g. brands, states, diagnoses, types)
            if n_unique < 2 or n_unique > 60:
                continue

            # Focus on top 20 most frequent categories to prevent single 1-row outliers from distorting benchmarks
            top_cats = df[cat_col].value_counts().head(20).index
            df_sub = df[df[cat_col].isin(top_cats)]

            for num_col in measure_cols[:12]:
                if num_col == cat_col or (num_col in coded_cols and cat_col in coded_cols):
                    continue
                try:
                    grouped = df_sub.groupby(cat_col)[num_col].agg(["mean", "sum", "count"])
                    # Filter out small-sample noise: category must have >= 5 records or >= 2% of data
                    min_sample = max(5, int(len(df_sub) * 0.02))
                    grouped = grouped[grouped["count"] >= min_sample]
                    if len(grouped) < 2:
                        continue

                    best_idx = grouped["mean"].idxmax()
                    worst_idx = grouped["mean"].idxmin()
                    best_mean = round(float(grouped.loc[best_idx, "mean"]), 3)
                    worst_mean = round(float(grouped.loc[worst_idx, "mean"]), 3)
                    overall_mean = round(float(df[num_col].mean()), 3)

                    # "A is X% higher than B" only has one normal meaning: relative to B.
                    diff_pct = round((best_mean - worst_mean) / worst_mean * 100, 1) if worst_mean > 0 else None
                    std = float(df[num_col].std())
                    effect = (best_mean - worst_mean) / std if std > 0 else 0.0

                    if effect > 0.2 and (diff_pct is None or diff_pct > 10):
                        best_sum = round(float(grouped.loc[best_idx, "sum"]), 3)
                        best_count = int(grouped.loc[best_idx, "count"])

                        group_insights.append({
                            "categorical_column": cat_col,
                            "numeric_column": num_col,
                            "best_category": f"{cat_col} {value_text(best_idx)}" if cat_col in coded_cols else str(best_idx),
                            "best_mean": best_mean,
                            "best_sum": best_sum,
                            "best_count": best_count,
                            "worst_category": f"{cat_col} {value_text(worst_idx)}" if cat_col in coded_cols else str(worst_idx),
                            "worst_mean": worst_mean,
                            "difference_pct": diff_pct,
                            "ratio": round(best_mean / worst_mean, 1) if worst_mean > 0 else None,
                            "effect_size": round(effect, 2),
                            "overall_mean": overall_mean,
                            "n_groups": int(len(grouped)),
                        })
                except Exception:
                    pass
        except Exception:
            pass

    # Largest gap relative to normal variation first (a raw % favours near-zero averages)
    group_insights.sort(key=lambda x: x["effect_size"], reverse=True)
    summary["group_by_insights"] = group_insights[:15]

    # ═══════════════════════════════════════════════════════════
    # Cohort Competition & Market Structure (Head-to-Head Dynamics)
    # Identifies the primary categorical pillar (e.g. Brand, Category, Department)
    # and profiles the top leaders' volume share and average metrics
    # ═══════════════════════════════════════════════════════════
    for cat_col in categorical_cols:
        try:
            vc = df[cat_col].value_counts()
            if 3 <= len(vc) <= 100:
                # Top entities representing volume
                top_entities = []
                # Pick up to 3 most important numeric columns (e.g. price, performance, ratings)
                benchmark_num_cols = measure_cols[:3]

                for entity_name, count in vc.head(6).items():
                    pct = round(count / len(df) * 100, 1)
                    entity_df = df[df[cat_col] == entity_name]
                    metric_averages = {}
                    for nc in benchmark_num_cols:
                        m_val = entity_df[nc].dropna()
                        if len(m_val) > 0:
                            metric_averages[nc] = round(float(m_val.mean()), 1)

                    top_entities.append({
                        "name": str(entity_name),
                        "count": int(count),
                        "share_pct": pct,
                        "metric_averages": metric_averages,
                    })

                if top_entities:
                    summary["cohort_competition"][cat_col] = {
                        "column": cat_col,
                        "total_unique_cohorts": int(len(vc)),
                        "top_leaders": top_entities,
                    }
                break  # Primary categorical column captured
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════
    # Multi-Attribute Feature Bundles & "Winning Combinations"
    # Discovers co-occurring feature standards (e.g. 5000 mAh + 8GB RAM)
    # ═══════════════════════════════════════════════════════════
    try:
        # Find numeric columns with frequent standard values
        candidate_cols = []
        for col in measure_cols[:10]:
            if {"price", "cost"} & set(name_words(col)):
                continue
            vc_num = df[col].dropna().value_counts()
            if len(vc_num) > 1 and (vc_num.iloc[0] / len(df)) >= 0.15:
                candidate_cols.append(col)

        if len(candidate_cols) >= 2:
            c1, c2 = candidate_cols[0], candidate_cols[1]
            combo_counts = df.groupby([c1, c2]).size().sort_values(ascending=False)
            if not combo_counts.empty:
                top_combo = combo_counts.index[0]
                combo_freq = int(combo_counts.iloc[0])
                combo_pct = round(combo_freq / len(df) * 100, 1)
                if combo_pct >= 10.0:
                    summary["dominant_feature_bundles"].append({
                        "feature_1": c1,
                        "value_1": str(top_combo[0]),
                        "feature_2": c2,
                        "value_2": str(top_combo[1]),
                        "frequency": combo_freq,
                        "share_pct": combo_pct,
                    })
    except Exception:
        pass

    # ═══════════════════════════════════════════════════════════
    # NEW: Value concentration — which category dominates
    # "Product A = 60% of all records" (requires >= 35% concentration)
    # ═══════════════════════════════════════════════════════════
    for cat_col in categorical_cols:
        try:
            vc = df[cat_col].value_counts()
            if len(vc) < 2:
                continue
            top_val = str(vc.index[0])
            top_count = int(vc.iloc[0])
            top_pct = round(top_count / len(df) * 100, 1)
            bottom_val = str(vc.index[-1])
            bottom_count = int(vc.iloc[-1])
            bottom_pct = round(bottom_count / len(df) * 100, 1)

            # Only flag dominance if top value accounts for >= 35% of all records!
            if top_pct >= 35.0:
                summary["value_concentration"][cat_col] = {
                    "dominant_value": top_val,
                    "dominant_count": top_count,
                    "dominant_pct": top_pct,
                    "rarest_value": bottom_val,
                    "rarest_count": bottom_count,
                    "rarest_pct": bottom_pct,
                    "total_unique": int(df[cat_col].nunique()),
                }
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════
    # NEW: Numeric highlights — interesting facts per column
    # "80% of values fall between X and Y", "median is far from mean"
    # ═══════════════════════════════════════════════════════════
    for col in measure_cols:
        try:
            vals = df[col].dropna()
            if len(vals) < 5:
                continue
            q25 = round(float(vals.quantile(0.25)), 3)
            q75 = round(float(vals.quantile(0.75)), 3)
            median_val = round(float(vals.median()), 3)
            mean_val = round(float(vals.mean()), 3)
            std_val = round(float(vals.std()), 3)

            entry = {
                "median": median_val,
                "mean": mean_val,
                "std": std_val,
                "q25": q25,
                "q75": q75,
                "iqr": round(q75 - q25, 3),
            }

            # Mean-median gap indicates skewness in practical terms
            if mean_val != 0:
                gap_pct = round(abs(mean_val - median_val) / abs(mean_val) * 100, 1)
                if gap_pct > 15:
                    entry["mean_median_gap_pct"] = gap_pct
                    entry["interpretation"] = (
                        "mean is much higher than median — a few very high values pull the average up"
                        if mean_val > median_val else
                        "mean is much lower than median — a few very low values pull the average down"
                    )

            # What % of data falls in the middle 50%
            in_iqr = ((vals >= q25) & (vals <= q75)).sum()
            entry["pct_in_middle_50"] = round(float(in_iqr) / len(vals) * 100, 1)

            summary["numeric_highlights"][col] = entry
        except Exception:
            pass

    # Target-specific info and target-feature correlations
    if target_col and target_col in df.columns:
        if target_col in categorical_cols or df[target_col].nunique() <= 15:
            dist = df[target_col].value_counts(normalize=True)
            summary["target_distribution"] = {
                str(k): round(float(v) * 100, 2) for k, v in dist.items()
            }
        else:
            summary["target_distribution"] = {
                "type": "continuous",
                "mean": round(float(df[target_col].mean()), 3),
                "std": round(float(df[target_col].std()), 3),
                "min": round(float(df[target_col].min()), 3),
                "max": round(float(df[target_col].max()), 3),
            }

        # Strongest AND weakest target correlations
        target_series = df[target_col]
        if not pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() == 2:
            # State which class counts as 1; otherwise the sign depends on row order.
            pos = positive_class(target_series)
            summary["target_positive_class"] = str(pos)
            target_series = (target_series == pos).astype(float).where(target_series.notna())
        elif pd.api.types.is_bool_dtype(target_series):
            summary["target_positive_class"] = "True"
            target_series = target_series.astype(float)
        elif target_series.nunique() == 2:
            summary["target_positive_class"] = f"{target_series.max():g}"

        if pd.api.types.is_numeric_dtype(target_series):
            feature_cols = [c for c in numeric_cols if c != target_col and df[c].nunique() > 1]
            if feature_cols:
                target_corrs = df[feature_cols].corrwith(target_series).dropna()

                # Top strongest
                sorted_strong = target_corrs.abs().sort_values(ascending=False)
                summary["target_correlations_strongest"] = [
                    (col, round(float(target_corrs[col]), 3))
                    for col in sorted_strong.index[:10]
                ]

                # Top weakest (least important)
                sorted_weak = target_corrs.abs().sort_values(ascending=True)
                summary["target_correlations_weakest"] = [
                    (col, round(float(target_corrs[col]), 3))
                    for col in sorted_weak.index[:8]
                ]

    # ─── Temporal / Monthly Trends, Category Breakdowns & Visualizations ───
    ts_analysis = _compute_time_series_trends(df, numeric_cols, target_col=target_col)
    if ts_analysis:
        summary["time_series_analysis"] = ts_analysis

    cat_breakdowns = _compute_category_breakdowns(df, categorical_cols, numeric_cols, target_col=target_col)
    if cat_breakdowns:
        summary["category_breakdowns"] = cat_breakdowns

    summary["visualizations"] = generate_visualizations(df, summary, target_col=target_col)

    return _json_safe(summary)


def _detect_primary_measure(df: pd.DataFrame, numeric_cols: list[str], target_col: str | None = None) -> str | None:
    """Pick the most informative numeric KPI column for charts and breakdowns."""
    if target_col and target_col in numeric_cols:
        try:
            if df[target_col].nunique() > 10:
                return target_col
        except Exception:
            pass

    kpi_keywords = [
        "sales", "revenue", "profit", "amount", "price", "total",
        "income", "cost", "value", "units", "qty", "quantity",
        "salary", "score", "spend", "budget", "margin", "area",
    ]
    valid_nums = [c for c in numeric_cols
                  if c != target_col and not is_calendar(c, df[c]) and df[c].nunique() > 2]
    for kw in kpi_keywords:
        for col in valid_nums:
            if kw in name_words(col):
                return col

    if valid_nums:
        # Pick highest-variance column by standard deviation / non-trivial range
        best_col = valid_nums[0]
        best_nunique = -1
        for col in valid_nums[:12]:
            try:
                nu = int(df[col].nunique())
                if nu > best_nunique:
                    best_nunique = nu
                    best_col = col
            except Exception:
                pass
        return best_col
    return target_col if target_col in numeric_cols else None


def _is_additive_metric(col_name: str) -> bool:
    words = set(name_words(col_name))
    if words & {"avg", "average", "mean", "per", "rate", "ratio", "pct", "percent", "unit", "price"}:
        return False      # adding up unit prices or rates has no meaning
    return bool(words & {
        "sales", "revenue", "profit", "amount", "total", "units",
        "qty", "quantity", "count", "orders", "spend", "volume", "cost",
    })


def _compute_time_series_trends(df: pd.DataFrame, numeric_cols: list[str], target_col: str | None = None) -> dict:
    """
    Detect date/time/month/year columns and compute chronological monthly (or yearly)
    aggregations — essential for sales, retail, finance, and operations datasets.
    """
    measure_col = _detect_primary_measure(df, numeric_cols, target_col=target_col)
    agg_mode = "sum" if (measure_col and _is_additive_metric(measure_col)) else "mean"

    # 1. Look for full date/datetime columns first
    for col in date_columns(df):
        try:
            parsed = parse_dates(df[col])
            valid_ratio = float(parsed.notnull().mean())
            if valid_ratio < 0.70 or parsed.nunique() < 3:
                continue

            temp = pd.DataFrame({"_dt": parsed})
            if measure_col and measure_col in df.columns:
                temp["_val"] = pd.to_numeric(df[measure_col], errors="coerce")
                temp = temp.dropna(subset=["_dt", "_val"])
            else:
                temp["_val"] = 1
                temp = temp.dropna(subset=["_dt"])
                measure_col = "Record Count"
                agg_mode = "sum"

            if temp.empty:
                continue

            # Determine best granularity: Monthly if spans >= 2 distinct months, else daily
            months = temp["_dt"].dt.to_period("M")
            n_months = months.nunique()
            if 2 <= n_months <= 48:
                temp["_period"] = months.astype(str)
                granularity = "month"
            elif n_months > 48:
                # Aggregate by Year if > 48 months to keep chart readable
                temp["_period"] = temp["_dt"].dt.year.astype(str)
                granularity = "year"
            else:
                temp["_period"] = temp["_dt"].dt.strftime("%Y-%m-%d")
                granularity = "day"

            grouped = temp.groupby("_period")["_val"].agg(agg_mode).sort_index()
            if len(grouped) < 2:
                continue

            # Keep up to last 24 periods for clean visual charts
            if len(grouped) > 24:
                grouped = grouped.tail(24)

            labels = [str(k) for k in grouped.index]
            values = [round(float(v), 2) for v in grouped.values]
            peak_idx = int(np.argmax(values))
            low_idx = int(np.argmin(values))
            first_v, last_v = values[0], values[-1]
            change_pct = round(((last_v - first_v) / abs(first_v)) * 100, 1) if first_v != 0 else 0.0

            return {
                "time_col": str(col),
                "granularity": granularity,
                "measure_col": str(measure_col),
                "agg": agg_mode,
                "labels": labels,
                "values": values,
                "peak_period": labels[peak_idx],
                "peak_value": values[peak_idx],
                "low_period": labels[low_idx],
                "low_value": values[low_idx],
                "overall_change_pct": change_pct,
                "total_sum": round(float(temp["_val"].sum()), 2),
            }
        except Exception:
            continue

    # 2. Fallback: Explicit Month or Year columns (e.g. "Month" = Jan..Dec or 1..12)
    month_order = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
        "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    for col in df.columns:
        words = name_words(col)
        is_month = "month" in words and (not pd.api.types.is_numeric_dtype(df[col]) or is_calendar(col, df[col]))
        is_year = not is_month and pd.api.types.is_numeric_dtype(df[col]) and is_calendar(col, df[col]) and "day" not in words
        if is_month or is_year:
            try:
                ser = df[col].dropna()
                if ser.nunique() < 2 or ser.nunique() > 36:
                    continue
                val_series = pd.to_numeric(df[measure_col], errors="coerce") if measure_col else pd.Series(1, index=df.index)
                m_col = measure_col or "Record Count"
                m_agg = agg_mode if measure_col else "sum"

                temp = pd.DataFrame({"_t": df[col], "_val": val_series}).dropna()
                grouped = temp.groupby("_t")["_val"].agg(m_agg)
                if is_month:
                    ordered_idx = sorted(
                        grouped.index,
                        key=lambda x: month_order.get(str(x).strip().lower(), int(x) if str(x).isdigit() else 99),
                    )
                    grouped = grouped.reindex(ordered_idx).dropna()
                    granularity = "month"
                else:
                    grouped = grouped.sort_index()
                    granularity = "year"

                labels = [str(k) for k in grouped.index]
                values = [round(float(v), 2) for v in grouped.values]
                if len(labels) < 2:
                    continue
                peak_idx = int(np.argmax(values))
                low_idx = int(np.argmin(values))
                first_v, last_v = values[0], values[-1]
                change_pct = round(((last_v - first_v) / abs(first_v)) * 100, 1) if first_v != 0 else 0.0
                return {
                    "time_col": str(col),
                    "granularity": granularity,
                    "measure_col": str(m_col),
                    "agg": m_agg,
                    "labels": labels,
                    "values": values,
                    "peak_period": labels[peak_idx],
                    "peak_value": values[peak_idx],
                    "low_period": labels[low_idx],
                    "low_value": values[low_idx],
                    "overall_change_pct": change_pct,
                    "total_sum": round(float(temp["_val"].sum()), 2),
                }
            except Exception:
                continue
    return {}


def _compute_category_breakdowns(
    df: pd.DataFrame, categorical_cols: list[str], numeric_cols: list[str], target_col: str | None = None
) -> list[dict]:
    """Compute top category counts and metric totals/averages for categorical dimensions."""
    measure_col = _detect_primary_measure(df, numeric_cols, target_col=target_col)
    agg_mode = "sum" if (measure_col and _is_additive_metric(measure_col)) else "mean"
    breakdowns = []

    for cat_col in categorical_cols:
        if cat_col == target_col:
            continue
        try:
            nunique = int(df[cat_col].nunique())
            if nunique < 2 or nunique > 25:
                continue

            vc = df[cat_col].value_counts().head(8)
            labels = [str(k) for k in vc.index]
            counts = [int(v) for v in vc.values]
            entry = {
                "column": str(cat_col),
                "unique_count": nunique,
                "labels": labels,
                "counts": counts,
                "measure_col": str(measure_col) if measure_col else None,
                "agg": agg_mode,
                "measure_labels": [],
                "measure_values": [],
            }

            if measure_col and measure_col in df.columns:
                grp = df.groupby(cat_col)[measure_col].agg(agg_mode).dropna().sort_values(ascending=False).head(8)
                entry["measure_labels"] = [str(k) for k in grp.index]
                entry["measure_values"] = [round(float(v), 2) for v in grp.values]
                total = float(df[measure_col].sum())
                if agg_mode == "sum" and total > 0:
                    entry["measure_share_pct"] = [round(float(v) / total * 100, 1) for v in grp.values]

            breakdowns.append(entry)
            if len(breakdowns) >= 4:
                break
        except Exception:
            continue
    return breakdowns


def generate_visualizations(df: pd.DataFrame, summary: dict, target_col: str | None = None) -> list[dict]:
    """
    Deterministically builds dataset-tailored interactive chart specifications
    (Bar, Pie/Doughnut, Line, Histogram, Scatter) grounded 100% in df values.
    """
    charts = []
    numeric_cols = summary.get("numeric_columns", [])
    primary_measure = _detect_primary_measure(df, numeric_cols, target_col=target_col)

    # 1. Temporal / Monthly Bar Chart (e.g., Monthly Sales Bar Graph) + Trend Line
    ts = summary.get("time_series_analysis") or {}
    if ts and ts.get("labels") and ts.get("values"):
        gran_label = ts["granularity"].capitalize()
        agg_label = "Total" if ts["agg"] == "sum" else "Average"
        charts.append({
            "id": "chart_temporal_bar",
            "title": f"{'Daily' if ts['granularity'] == 'day' else gran_label + 'ly'} {ts['measure_col']} ({agg_label})",
            "subtitle": f"Peak: {ts['peak_period']} ({ts['peak_value']:,.2f}) • Low: {ts['low_period']} ({ts['low_value']:,.2f})",
            "chart_type": "bar",
            "category": "temporal",
            "x_label": f"{ts['time_col']} ({gran_label})",
            "y_label": f"{agg_label} {ts['measure_col']}",
            "labels": ts["labels"],
            "values": ts["values"],
            "attributes": [ts["time_col"], ts["measure_col"]],
        })
        if len(ts["labels"]) >= 4:
            charts.append({
                "id": "chart_temporal_line",
                "title": f"{ts['measure_col']} Trend Over {gran_label}s",
                "subtitle": f"Net change from {ts['labels'][0]} to {ts['labels'][-1]}: {ts['overall_change_pct']:+.1f}%",
                "chart_type": "line",
                "category": "temporal",
                "x_label": ts["time_col"],
                "y_label": f"{agg_label} {ts['measure_col']}",
                "labels": ts["labels"],
                "values": ts["values"],
                "attributes": [ts["time_col"], ts["measure_col"]],
            })

    # 1b. How often the yes/no result happens in each group (strongest links)
    for i, r in enumerate(summary.get("outcome_rates", [])[:3], 1):
        charts.append({
            "id": f"chart_rate_{i}",
            "title": f"{r['outcome_column']} = {r['outcome_value']} by {r['group_column']} (%)",
            "subtitle": f"Share of each group. Overall: {r['overall_pct']}%",
            "chart_type": "bar",
            "category": "comparison",
            "x_label": r["group_column"],
            "y_label": f"% with {r['outcome_column']} = {r['outcome_value']}",
            "labels": [g["value"] for g in r["groups"][:12]],
            "values": [g["pct"] for g in r["groups"][:12]],
            "attributes": [r["group_column"], r["outcome_column"]],
        })

    # 2. Category Breakdown Bar Charts & Pie/Doughnut Share Charts
    breakdowns = summary.get("category_breakdowns", [])
    if breakdowns:
        primary_bd = breakdowns[0]
        if primary_bd.get("measure_labels") and primary_bd.get("measure_values"):
            agg_label = "Total" if primary_bd["agg"] == "sum" else "Average"
            charts.append({
                "id": "chart_cat_bar_1",
                "title": f"{agg_label} {primary_bd['measure_col']} by {primary_bd['column']}",
                "subtitle": f"Top {len(primary_bd['measure_labels'])} segments ranked descending",
                "chart_type": "bar",
                "category": "comparison",
                "x_label": primary_bd["column"],
                "y_label": f"{agg_label} {primary_bd['measure_col']}",
                "labels": primary_bd["measure_labels"],
                "values": primary_bd["measure_values"],
                "attributes": [primary_bd["column"], primary_bd["measure_col"]],
            })

        # Pie / Doughnut chart for proportional share (prefer measure share if additive, else record count)
        pie_bd = breakdowns[1] if len(breakdowns) > 1 and breakdowns[1]["unique_count"] <= 8 else primary_bd
        if pie_bd.get("measure_labels") and pie_bd["agg"] == "sum" and len(pie_bd["measure_labels"]) <= 8:
            charts.append({
                "id": "chart_cat_pie",
                "title": f"{pie_bd['measure_col']} Share by {pie_bd['column']}",
                "subtitle": f"Proportional contribution across {len(pie_bd['measure_labels'])} segments",
                "chart_type": "pie",
                "category": "composition",
                "x_label": pie_bd["column"],
                "y_label": pie_bd["measure_col"],
                "labels": pie_bd["measure_labels"][:7],
                "values": pie_bd["measure_values"][:7],
                "attributes": [pie_bd["column"], pie_bd["measure_col"]],
            })
        else:
            charts.append({
                "id": "chart_cat_pie",
                "title": f"Record Composition by {pie_bd['column']}",
                "subtitle": f"Share across top {len(pie_bd['labels'][:7])} categories",
                "chart_type": "pie",
                "category": "composition",
                "x_label": pie_bd["column"],
                "y_label": "Record Count",
                "labels": pie_bd["labels"][:7],
                "values": pie_bd["counts"][:7],
                "attributes": [pie_bd["column"]],
            })

        # Additional secondary category bar chart if available
        if len(breakdowns) > 1 and breakdowns[1].get("measure_labels"):
            sec_bd = breakdowns[1]
            agg_label = "Total" if sec_bd["agg"] == "sum" else "Average"
            charts.append({
                "id": "chart_cat_bar_2",
                "title": f"{agg_label} {sec_bd['measure_col']} by {sec_bd['column']}",
                "subtitle": f"Comparing {len(sec_bd['measure_labels'])} groups",
                "chart_type": "bar",
                "category": "comparison",
                "x_label": sec_bd["column"],
                "y_label": f"{agg_label} {sec_bd['measure_col']}",
                "labels": sec_bd["measure_labels"],
                "values": sec_bd["measure_values"],
                "attributes": [sec_bd["column"], sec_bd["measure_col"]],
            })

    # 3. Target Distribution Pie/Doughnut Chart (if classification target exists and no pie yet or dedicated target view)
    t_dist = summary.get("target_distribution")
    if isinstance(t_dist, dict) and "type" not in t_dist and 2 <= len(t_dist) <= 10 and target_col:
        charts.append({
            "id": "chart_target_pie",
            "title": f"Target Class Distribution: {target_col}",
            "subtitle": f"Class balance across {len(t_dist)} classes (%)",
            "chart_type": "doughnut",
            "category": "composition",
            "x_label": target_col,
            "y_label": "Share (%)",
            "labels": [str(k) for k in t_dist.keys()],
            "values": [float(v) for v in t_dist.values()],
            "attributes": [str(target_col)],
        })

    # 4. Distribution Histogram for Primary Numeric Measure
    if primary_measure and primary_measure in df.columns:
        try:
            vals = pd.to_numeric(df[primary_measure], errors="coerce").dropna()
            if len(vals) >= 10 and vals.nunique() > 5:
                counts, bin_edges = np.histogram(vals, bins=min(10, max(5, int(np.sqrt(len(vals))))))
                bin_labels = [f"{bin_edges[i]:.1f}–{bin_edges[i+1]:.1f}" for i in range(len(counts))]
                hl = summary.get("numeric_highlights", {}).get(primary_measure, {})
                med_txt = f"Median: {hl.get('median', round(float(vals.median()), 2))}"
                mean_txt = f"Mean: {hl.get('mean', round(float(vals.mean()), 2))}"
                charts.append({
                    "id": "chart_numeric_hist",
                    "title": f"{primary_measure} Distribution",
                    "subtitle": f"{med_txt} • {mean_txt}",
                    "chart_type": "histogram",
                    "category": "distribution",
                    "x_label": primary_measure,
                    "y_label": "Frequency",
                    "labels": bin_labels,
                    "values": [int(c) for c in counts],
                    "attributes": [primary_measure],
                })
        except Exception:
            pass

    # 5. Correlation / Target Predictor Bar or Scatter Chart
    strong_target = [p for p in summary.get("target_correlations_strongest", []) if p[0] != target_col]
    top_pairs = summary.get("correlations", {}).get("top_pairs", [])

    if strong_target and len(strong_target) >= 3:
        charts.append({
            "id": "chart_target_corr_bar",
            "title": f"Top Predictors Correlated with {target_col}"
                     + (f" = {summary['target_positive_class']}" if summary.get("target_positive_class") else ""),
            "subtitle": "Pearson correlation magnitude (r)",
            "chart_type": "bar",
            "category": "correlation",
            "x_label": "Feature",
            "y_label": "Correlation (r)",
            "labels": [str(c) for c, _ in strong_target[:8]],
            "values": [round(float(v), 3) for _, v in strong_target[:8]],
            "attributes": [str(target_col)] + [str(c) for c, _ in strong_target[:5]],
        })

    if top_pairs:
        col_a, col_b, r_val = top_pairs[0]
        try:
            sub_df = df[[col_a, col_b]].dropna()
            if len(sub_df) > 180:
                sub_df = sub_df.sample(n=180, random_state=42)
            points = [
                {"x": round(float(row[col_a]), 3), "y": round(float(row[col_b]), 3)}
                for _, row in sub_df.iterrows()
            ]
            if points:
                charts.append({
                    "id": "chart_scatter_corr",
                    "title": f"{col_a} vs. {col_b}",
                    "subtitle": f"Strongest numeric relationship (Pearson r = {r_val})",
                    "chart_type": "scatter",
                    "category": "correlation",
                    "x_label": col_a,
                    "y_label": col_b,
                    "points": points,
                    "attributes": [col_a, col_b],
                })
        except Exception:
            pass

    return charts


def print_eda_summary(summary: dict) -> None:
    print(f"Rows: {summary['n_rows']}, Numeric cols: {len(summary['numeric_columns'])}, "
          f"Categorical cols: {len(summary['categorical_columns'])}")

    if summary["correlations"].get("top_pairs"):
        print("\nTop correlated pairs:")
        for a, b, val in summary["correlations"]["top_pairs"][:5]:
            print(f"  - {a} <-> {b}: {val}")

    if summary.get("target_correlations_strongest"):
        print("\nStrongest predictors of target:")
        for col, val in summary["target_correlations_strongest"][:5]:
            print(f"  - {col}: {val}")

    if summary.get("target_correlations_weakest"):
        print("\nWeakest predictors of target (least useful):")
        for col, val in summary["target_correlations_weakest"][:5]:
            print(f"  - {col}: {val}")

    if summary.get("low_variance_columns"):
        print("\nLow variance columns (barely change across rows):")
        for info in summary["low_variance_columns"][:5]:
            print(f"  - {info['column']}: mean={info['mean']}, std={info['std']}, variation={info['cv_pct']}%")

    if summary.get("skewness"):
        print("\nSkewed features:")
        for col, val in list(summary["skewness"].items())[:5]:
            print(f"  - {col}: skewness={val}")

    if summary.get("outlier_details"):
        print("\nOutlier details:")
        for col, info in list(summary["outlier_details"].items())[:5]:
            print(f"  - {col}: {info['count']} outliers, normal range {info['normal_range']}, "
                  f"outlier range [{info['outlier_min']} to {info['outlier_max']}]")

    if summary.get("group_by_insights"):
        print("\nGroup-by insights:")
        for g in summary["group_by_insights"][:5]:
            print(f"  - {g['categorical_column']}: '{g['best_category']}' has highest avg "
                  f"{g['numeric_column']} ({g['best_mean']}), '{g['worst_category']}' has lowest "
                  f"({g['worst_mean']})")

    if summary["target_distribution"]:
        print("\nTarget distribution:")
        print(f"  {summary['target_distribution']}")


if __name__ == "__main__":
    from core.ingestion import load_dataset, profile_dataset
    from core.cleaning import generate_fixed_rule_plan, execute_cleaning_plan

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_fixed_rule_plan(profile)
    df_clean, _ = execute_cleaning_plan(df, plan)

    summary = compute_eda_summary(df_clean, target_col="diagnosis")
    print_eda_summary(summary)
