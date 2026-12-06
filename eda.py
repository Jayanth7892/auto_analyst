"""
EDA module — PLAIN CODE.

Computes the actual statistics. The Insight Agent (added later) will take
this OUTPUT and turn it into natural-language insight sentences — this
module's job stops at computing numbers, not explaining them.
"""

import pandas as pd
import numpy as np


def compute_eda_summary(df: pd.DataFrame, target_col: str | None = None) -> dict:
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    summary = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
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
    }

    # Descriptive stats for numeric columns
    if numeric_cols:
        desc = df[numeric_cols].describe().to_dict()
        summary["descriptive_stats"] = {
            col: {k: round(v, 3) for k, v in stats.items()}
            for col, stats in desc.items()
        }

    # Low variance columns (coefficient of variation < 10%)
    for col in numeric_cols:
        try:
            col_lower = str(col).lower()
            # Calendar years, dates, IDs, codes, zip codes are not scale measurements
            if any(term in col_lower for term in ["year", "date", "id", "code", "zip", "phone", "serial"]):
                continue
            min_val = float(df[col].min())
            max_val = float(df[col].max())
            if min_val >= 1900 and max_val <= 2100:
                continue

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
    for col in numeric_cols:
        try:
            skew_val = float(df[col].skew())
            if abs(skew_val) > 0.5:
                summary["skewness"][col] = round(skew_val, 3)
        except Exception:
            pass

    # Outlier details per numeric column (values beyond 3 standard deviations)
    for col in numeric_cols:
        try:
            col_lower = str(col).lower()
            # Skip calendar years and dates (older releases or historical years are not data errors)
            if any(term in col_lower for term in ["year", "date"]):
                continue
            min_val = float(df[col].min())
            max_val = float(df[col].max())
            if min_val >= 1900 and max_val <= 2100:
                continue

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
    missing = df.isnull().sum()
    for col in df.columns:
        if missing[col] > 0:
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
            for cat_col in categorical_cols[:5]:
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
    for cat_col in categorical_cols:
        try:
            n_unique = df[cat_col].nunique()
            # Allow attributes with 2 to 60 unique categories (e.g. brands, states, diagnoses, types)
            if n_unique < 2 or n_unique > 60:
                continue

            # Focus on top 20 most frequent categories to prevent single 1-row outliers from distorting benchmarks
            top_cats = df[cat_col].value_counts().head(20).index
            df_sub = df[df[cat_col].isin(top_cats)]

            for num_col in numeric_cols[:12]:
                try:
                    num_lower = str(num_col).lower()
                    # Skip calendar years, dates, IDs from group-by numeric aggregation
                    if any(term in num_lower for term in ["year", "date", "id", "code"]):
                        continue
                    min_n = float(df_sub[num_col].min())
                    max_n = float(df_sub[num_col].max())
                    if min_n >= 1900 and max_n <= 2100:
                        continue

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

                    if overall_mean != 0:
                        diff_pct = round((best_mean - worst_mean) / abs(overall_mean) * 100, 1)
                    else:
                        diff_pct = 0

                    if abs(diff_pct) > 10:
                        best_sum = round(float(grouped.loc[best_idx, "sum"]), 3)
                        best_count = int(grouped.loc[best_idx, "count"])

                        group_insights.append({
                            "categorical_column": cat_col,
                            "numeric_column": num_col,
                            "best_category": str(best_idx),
                            "best_mean": best_mean,
                            "best_sum": best_sum,
                            "best_count": best_count,
                            "worst_category": str(worst_idx),
                            "worst_mean": worst_mean,
                            "difference_pct": diff_pct,
                            "overall_mean": overall_mean,
                            "n_groups": int(len(grouped)),
                        })
                except Exception:
                    pass
        except Exception:
            pass

    # Sort by difference magnitude — most interesting first
    group_insights.sort(key=lambda x: abs(x["difference_pct"]), reverse=True)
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
                benchmark_num_cols = [
                    c for c in numeric_cols[:8]
                    if not any(t in str(c).lower() for t in ["year", "date", "id", "code"])
                ][:3]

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
        for col in numeric_cols[:10]:
            col_l = str(col).lower()
            if any(term in col_l for term in ["year", "date", "id", "code", "index", "price", "cost"]):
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
    for col in numeric_cols:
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
            target_series = pd.Series(pd.factorize(target_series)[0], index=df.index)

        if pd.api.types.is_numeric_dtype(target_series):
            feature_cols = [c for c in numeric_cols if c != target_col]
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

    return summary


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
                  f"({g['worst_mean']}) — {g['difference_pct']}% difference")

    if summary["target_distribution"]:
        print("\nTarget distribution:")
        print(f"  {summary['target_distribution']}")


if __name__ == "__main__":
    from ingestion import load_dataset, profile_dataset
    from cleaning import generate_fixed_rule_plan, execute_cleaning_plan

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_fixed_rule_plan(profile)
    df_clean, _ = execute_cleaning_plan(df, plan)

    summary = compute_eda_summary(df_clean, target_col="diagnosis")
    print_eda_summary(summary)
