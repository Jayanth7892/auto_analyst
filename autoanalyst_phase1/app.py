"""
app.py - Flask web server for AutoAnalyst.
Aligned with 02_Agent_Architecture_Reference.md UI flow.
Extended with grounded chatbot (InsightLens chat concept, but hallucination-free).
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

import re
import json
import time
import uuid
import threading
import traceback
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"), override=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from ingestion import load_dataset, profile_dataset
from cleaning import execute_cleaning_plan
from agents.cleaning_agent import generate_agent_cleaning_plan
from eda import compute_eda_summary
from agents.insight_agent import generate_insights
from agents.organization_agent import organize_insights
from modeling import (
    run_model_comparison, train_single_model,
    CLASSIFICATION_MODELS, REGRESSION_MODELS,
)
from agents.model_explanation_agent import generate_model_explanation
from agents.strategy_agent import generate_strategy
from llm_client import call_llm

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"), static_url_path="/static")
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
CORS(app)

@app.after_request
def add_cache_control(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def purge_stale_uploads(max_age_seconds=1800):
    """
    Auto-Cleanup (Approach A): Automatically removes temporary uploaded files
    older than max_age_seconds (default 30 mins) to prevent disk clutter and protect privacy.
    """
    if not os.path.exists(UPLOAD_FOLDER):
        return
    now = time.time()
    for fname in os.listdir(UPLOAD_FOLDER):
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        if os.path.isfile(fpath):
            try:
                if max_age_seconds == 0 or (now - os.path.getmtime(fpath) > max_age_seconds):
                    os.remove(fpath)
            except Exception:
                pass


# Startup auto-cleanup: wipe stale files from previous sessions
purge_stale_uploads(max_age_seconds=0)

jobs = {}
uploaded_files = {}  # file_id -> {filepath, profile, columns, sample}


# ── Step 1: Upload + Preview (no pipeline yet) ──

@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "static"), "index.html")


@app.route("/api/preview", methods=["POST"])
def preview_file():
    """Upload CSV and return preview + schema without running pipeline."""
    purge_stale_uploads(max_age_seconds=1800)
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    file_id = uuid.uuid4().hex[:12]
    safe_name = file_id + "_" + file.filename
    filepath = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(filepath)

    try:
        df = load_dataset(filepath)
        df.columns = [str(c) for c in df.columns]
        profile = profile_dataset(df)
        columns = list(df.columns)
        sample_data = json.loads(df.head(5).to_json(orient="records", date_format="iso"))

        # Detect likely target candidates
        target_hints = []
        for col in columns:
            lower = col.lower()
            for keyword in ["target", "label", "class", "outcome", "price",
                            "diagnosis", "result", "churn", "score", "y"]:
                if keyword in lower:
                    target_hints.append(col)
                    break

        uploaded_files[file_id] = {
            "filepath": filepath,
            "profile": profile,
            "columns": columns,
        }

        return jsonify({
            "file_id": file_id,
            "filename": file.filename,
            "n_rows": profile["n_rows"],
            "n_cols": profile["n_cols"],
            "duplicate_count": profile["duplicate_count"],
            "columns": columns,
            "column_profiles": profile["columns"],
            "sample_data": sample_data,
            "target_hints": target_hints,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/preview/sample/<dataset_name>", methods=["POST"])
def preview_sample(dataset_name):
    """Preview a built-in sample dataset."""
    samples = {
        "breast_cancer": "data/sample_datasets/breast_cancer_classification.csv",
        "housing": "data/sample_datasets/housing_regression.csv",
    }
    if dataset_name not in samples:
        return jsonify({"error": "Unknown dataset"}), 400

    filepath = os.path.join(os.path.dirname(__file__), samples[dataset_name])
    file_id = uuid.uuid4().hex[:12]

    try:
        df = load_dataset(filepath)
        df.columns = [str(c) for c in df.columns]
        profile = profile_dataset(df)
        columns = list(df.columns)
        sample_data = json.loads(df.head(5).to_json(orient="records", date_format="iso"))

        target_hints = []
        for col in columns:
            lower = col.lower()
            for keyword in ["target", "label", "class", "outcome", "price",
                            "diagnosis", "result", "churn", "score", "y"]:
                if keyword in lower:
                    target_hints.append(col)
                    break

        uploaded_files[file_id] = {
            "filepath": filepath,
            "profile": profile,
            "columns": columns,
        }

        return jsonify({
            "file_id": file_id,
            "filename": os.path.basename(filepath),
            "n_rows": profile["n_rows"],
            "n_cols": profile["n_cols"],
            "duplicate_count": profile["duplicate_count"],
            "columns": columns,
            "column_profiles": profile["columns"],
            "sample_data": sample_data,
            "target_hints": target_hints,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ── Step 2: Run pipeline with user config ──

@app.route("/api/run", methods=["POST"])
def run_pipeline():
    """Start the pipeline with user-configured settings."""
    data = request.get_json()
    file_id = data.get("file_id")

    if not file_id or file_id not in uploaded_files:
        return jsonify({"error": "File not found. Please upload again."}), 400

    target_col = data.get("target_col") or None
    problem_type = data.get("problem_type") or None
    models_to_run = data.get("models") or None
    test_size = data.get("test_size", 0.2)

    filepath = uploaded_files[file_id]["filepath"]

    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {
        "status": "running",
        "progress": [],
        "result": {},
        "error": None,
        "filename": os.path.basename(filepath),
    }

    thread = threading.Thread(
        target=run_pipeline_job,
        args=(job_id, filepath, target_col, problem_type, models_to_run, test_size),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


def run_pipeline_job(job_id, filepath, target_col=None, problem_type=None,
                     models_to_run=None, test_size=0.2):
    job = jobs[job_id]
    job["filepath"] = filepath
    try:
        # Stage 1: Ingestion
        job["progress"].append({"stage": "ingestion", "status": "running",
            "message": "Loading dataset...",
            "narration": "Reading your CSV file and profiling the schema..."})
        df = load_dataset(filepath)
        df.columns = [str(c) for c in df.columns]
        profile = profile_dataset(df)
        job["result"]["ingestion"] = {
            "n_rows": profile["n_rows"],
            "n_cols": profile["n_cols"],
            "duplicate_count": profile["duplicate_count"],
            "columns": list(df.columns),
            "sample_data": json.loads(df.head(5).to_json(orient="records", date_format="iso")),
        }
        job["progress"].append({"stage": "ingestion", "status": "done",
            "message": "Loaded {} rows x {} columns".format(profile["n_rows"], profile["n_cols"]),
            "narration": "Dataset loaded successfully. Found {} rows and {} columns with {} duplicate rows.".format(
                profile["n_rows"], profile["n_cols"], profile["duplicate_count"])})

        # Stage 2: Strategy Agent
        job["progress"].append({"stage": "strategy", "status": "running",
            "message": "AI Strategy Agent analyzing...",
            "narration": "The Strategy Agent is examining column names, data types, and value distributions to determine the best analysis approach..."})
        is_exploratory = (target_col == "__none__") or (problem_type == "exploratory")
        if is_exploratory:
            target_col = None
            problem_type = "exploratory"
            models_to_run = []
            strategy_result = {
                "mode": "manual",
                "target_column": None,
                "problem_type": "exploratory",
                "models": [],
                "reasoning": "Exploratory & Insights Mode: Focused on data profiling, cleaning, distributions, and business findings without training predictive models.",
            }
            job["result"]["strategy"] = strategy_result
            job["progress"].append({"stage": "strategy", "status": "done",
                "message": "Exploratory Mode (No Target)",
                "narration": "Exploratory analysis selected: No prediction target needed. The pipeline will focus on deep statistical insights, data quality, and group comparisons."})
        elif target_col is None or problem_type is None:
            strategy = generate_strategy(profile)
            target_col = target_col or strategy["target_column"]
            problem_type = problem_type or strategy["problem_type"]
            if not models_to_run:
                models_to_run = strategy.get("models", [])
            strategy_result = {
                "mode": "auto",
                "target_column": target_col,
                "problem_type": problem_type,
                "models": models_to_run,
                "reasoning": strategy.get("reasoning", ""),
            }
            job["result"]["strategy"] = strategy_result
            narr = "Strategy decided: predict '{}' as a {} problem".format(target_col, problem_type)
            if strategy_result.get("reasoning"):
                narr += ". " + strategy_result["reasoning"]
            job["progress"].append({"stage": "strategy", "status": "done",
                "message": "Target: '{}' | Type: {}".format(target_col, problem_type),
                "narration": narr})
        else:
            # Auto-align problem_type if continuous/categorical mismatch
            if target_col and target_col in df.columns:
                target_s = df[target_col].dropna()
                is_num = pd.api.types.is_numeric_dtype(target_s)
                n_unq = target_s.nunique()
                is_flt = pd.api.types.is_float_dtype(target_s)
                if is_num and (is_flt or n_unq > 20):
                    if problem_type != "regression":
                        print(f"[Strategy Alignment] Target '{target_col}' has continuous values ({n_unq} unique). Auto-aligning problem_type to 'regression'.")
                        problem_type = "regression"
                        models_to_run = [m if m != "Logistic Regression" else "Linear Regression" for m in (models_to_run or [])]
                elif not is_num or n_unq <= 10:
                    if problem_type != "classification":
                        print(f"[Strategy Alignment] Target '{target_col}' has discrete classes ({n_unq} unique). Auto-aligning problem_type to 'classification'.")
                        problem_type = "classification"
                        models_to_run = [m if m != "Linear Regression" else "Logistic Regression" for m in (models_to_run or [])]

            strategy_result = {
                "mode": "manual",
                "target_column": target_col,
                "problem_type": problem_type,
                "models": models_to_run or [],
            }
            job["result"]["strategy"] = strategy_result
            narr = "Strategy decided: predict '{}' as a {} problem".format(target_col, problem_type)
            job["progress"].append({"stage": "strategy", "status": "done",
                "message": "Target: '{}' | Type: {}".format(target_col, problem_type),
                "narration": narr})

        # Stage 3: Cleaning Agent
        job["progress"].append({"stage": "cleaning", "status": "running",
            "message": "AI Cleaning Agent working...",
            "narration": "The Cleaning Agent is analyzing each column for missing values, duplicates, and data quality issues, then deciding the best fix for each..."})
        plan = generate_agent_cleaning_plan(profile)
        df_clean, cleaning_log = execute_cleaning_plan(df, plan)
        job["df_clean"] = df_clean
        job["target_col"] = target_col
        job["problem_type"] = problem_type
        job["test_size"] = test_size
        cleaning_result = {
            "duplicates_removed": cleaning_log["duplicates_removed"],
            "shape_before": list(df.shape),
            "shape_after": list(df_clean.shape),
            "columns": cleaning_log["columns"],
            "actions_taken": {k: v for k, v in cleaning_log["columns"].items() if v != "no action needed"},
            "recoveries": cleaning_log.get("recoveries", []),
        }
        job["result"]["cleaning"] = cleaning_result
        n_actions = len(cleaning_result["actions_taken"])
        job["progress"].append({"stage": "cleaning", "status": "done",
            "message": "Fixed {} columns, removed {} duplicates".format(n_actions, cleaning_log["duplicates_removed"]),
            "narration": "Cleaning complete! Removed {} duplicate rows and fixed {} columns (filled missing values, flagged issues). Dataset shape: {} -> {}.".format(
                cleaning_log["duplicates_removed"], n_actions, list(df.shape), list(df_clean.shape))})

        # Stage 4: EDA
        job["progress"].append({"stage": "eda", "status": "running",
            "message": "Computing statistical analysis...",
            "narration": "Computing correlations, outlier detection, distribution analysis, and feature relationships..."})
        eda_summary = compute_eda_summary(df_clean, target_col=target_col)
        # Pass target & problem type so Insight Agent knows context
        eda_summary["target_column"] = target_col
        eda_summary["problem_type"] = problem_type
        job["result"]["eda"] = eda_summary
        n_outlier_cols = len(eda_summary.get("outlier_details", {}))
        n_skewed = len(eda_summary.get("skewness", {}))
        job["progress"].append({"stage": "eda", "status": "done",
            "message": "Analysis complete",
            "narration": "Statistical analysis complete. Found {} columns with outliers and {} skewed distributions.".format(n_outlier_cols, n_skewed)})

        # Stage 5: Insight Agent
        job["progress"].append({"stage": "insights", "status": "running",
            "message": "AI Insight Agent extracting findings...",
            "narration": "The Insight Agent is interpreting the statistical results to extract the most important, actionable findings in plain English..."})
        insights = generate_insights(eda_summary)
        job["result"]["insights"] = insights
        job["result"]["visualizations"] = eda_summary.get("visualizations", [])

        # Stage 5.1: Insight Organization Agent (InsightLens Base Paper Extension)
        # Organizes extracted insights into Topic Tree Hierarchy & Attribute Coverage Minimap
        organization = organize_insights(insights, list(df_clean.columns))
        job["result"]["organization"] = organization

        if eda_summary.get("executive_summary"):
            job["result"]["executive_summary"] = eda_summary["executive_summary"]
        job["progress"].append({"stage": "insights", "status": "done",
            "message": "Generated {} findings".format(len(insights)),
            "narration": "Executive findings synthesized successfully."})

        # Stage 6: Modeling
        if target_col and problem_type in ["classification", "regression"]:
            job["progress"].append({"stage": "modeling", "status": "running",
                "message": "Training ML models...",
                "narration": "Training and comparing machine learning models: {}. Splitting data {:.0f}/{:.0f} for train/test...".format(
                    ", ".join(models_to_run) if models_to_run else "default set", (1-test_size)*100, test_size*100)})
            model_comparison = run_model_comparison(
                df_clean, target_col=target_col, problem_type=problem_type,
                models_to_run=models_to_run, test_size=test_size,
            )
            explanation = generate_model_explanation(model_comparison)
            model_comparison["explanation"] = explanation
            job["result"]["modeling"] = model_comparison
            best = model_comparison.get("best_model", "N/A")
            job["progress"].append({"stage": "modeling", "status": "done",
                "message": "Best model: {}".format(best),
                "narration": "Model comparison complete! {} performed best. {}".format(best, explanation[:200] if explanation else "")})
        else:
            job["progress"].append({"stage": "modeling", "status": "done",
                "message": "Exploratory analysis (ML skipped)",
                "narration": "Exploratory & Insights mode: Machine learning models skipped since no prediction target was requested."})
            model_comparison = {
                "skipped": True,
                "problem_type": "exploratory",
                "reason": "Exploratory mode — no prediction target specified.",
                "results": {},
            }
            job["result"]["modeling"] = model_comparison

        # Compile full report for download
        job["result"]["report"] = {
            "ingestion": job["result"]["ingestion"],
            "strategy": job["result"]["strategy"],
            "cleaning": job["result"]["cleaning"],
            "eda": eda_summary,
            "insights": insights,
            "organization": organization,
            "visualizations": job["result"]["visualizations"],
            "modeling": model_comparison,
        }

        job["status"] = "completed"

        # Auto-Cleanup (Approach A): Dataset is now fully in memory (df_clean). Remove raw file from disk.
        if filepath and filepath.startswith(UPLOAD_FOLDER) and os.path.exists(filepath):
            try:
                os.remove(filepath)
                print(f"[Auto-Cleanup] Successfully deleted temporary upload from disk: {os.path.basename(filepath)}")
            except Exception as ce:
                print(f"[Auto-Cleanup] Notice: {ce}")

    except Exception as e:
        tb = traceback.format_exc()
        job["status"] = "failed"
        job["error"] = str(e)
        job["traceback"] = tb
        job["progress"].append({"stage": "error", "status": "failed",
            "message": str(e),
            "narration": "Pipeline encountered an error: " + str(e)})


@app.route("/api/job/<job_id>")
def get_job(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    job = jobs[job_id]
    return jsonify({
        "status": job["status"],
        "progress": job["progress"],
        "result": job["result"],
        "error": job["error"],
        "filename": job.get("filename"),
    })


@app.route("/api/job/<job_id>/report")
def download_report(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    job = jobs[job_id]
    if job["status"] != "completed":
        return jsonify({"error": "Job not completed"}), 400
    report = job["result"].get("report", job["result"])
    return jsonify(report)


def _infer_problem_type(df_clean, target_col):
    s = df_clean[target_col].dropna()
    if pd.api.types.is_numeric_dtype(s) and (s.nunique() > 15 or pd.api.types.is_float_dtype(s)):
        return "regression"
    return "classification"


def _run_full_modeling_for_job(job, target_col=None, problem_type=None, models_to_run=None):
    """Run full ML model comparison + explanation on-demand for an existing completed job."""
    df_clean = job.get("df_clean")
    if df_clean is None or df_clean.empty:
        raise ValueError("Cleaned dataset is no longer in memory.")

    if not target_col or target_col == "__auto__":
        profile = profile_dataset(df_clean)
        strategy = generate_strategy(profile)
        target_col = strategy.get("target_column")
        problem_type = problem_type or strategy.get("problem_type")
        models_to_run = models_to_run or strategy.get("models")

    if not target_col or target_col not in df_clean.columns:
        # Fallback: pick last numeric column or last column
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        target_col = num_cols[-1] if num_cols else df_clean.columns[-1]

    if not problem_type or problem_type not in ("classification", "regression"):
        problem_type = _infer_problem_type(df_clean, target_col)

    if not models_to_run:
        models_to_run = (
            ["Random Forest", "Gradient Boosting", "Decision Tree", "Linear Regression"]
            if problem_type == "regression"
            else ["Random Forest", "Gradient Boosting", "Decision Tree", "Logistic Regression"]
        )

    test_size = job.get("test_size", 0.2)
    model_comparison = run_model_comparison(
        df_clean,
        target_col=target_col,
        problem_type=problem_type,
        models_to_run=models_to_run,
        test_size=test_size,
    )
    explanation = generate_model_explanation(model_comparison)
    model_comparison["explanation"] = explanation
    model_comparison["skipped"] = False

    job["target_col"] = target_col
    job["problem_type"] = problem_type
    job["result"]["modeling"] = model_comparison
    job["result"]["strategy"] = {
        **(job["result"].get("strategy") or {}),
        "mode": "on_demand",
        "target_column": target_col,
        "problem_type": problem_type,
        "models": models_to_run,
    }
    if "report" in job["result"]:
        job["result"]["report"]["modeling"] = model_comparison
        job["result"]["report"]["strategy"] = job["result"]["strategy"]

    return model_comparison


@app.route("/api/job/<job_id>/train", methods=["POST"])
def train_job_models(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    job = jobs[job_id]
    if job["status"] != "completed":
        return jsonify({"error": "Wait for analysis to finish before training models."}), 400

    data = request.get_json() or {}
    target_col = data.get("target_col")
    problem_type = data.get("problem_type")
    models_to_run = data.get("models")

    try:
        modeling_res = _run_full_modeling_for_job(
            job,
            target_col=target_col,
            problem_type=problem_type,
            models_to_run=models_to_run,
        )
        return jsonify({
            "modeling": modeling_res,
            "strategy": job["result"].get("strategy"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _check_and_train_requested_models(question, df_clean, target_col, problem_type, test_size, result):
    """
    If the user in chat asks to compute/evaluate a specific model (e.g. KNN, Gradient Boosting,
    Decision Tree, Logistic Regression, etc.) that was not part of the initial pipeline run,
    train and evaluate it on-demand right now using the cleaned dataset!
    """
    if df_clean is None or not target_col:
        return []

    evaluated = result.get("modeling", {}).get("results", {})
    evaluated_lower = [m.lower() for m in evaluated.keys()]

    candidates = [
        ("knn", "KNN"),
        ("k-nearest", "KNN"),
        ("k nearest", "KNN"),
        ("kneighbors", "KNN"),
        ("gradient boosting", "Gradient Boosting"),
        ("xgboost", "Gradient Boosting"),
        ("decision tree", "Decision Tree"),
        ("random forest", "Random Forest"),
        ("logistic regression", "Logistic Regression"),
        ("linear regression", "Linear Regression"),
        ("svm", "SVM"),
    ]

    q_lower = question.lower()
    computed_notes = []

    for term, canonical in candidates:
        if term in q_lower:
            already_done = any(canonical.lower() == e for e in evaluated_lower)
            if not already_done:
                try:
                    res = train_single_model(df_clean, target_col, problem_type, canonical, test_size)
                    if res:
                        m_name = res["model_name"]
                        m_metrics = res["metrics"]
                        if "modeling" not in result:
                            result["modeling"] = {"results": {}}
                        if "results" not in result["modeling"]:
                            result["modeling"]["results"] = {}
                        result["modeling"]["results"][m_name] = m_metrics
                        evaluated_lower.append(m_name.lower())

                        computed_notes.append(
                            "LIVE ON-DEMAND MODEL COMPUTED FOR THIS QUESTION:\n"
                            "Model '{}' was just trained and evaluated on the cleaned dataset right now.\n"
                            "Exact Computed Metrics: {}\n"
                            "Top Feature Importances (if applicable): {}\n"
                            "Cite these exact numbers directly to answer the user's question with full confidence!".format(
                                m_name, m_metrics, res.get("feature_importance")
                            )
                        )
                except Exception as ex:
                    computed_notes.append("Attempted to train '{}' on-demand: {}".format(canonical, str(ex)))

    return computed_notes


def _find_query_entity_stats(question, df_clean):
    """
    Deterministically scan df_clean for specific categories/entities mentioned in the user's
    question (e.g. brand names, classes, categories like 'Samsung', 'Apple', 'Oppo', etc.).
    Computes exact frequency, percentage of dataset, and head-to-head comparisons.
    """
    if df_clean is None or df_clean.empty:
        return None
    try:
        stop_words = {
            "what", "is", "the", "market", "share", "of", "vs", "versus", "and", "or",
            "in", "for", "to", "a", "an", "how", "many", "much", "between", "compare",
            "percentage", "rate", "highest", "lowest", "average", "total", "sales", "revenue",
            "model", "brand", "company", "which", "who", "where", "show", "give", "tell",
            "device", "devices", "row", "rows", "column", "data", "dataset", "more", "less",
            "best", "worst", "better", "price", "cost", "value", "count", "number"
        }
        tokens = re.findall(r'[A-Za-z0-9_-]+', question)
        cand_tokens = [t.lower() for t in tokens if len(t) >= 2 and t.lower() not in stop_words]
        if not cand_tokens:
            return None

        cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()

        matched_per_col = {}
        for col in cat_cols:
            col_series = df_clean[col].dropna().astype(str)
            col_lower = col_series.str.lower()
            val_counts = col_series.value_counts()

            col_matches = {}
            for token in cand_tokens:
                matching_mask = col_lower == token
                if not matching_mask.any():
                    matching_mask = col_lower.str.contains(r'\b' + re.escape(token) + r'\b', regex=True)
                if not matching_mask.any():
                    matching_mask = col_lower.str.contains(re.escape(token), regex=False)

                if matching_mask.any():
                    matched_vals = col_series[matching_mask].unique()
                    for mv in matched_vals:
                        count = int(val_counts.get(mv, 0))
                        col_matches[mv] = count

            if len(col_matches) >= 1:
                matched_per_col[col] = col_matches

        if not matched_per_col:
            return None

        total_rows = len(df_clean)
        report_lines = ["SPECIFIC ENTITY COUNTS & MARKET SHARE FOR THIS QUERY (Total records = {}):".format(total_rows)]
        for col, matches in matched_per_col.items():
            report_lines.append("Column '{}':".format(col))
            sorted_m = sorted(matches.items(), key=lambda x: x[1], reverse=True)
            for val, cnt in sorted_m:
                pct = (cnt / total_rows) * 100
                report_lines.append("  - {}: {} records ({:.2f}% of total dataset)".format(val, cnt, pct))

            if len(sorted_m) >= 2:
                top_name, top_cnt = sorted_m[0]
                second_name, second_cnt = sorted_m[1]
                top_pct = (top_cnt / total_rows) * 100
                second_pct = (second_cnt / total_rows) * 100
                diff_cnt = top_cnt - second_cnt
                diff_pct = top_pct - second_pct
                ratio = top_cnt / max(second_cnt, 1)
                report_lines.append(
                    "  Head-to-head comparison: '{}' has {} more records (+{:.2f} percentage points, {:.1f}x) than '{}'.".format(
                        top_name, diff_cnt, diff_pct, ratio, second_name
                    )
                )

            price_col = next((c for c in num_cols if any(k in c.lower() for k in ["price", "cost", "sale", "revenue", "amount"])), None)
            if price_col:
                avg_lines = []
                for val, _ in sorted_m[:4]:
                    sub = df_clean[df_clean[col].astype(str) == str(val)]
                    if not sub.empty:
                        m_val = sub[price_col].mean()
                        avg_lines.append("{} avg {} = {:.2f}".format(val, price_col, m_val))
                if avg_lines:
                    report_lines.append("  Category Averages: " + ", ".join(avg_lines))

        return "\n".join(report_lines)
    except Exception:
        return None


def _check_and_execute_data_calculation(question, df_clean):
    """
    If the user asks a specific data calculation, comparison, or breakdown (e.g. market share
    of A vs B, average of X, count where Y, etc.), compute it directly from df_clean on-demand.
    """
    if df_clean is None:
        return None
    try:
        q_lower = question.lower().strip()
        # Skip trivial conversational greetings that don't need data querying
        if q_lower in ["hi", "hello", "hey", "who are you", "what can you do", "thanks", "thank you", "bye", "ok", "okay"]:
            return None

        # Build schema with sample values so generator uses exact column names and categories
        col_samples = {}
        for c in df_clean.columns[:30]:
            vals = [str(v) for v in df_clean[c].dropna().unique()[:4]]
            col_samples[str(c)] = vals

        sys_p = (
            "You are a pandas code generator. You have a pandas DataFrame called `df`.\n"
            "Columns and sample values: " + json.dumps(col_samples) + "\n"
            "The user asked a data question. Write a SINGLE line Python expression (using `df...`, `pd...`, `np...`) "
            "that calculates the exact answer (number, percentage, series/dict of counts or proportions, or filtered aggregation).\n"
            "For market share or brand comparisons, calculate value_counts or proportions for those specific categories.\n"
            "Return ONLY the single expression with NO markdown, NO quotes, NO explanation. If not a data question, reply 'NONE'."
        )
        expr = call_llm(system_prompt=sys_p, user_prompt=question, temperature=0.0).strip()
        expr = expr.replace("```python", "").replace("```", "").strip()
        if expr and expr != "NONE" and "df" in expr and len(expr) < 300:
            import numpy as np
            import pandas as pd
            safe_builtins = {
                "len": len, "str": str, "int": int, "float": float, "round": round,
                "min": min, "max": max, "sum": sum, "dict": dict, "list": list,
                "set": set, "abs": abs
            }
            local_vars = {"df": df_clean, "np": np, "pd": pd, **safe_builtins}
            try:
                res = eval(expr, safe_builtins, local_vars)
            except SyntaxError:
                exec(expr, safe_builtins, local_vars)
                res = local_vars.get("res") or local_vars.get("result") or local_vars.get("ans")

            if hasattr(res, "to_dict"):
                res = res.to_dict()
            elif isinstance(res, (np.floating, np.integer)):
                res = round(float(res), 4)
            if res is not None:
                return "ON-DEMAND DATA CALCULATION RESULT for query `{}`: {}".format(expr, str(res))
    except Exception:
        pass
    return None


# ── Step 3: Grounded Chatbot (answers based on computed results) ──

@app.route("/api/chat", methods=["POST"])
def chat_with_data():
    """
    Grounded chatbot — answers user questions ONLY based on the
    already-computed pipeline results. This is the key architectural
    extension from InsightLens: the LLM interprets real computed numbers,
    never guesses. InsightLens's chat generates insights from conversation
    (hallucination-prone); our chat references verified pipeline output.
    """
    data = request.get_json()
    job_id = data.get("job_id")
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "No question provided"}), 400
    if not job_id or job_id not in jobs:
        return jsonify({"error": "No analysis results found. Run the pipeline first."}), 400

    job = jobs[job_id]
    if job["status"] != "completed":
        return jsonify({"error": "Pipeline not completed yet."}), 400

    result = job["result"]
    df_clean = job.get("df_clean")
    target_col = job.get("target_col") or result.get("strategy", {}).get("target_column")
    problem_type = job.get("problem_type") or result.get("strategy", {}).get("problem_type", "classification")
    test_size = job.get("test_size", 0.2)

    # Build a grounded context from COMPUTED results (not raw data)
    context_parts = []

    # Ingestion summary
    ing = result.get("ingestion", {})
    context_parts.append(
        "DATASET: {}, {} rows x {} columns. Duplicates found: {}.".format(
            job.get("filename", "unknown"), ing.get("n_rows", "?"),
            ing.get("n_cols", "?"), ing.get("duplicate_count", 0))
    )
    if ing.get("columns"):
        context_parts.append("Columns: " + ", ".join(ing["columns"]))

    # Strategy
    strat = result.get("strategy", {})
    context_parts.append(
        "STRATEGY: Target column = '{}', Problem type = {}, Mode = {}. Reasoning: {}".format(
            strat.get("target_column", "?"), strat.get("problem_type", "?"),
            strat.get("mode", "?"), strat.get("reasoning", "N/A"))
    )

    # Cleaning
    cln = result.get("cleaning", {})
    context_parts.append(
        "CLEANING: Shape before = {}, after = {}. Duplicates removed: {}.".format(
            cln.get("shape_before", "?"), cln.get("shape_after", "?"),
            cln.get("duplicates_removed", 0))
    )
    actions = cln.get("actions_taken", {})
    if actions:
        action_lines = ["  - {}: {}".format(col, act) for col, act in list(actions.items())[:15]]
        context_parts.append("Cleaning actions:\n" + "\n".join(action_lines))

    # EDA highlights
    eda = result.get("eda", {})
    if eda.get("correlations", {}).get("top_pairs"):
        top_corr = eda["correlations"]["top_pairs"][:5]
        corr_lines = ["  - {} <-> {}: {}".format(a, b, v) for a, b, v in top_corr]
        context_parts.append("TOP CORRELATIONS:\n" + "\n".join(corr_lines))

    if eda.get("target_correlations_strongest"):
        strong = eda["target_correlations_strongest"][:5]
        strong_lines = ["  - {}: r={}".format(col, val) for col, val in strong]
        context_parts.append("STRONGEST PREDICTORS of target:\n" + "\n".join(strong_lines))

    if eda.get("outlier_details"):
        outlier_cols = list(eda["outlier_details"].keys())[:8]
        context_parts.append("OUTLIER COLUMNS: " + ", ".join(outlier_cols))

    if eda.get("target_distribution"):
        context_parts.append("TARGET DISTRIBUTION: {}".format(eda["target_distribution"]))

    if eda.get("skewness"):
        skewed = list(eda["skewness"].keys())[:6]
        context_parts.append("SKEWED FEATURES: " + ", ".join(skewed))

    # Temporal / Monthly trends
    ts = eda.get("time_series_analysis", {})
    if ts and ts.get("labels"):
        agg_word = "Total" if ts.get("agg") == "sum" else "Average"
        ts_pairs = ", ".join(f"{l}: {v}" for l, v in zip(ts["labels"], ts["values"]))
        context_parts.append(
            f"TEMPORAL / {ts['granularity'].upper()}LY PERFORMANCE ({agg_word} {ts['measure_col']} by {ts['time_col']}):\n"
            f"  Peak: {ts['peak_period']} ({ts['peak_value']}) | Low: {ts['low_period']} ({ts['low_value']}) | Net change: {ts['overall_change_pct']:+.1f}%\n"
            f"  Breakdown: {ts_pairs}"
        )

    # Group-by insights (which category performs best/worst)
    group_insights = eda.get("group_by_insights", [])
    if group_insights:
        grp_lines = []
        for g in group_insights[:8]:
            grp_lines.append(
                "  - By '{}': '{}' has highest avg {} ({}) vs '{}' lowest ({}) — {}% difference".format(
                    g["categorical_column"], g["best_category"], g["numeric_column"],
                    g["best_mean"], g["worst_category"], g["worst_mean"], g["difference_pct"])
            )
        context_parts.append("GROUP COMPARISONS:\n" + "\n".join(grp_lines))

    # Top/bottom values
    top_bottom = eda.get("top_bottom_values", {})
    if top_bottom:
        tb_lines = []
        for col, info in list(top_bottom.items())[:8]:
            line = "  - {}: max={}, min={}, avg={}, total={}".format(
                col, info["max"], info["min"], info["mean"], info["total"])
            if info.get("max_context"):
                ctx = ", ".join("{}='{}'".format(k, v) for k, v in info["max_context"].items())
                line += " | highest row: " + ctx
            tb_lines.append(line)
        context_parts.append("VALUE RANGES:\n" + "\n".join(tb_lines))

    # Value concentration
    concentration = eda.get("value_concentration", {})
    if concentration:
        conc_lines = []
        for col, info in list(concentration.items())[:6]:
            conc_lines.append(
                "  - {}: '{}' dominates with {}% of rows, rarest='{}' at {}%".format(
                    col, info["dominant_value"], info["dominant_pct"],
                    info["rarest_value"], info["rarest_pct"])
            )
        context_parts.append("CATEGORY DOMINANCE:\n" + "\n".join(conc_lines))

    # Full categorical breakdowns (shows brands, companies, models with counts and market share)
    if df_clean is not None:
        cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
        if cat_cols:
            cat_lines = []
            for col in cat_cols[:8]:
                vc = df_clean[col].value_counts()
                top_items = vc.head(30)
                parts = ["{}: {} ({:.1f}%)".format(k, v, (v / len(df_clean)) * 100) for k, v in top_items.items()]
                cat_lines.append("  - '{}' (total {} unique): {}".format(col, len(vc), ", ".join(parts)))
            context_parts.append("CATEGORICAL BREAKDOWNS & MARKET SHARE:\n" + "\n".join(cat_lines))

    # Insights (already computed by Insight Agent)
    insights = result.get("insights", [])
    if insights:
        insight_lines = ["  {}. {}".format(i+1, ins) for i, ins in enumerate(insights[:7])]
        context_parts.append("AI-GENERATED INSIGHTS:\n" + "\n".join(insight_lines))

    # Modeling
    mod = result.get("modeling", {})
    if mod.get("results"):
        context_parts.append(
            "MODEL COMPARISON: Problem = {}, Target = '{}', Best model = {}".format(
                mod.get("problem_type", "?"), mod.get("target_col", "?"),
                mod.get("best_model", "?"))
        )
        for name, metrics in mod["results"].items():
            marker = " <-- BEST" if name == mod.get("best_model") else ""
            context_parts.append("  - {}: {}{}".format(name, metrics, marker))

    if mod.get("feature_importance"):
        fi_lines = ["  - {}: {}".format(feat, imp) for feat, imp in mod["feature_importance"][:8]]
        context_parts.append("TOP FEATURES (importance):\n" + "\n".join(fi_lines))

    if mod.get("explanation"):
        context_parts.append("MODEL EXPLANATION: {}".format(mod["explanation"]))

    # ── LIVE ON-DEMAND COMPUTATIONS TRIGGERED BY USER CHAT ──
    df_clean = job.get("df_clean")
    target_col = job.get("target_col") or result.get("strategy", {}).get("target_column")
    if target_col == "__none__":
        target_col = None
    problem_type = job.get("problem_type") or result.get("strategy", {}).get("problem_type", "classification")
    test_size = job.get("test_size", 0.2)

    # 1a. If the job was run in Exploratory Mode and user asks to build/train an ML model, run full modeling now!
    q_lower = question.lower()
    ml_action_verbs = ("build", "train", "create", "run", "make", "fit", "evaluate", "predict")
    ml_nouns = (
        "machine learning", "mahine learning", "ml model", "model", "predictive",
        "regression", "classification", "knn", "random forest", "decision tree",
        "gradient boosting", "xgboost", "svm", "logistic"
    )
    wants_ml = (
        any(v in q_lower for v in ml_action_verbs) and any(n in q_lower for n in ml_nouns)
    ) or "machine learning" in q_lower or "ml model" in q_lower
    modeling_updated = False
    if df_clean is not None and (not mod.get("results") or mod.get("skipped")) and wants_ml:
        mentioned_target = None
        for col in df_clean.columns:
            col_l = str(col).lower()
            if col_l in q_lower or col_l.replace("_", " ") in q_lower:
                mentioned_target = str(col)
                break
        req_problem = "regression" if "regression" in q_lower else ("classification" if "classification" in q_lower else None)
        try:
            new_mod = _run_full_modeling_for_job(job, target_col=mentioned_target, problem_type=req_problem)
            mod = new_mod
            target_col = job.get("target_col")
            problem_type = job.get("problem_type")
            modeling_updated = True
            context_parts.append(
                "LIVE MODELING EXECUTED JUST NOW: Problem = {}, Target = '{}', Best model = {}".format(
                    mod.get("problem_type", "?"), mod.get("target_col", "?"), mod.get("best_model", "?")
                )
            )
            for name, metrics in mod.get("results", {}).items():
                marker = " <-- BEST" if name == mod.get("best_model") else ""
                context_parts.append("  - {}: {}{}".format(name, metrics, marker))
            if mod.get("feature_importance"):
                fi_lines = ["  - {}: {}".format(feat, imp) for feat, imp in mod["feature_importance"][:8]]
                context_parts.append("TOP FEATURES (importance):\n" + "\n".join(fi_lines))
            if mod.get("explanation"):
                context_parts.append("MODEL EXPLANATION: {}".format(mod["explanation"]))
        except Exception as me:
            context_parts.append("MODELING ATTEMPT NOTE: {}".format(str(me)))

    # 1b. On-demand model training if user asks to compute an uncomputed model (e.g. KNN, Gradient Boosting, Decision Tree)
    model_notes = _check_and_train_requested_models(question, df_clean, target_col, problem_type, test_size, result)
    if model_notes:
        context_parts.extend(model_notes)
        modeling_updated = True

    # 2. Targeted entity search for words mentioned in the question (e.g. brand names, categories like Samsung vs Apple)
    entity_stats = _find_query_entity_stats(question, df_clean)
    if entity_stats:
        context_parts.append(entity_stats)

    # 3. On-demand data aggregation query if user asks a specific data calculation
    data_calc_note = _check_and_execute_data_calculation(question, df_clean)
    if data_calc_note:
        context_parts.append(data_calc_note)

    # 4. Live visualization generation/matching if user asks for a chart/graph
    chat_chart = _generate_chat_chart(question, df_clean, result)
    if chat_chart:
        context_parts.append(
            "GENERATED VISUALIZATION ATTACHED TO THIS RESPONSE: '{}' (type={}, labels={}, values={})".format(
                chat_chart.get("title"), chat_chart.get("chart_type"),
                chat_chart.get("labels", [])[:12], chat_chart.get("values", [])[:12]
            )
        )

    full_context = "\n\n".join(context_parts)

    system_prompt = (
        "You are AutoAnalyst's Principal Data Analyst. Deliver a concise, dense, executive-ready briefing "
        "answering the user's inquiry based strictly on the verified numbers below.\n\n"
        "STRICT FORMATTING & STYLE RULES:\n"
        "1. MAXIMUM LENGTH: 90 to 130 words total. Absolutely NO long-winded essays, rambling text, or conversational filler.\n"
        "2. THREE STRUCTURED SECTIONS ONLY (use this exact layout):\n"
        "   **Core Finding**: One clear, direct sentence stating the answer and key metrics.\n"
        "   **Key Evidence**:\n"
        "   - Compare cohorts, ranges, or distributions citing exact numbers (e.g. median vs mean, min to max).\n"
        "   - Highlight the dominant cluster or significant outlier with exact figures.\n"
        "   **Strategic Takeaway**: One actionable recommendation for decision-making.\n"
        "3. CLEAN FORMATTING: Use standard '- ' for bullets. NEVER output markdown artifacts like '_ **' or nested sub-bullets.\n"
        "4. ZERO GUESSWORK: Cite only real numbers from the COMPUTED DATA & ANALYSIS CONTEXT below. Never invent numbers.\n\n"
        "COMPUTED DATA & ANALYSIS CONTEXT:\n" + full_context
    )

    try:
        answer = call_llm(
            system_prompt=system_prompt,
            user_prompt=question,
            temperature=0.3,
            expect_json=False,
        )

        # ── InsightLens Architecture Alignment: Insight Extraction & Organization Agents ──
        # In InsightLens, each Q&A turn extracts a discrete insight card into the views and updates the Topic Tree & Minimap.
        new_insight = _extract_insight_from_qa(question, answer)
        organization = None
        if new_insight:
            if df_clean is not None:
                q_l = question.lower()
                queried_cols = [
                    str(c) for c in df_clean.columns
                    if str(c).lower() in q_l or str(c).lower().replace("_", " ") in q_l
                ]
                if queried_cols:
                    new_insight["attributes_involved"] = list(dict.fromkeys(
                        (new_insight.get("attributes_involved") or []) + queried_cols
                    ))
            if chat_chart:
                new_insight["chart_id"] = chat_chart["id"]
                if "visualizations" not in job["result"]:
                    job["result"]["visualizations"] = []
                if not any(v.get("id") == chat_chart["id"] for v in job["result"]["visualizations"]):
                    job["result"]["visualizations"].append(chat_chart)
            if "insights" not in job["result"]:
                job["result"]["insights"] = []
            job["result"]["insights"].append(new_insight)
            if df_clean is not None:
                organization = organize_insights(job["result"]["insights"], list(df_clean.columns))
                job["result"]["organization"] = organization

        return jsonify({
            "answer": answer,
            "chart": chat_chart,
            "new_insight": new_insight,
            "organization": organization or job["result"].get("organization"),
            "visualizations": job["result"].get("visualizations", []),
            "total_insights": len(job["result"].get("insights", [])),
            "modeling": job["result"].get("modeling") if modeling_updated else None,
            "strategy": job["result"].get("strategy") if modeling_updated else None,
        })
    except Exception as e:
        return jsonify({"answer": "Sorry, I couldn't process that question. Error: {}".format(str(e))})


def _generate_chat_chart(question, df_clean, result):
    """
    If the user asks for a chart/graph/visualization in chat (e.g. 'show monthly sales bar chart',
    'pie chart of region'), either match a pre-computed dataset visualization or build one dynamically
    from df_clean.
    """
    q_lower = question.lower()
    vis_triggers = ["chart", "graph", "plot", "visual", "bar", "pie", "donut", "doughnut", "line", "histogram", "scatter", "monthly", "trend"]
    if not any(t in q_lower for t in vis_triggers):
        return None

    requested_type = None
    if "pie" in q_lower or "donut" in q_lower or "doughnut" in q_lower or "share" in q_lower:
        requested_type = "pie"
    elif "line" in q_lower or "trend" in q_lower:
        requested_type = "line"
    elif "hist" in q_lower or "distribution" in q_lower:
        requested_type = "histogram"
    elif "scatter" in q_lower:
        requested_type = "scatter"
    elif "bar" in q_lower or "monthly" in q_lower:
        requested_type = "bar"

    existing = result.get("visualizations", []) or []

    # 1. Try building a custom chart directly if specific columns are named in the question
    if df_clean is not None and not df_clean.empty:
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
        mentioned_cats = [c for c in cat_cols if c.lower() in q_lower]
        mentioned_nums = [c for c in num_cols if c.lower() in q_lower]

        if mentioned_cats:
            cat_col = mentioned_cats[0]
            num_col = mentioned_nums[0] if mentioned_nums else None
            if num_col:
                agg = "sum" if any(k in num_col.lower() for k in ["sales", "revenue", "profit", "amount", "total", "qty", "quantity", "units", "count"]) else "mean"
                grp = df_clean.groupby(cat_col)[num_col].agg(agg).dropna().sort_values(ascending=False).head(8)
                if len(grp) >= 2:
                    c_type = requested_type if requested_type in ("bar", "pie", "doughnut", "line") else "bar"
                    return {
                        "id": f"chat_chart_{uuid.uuid4().hex[:6]}",
                        "title": f"{'Total' if agg == 'sum' else 'Average'} {num_col} by {cat_col}",
                        "subtitle": f"Computed live from {len(df_clean)} cleaned records",
                        "chart_type": c_type,
                        "category": "chat",
                        "x_label": cat_col,
                        "y_label": num_col,
                        "labels": [str(k) for k in grp.index],
                        "values": [round(float(v), 2) for v in grp.values],
                        "attributes": [cat_col, num_col],
                    }
            else:
                vc = df_clean[cat_col].value_counts().head(8)
                if len(vc) >= 2:
                    c_type = requested_type if requested_type in ("bar", "pie", "doughnut") else ("pie" if len(vc) <= 7 else "bar")
                    return {
                        "id": f"chat_chart_{uuid.uuid4().hex[:6]}",
                        "title": f"Record Breakdown by {cat_col}",
                        "subtitle": f"Top {len(vc)} categories",
                        "chart_type": c_type,
                        "category": "chat",
                        "x_label": cat_col,
                        "y_label": "Count",
                        "labels": [str(k) for k in vc.index],
                        "values": [int(v) for v in vc.values],
                        "attributes": [cat_col],
                    }
        elif mentioned_nums:
            num_col = mentioned_nums[0]
            s = pd.to_numeric(df_clean[num_col], errors="coerce").dropna()
            if s.nunique() <= 10 and len(s) >= 2:
                vc = s.value_counts().head(8)
                c_type = requested_type if requested_type in ("bar", "pie", "doughnut") else "pie"
                return {
                    "id": f"chat_chart_{uuid.uuid4().hex[:6]}",
                    "title": f"Distribution of {num_col}",
                    "subtitle": f"Value counts across {len(vc)} distinct values",
                    "chart_type": c_type,
                    "category": "chat",
                    "x_label": num_col,
                    "y_label": "Count",
                    "labels": [str(k) for k in vc.index],
                    "values": [int(v) for v in vc.values],
                    "attributes": [num_col],
                }
            elif len(s) >= 10:
                counts, bin_edges = np.histogram(s, bins=min(10, max(5, int(np.sqrt(len(s))))))
                bin_labels = [f"{bin_edges[i]:.1f}–{bin_edges[i+1]:.1f}" for i in range(len(counts))]
                return {
                    "id": f"chat_chart_{uuid.uuid4().hex[:6]}",
                    "title": f"{num_col} Distribution",
                    "subtitle": f"Median: {round(float(s.median()), 2)} • Mean: {round(float(s.mean()), 2)}",
                    "chart_type": "histogram",
                    "category": "chat",
                    "x_label": num_col,
                    "y_label": "Frequency",
                    "labels": bin_labels,
                    "values": [int(c) for c in counts],
                    "attributes": [num_col],
                }

    # 2. Match best pre-computed visualization from eda_summary["visualizations"]
    best_match = None
    best_score = -1
    for v in existing:
        score = 0
        if requested_type and v.get("chart_type") == requested_type:
            score += 4
        if "month" in q_lower and v.get("category") == "temporal":
            score += 5
        for attr in v.get("attributes", []):
            if str(attr).lower() in q_lower:
                score += 3
        if score > best_score:
            best_score = score
            best_match = v

    if best_match and best_score > 0:
        if requested_type and requested_type in ("bar", "pie", "line") and best_match.get("labels"):
            cloned = dict(best_match)
            cloned["chart_type"] = requested_type
            return cloned
        return best_match

    return existing[0] if existing else None


def _extract_insight_from_qa(question, answer):
    """
    InsightLens Baseline Extension:
    Extracts a structured, high-value insight card from a grounded Q&A interaction
    and organizes it dynamically into the findings gallery and topic hierarchy.
    """
    sys_prompt = (
        "You are an Insight Extraction Agent aligned with the InsightLens architecture.\n"
        "Given a user question and a verified data-backed answer, extract a single concise, high-value strategic insight card.\n"
        "STRICT RULES:\n"
        "- Do NOT use numbers like '1.' or labels like 'KEY FINDING' in the headline.\n"
        "- The headline must be an active journalistic sentence citing key figures.\n"
        "- Return ONLY a JSON object:\n"
        "{\n"
        '  "topic": "Domain Topic (e.g. Competitive Positioning, Market Share, Hardware Standards, Pricing Architecture, Model Performance)",\n'
        '  "headline": "Active headline capturing the core finding",\n'
        '  "narrative": "1-2 sentence grounded summary citing exact numbers from the answer",\n'
        '  "takeaway": "Actionable strategic decision or recommendation"\n'
        "}"
    )
    user_p = "USER QUESTION: {}\n\nDATA-BACKED ANSWER:\n{}".format(question, answer)
    try:
        raw = call_llm(system_prompt=sys_prompt, user_prompt=user_p, temperature=0.2, expect_json=True)
        card = json.loads(raw)
        if card.get("headline") and card.get("narrative"):
            import re
            hl = re.sub(r'^\d+[\.\)]\s*', '', card["headline"])
            hl = re.sub(r'^(?:KEY FINDING|MARKET LEADER|COMPARATIVE BENCHMARK)\s*[-—–:]\s*', '', hl, flags=re.IGNORECASE).strip()
            return {
                "topic": card.get("topic") or "Exploratory Finding",
                "headline": hl,
                "narrative": card["narrative"],
                "takeaway": card.get("takeaway", "Leverage this empirical metric for decision-making.")
            }
    except Exception:
        pass
    return None


if __name__ == "__main__":
    from llm_client import _detect_provider_config
    prov, burl, models, _ = _detect_provider_config()
    print("=" * 60)
    print(f"AutoAnalyst LLM Provider: {prov}")
    print(f"Base URL:                 {burl}")
    print(f"Active Model:             {models[0]}")
    print("AutoAnalyst Dashboard at: http://localhost:5000")
    print("=" * 60)
    app.run(debug=False, port=5000, threaded=True)
