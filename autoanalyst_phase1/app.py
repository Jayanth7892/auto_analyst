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
from werkzeug.utils import secure_filename

from core.ingestion import load_dataset, profile_dataset
from core.cleaning import execute_cleaning_plan, observed_values
from agents.cleaning_agent import generate_agent_cleaning_plan
from core.eda import compute_eda_summary
from agents.insight_agent import generate_insights
from agents.organization_agent import organize_insights
from core.modeling import (
    run_model_comparison, train_single_model,
    CLASSIFICATION_MODELS, REGRESSION_MODELS,
)
from agents.model_explanation_agent import generate_model_explanation
from agents.strategy_agent import generate_strategy
from core.llm_client import LLMRateLimitError, call_llm
from core.column_utils import infer_problem_type
from core.grounding import find_ungrounded, find_wrong_ratios
from core.safe_eval import columns_tested, match_values, safe_eval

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
    safe_name = file_id + "_" + (secure_filename(file.filename) or "upload.csv")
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
    if target_col == "__auto__":
        target_col = None       # user left it open: the Strategy Agent decides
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
            user_target = target_col
            target_col = user_target or strategy["target_column"]
            # The agent judged its own target; a user's different target is checked from its values.
            problem_type = infer_problem_type(
                df[target_col], problem_type or (strategy["problem_type"] if target_col == strategy["target_column"] else None))
            if not models_to_run and target_col == strategy["target_column"]:
                swap = ({"Logistic Regression": "Linear Regression"} if problem_type == "regression"
                        else {"Linear Regression": "Logistic Regression"})
                models_to_run = [swap.get(m, m) for m in strategy.get("models", [])]
            test_size = round(1 - strategy.get("train_test_split", 0.8), 2)
            strategy_result = {
                "mode": "auto",
                "decided_by": "user" if user_target else strategy.get("decided_by"),
                "test_size": test_size,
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
                aligned = infer_problem_type(df[target_col], problem_type)
                if aligned != problem_type:
                    print(f"[Strategy Alignment] Target '{target_col}' does not fit '{problem_type}'. Using '{aligned}'.")
                    problem_type = aligned
                    swap = {"Logistic Regression": "Linear Regression"} if aligned == "regression" else {"Linear Regression": "Logistic Regression"}
                    models_to_run = [swap.get(m, m) for m in (models_to_run or [])]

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
        df_clean, cleaning_log = execute_cleaning_plan(df, plan, target_col=target_col)
        job["df_clean"] = df_clean
        job["imputed_rows"] = cleaning_log["imputed_rows"]
        job["df_facts"] = observed_values(df_clean, cleaning_log)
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
        eda_summary = compute_eda_summary(job["df_facts"], target_col=target_col, raw_missing=cleaning_log["missing_before"])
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
        organization = organize_insights(insights, list(df_clean.columns), use_llm=True)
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
    return infer_problem_type(df_clean[target_col])


def _training_frame(job, target_col):
    """Cleaned data with filled-in TARGET values blanked again, so models never learn invented answers."""
    df = job["df_clean"]
    rows = (job.get("imputed_rows") or {}).get(target_col)
    if rows:
        df = df.copy()
        df.loc[df.index.intersection(rows), target_col] = np.nan
    return df


def _run_full_modeling_for_job(job, target_col=None, problem_type=None, models_to_run=None):
    """Run full ML model comparison + explanation on-demand for an existing completed job."""
    df_clean = job.get("df_clean")
    if df_clean is None or df_clean.empty:
        raise ValueError("Cleaned dataset is no longer in memory.")

    test_size = job.get("test_size", 0.2)
    strategy = {}
    if not target_col or target_col == "__auto__":
        # Judge the values as uploaded, not the ones cleaning filled in
        profile = profile_dataset(job.get("df_facts", df_clean))
        strategy = generate_strategy(profile)
        test_size = round(1 - strategy.get("train_test_split", 0.8), 2)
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

    model_comparison = run_model_comparison(
        _training_frame(job, target_col),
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
    job["test_size"] = test_size
    job["result"]["modeling"] = model_comparison
    job["result"]["strategy"] = {
        "mode": "on_demand",
        "decided_by": strategy.get("decided_by", "user"),
        "reasoning": strategy.get("reasoning", ""),
        "test_size": test_size,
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
                        metric = "f1_score" if problem_type == "classification" else "r2_score"
                        best = result["modeling"].get("best_model")
                        if m_metrics.get(metric, -9) > result["modeling"]["results"].get(best, {}).get(metric, -9):
                            result["modeling"].update({
                                "best_model": m_name, "feature_importance": res.get("feature_importance"),
                                "explanation": "{} was trained on request and now scores best ({} = {}).".format(
                                    m_name, metric, m_metrics[metric]),
                            })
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


def _describe_columns(cols, df_clean):
    """Short plain facts about a column, for explaining what it means (not for analysing it)."""
    lines = []
    for col in cols:
        s = df_clean[col].dropna()
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            values = "numbers from {:g} to {:g}".format(s.min(), s.max()) if len(s) else "no values"
        else:
            values = "values such as " + ", ".join(str(v)[:40] for v in sorted(s.unique(), key=str)[:10])
        lines.append("  - '{}': {}".format(col, values))
    return "COLUMN THE USER IS TALKING ABOUT:\n" + "\n".join(lines)


def _plan_chat_answer(question, df_clean, history, modeling, column_notes):
    """
    Work out what the user really wants before answering, using the conversation so far:
      meaning - asks what a column means, or tells us what it means
      data  - needs a number from the dataset (returns a pandas expression to compute it)
      model - about predicting something or comparing ML models (returns the target column)
      talk  - greeting, definition, or an explanation of something already said
    """
    plan = {"intent": "talk", "question": question, "expression": None, "target": None, "columns": []}
    if df_clean is None:
        return plan
    # numbers stay numbers here: shown as "4", the LLM would search a number column for the text '4'
    columns = {str(c): [v if isinstance(v, (int, float)) else str(v)[:40] for v in df_clean[c].dropna().unique()[:4].tolist()]
               for c in df_clean.columns[:40]}
    trained = ("Models already trained to predict '{}': {}".format(modeling.get("target_col"), list(modeling["results"]))
               if modeling.get("results") else "No ML models trained yet.")
    system = (
        "You plan how to answer a question about a dataset. Users write casually and make spelling mistakes; "
        "work out what they mean, using the conversation for follow-ups like 'why?' or 'and for women?'.\n"
        "Columns with sample values: " + json.dumps(columns, ensure_ascii=False) + "\n" + trained + "\n"
        + ("What the user said columns mean: " + json.dumps(column_notes, ensure_ascii=False) + "\n" if column_notes else "") + "\n"
        "Return JSON: {\"intent\": \"meaning\"|\"data\"|\"model\"|\"talk\", \"question\": \"the question rewritten to stand alone\", "
        "\"expression\": string or null, \"target\": string or null, \"topic\": \"2-3 plain words naming the subject, such as Passenger Age or Family Size; never a statistic word such as distribution, percentage, average or analysis\", "
        "\"columns\": [columns whose meaning is discussed], \"user_definition\": string or null}\n"
        "- meaning: the user asks what a column or its codes mean or show, OR tells or corrects you about what a column means, "
        "even as a statement with no question ('here X means Y', 'the X column shows Y'). Never choose data for these. "
        "Fill columns. In user_definition put the meaning only if the user states one, not if they only ask.\n"
        "- data: the answer is a figure, ranking, comparison or list from the data. Give ONE pandas expression over `df` "
        "(only df, pd, np; no imports or assignments) returning everything needed for a complete answer, for example every "
        "group's value and not just the winner. "
        "When comparing how often something happens between groups, use sum, count and mean of the 0/1 "
        "column, e.g. df.groupby('g')['y'].agg(['sum','count','mean']), or for one subset "
        "df[df['age'] < 12]['y'].agg(['sum','count','mean']). For shares of a category use "
        "df['g'].value_counts() or value_counts(normalize=True). "
        "Write values exactly as in the samples: numbers without quotes, text in quotes. "
        "For a question about months in general (wettest month, busiest month), group by calendar month over all years "
        "together with .dt.month, not by each month of each year, unless the user asks about a specific year.\n"
        "- model: about prediction, machine learning, accuracy, or which ML model/algorithm is best. In target, give the column "
        "the user clearly asks to predict, otherwise null. Never choose a target yourself. "
        "If 'model' means a product in this dataset (phone model, car model), the intent is data.\n"
        "- talk: greetings, thanks, meanings of terms, general advice."
    )
    recent = "\n".join("{}: {}".format(h["role"], h["text"][:500]) for h in history[-6:])
    try:
        parsed = json.loads(call_llm(
            system_prompt=system,
            user_prompt=("CONVERSATION SO FAR:\n" + recent + "\n\n" if recent else "") + "NEW QUESTION: " + question,
            temperature=0.0, expect_json=True))
        if parsed.get("intent") in ("meaning", "data", "model", "talk"):
            plan["intent"] = parsed["intent"]
        plan["question"] = str(parsed.get("question") or question)
        if parsed.get("target") in df_clean.columns:
            plan["target"] = parsed["target"]
        plan["expression"] = parsed.get("expression")
        plan["columns"] = [c for c in (parsed.get("columns") or []) if c in df_clean.columns][:5]
        if plan["intent"] == "meaning" and len(plan["columns"]) == 1 and parsed.get("user_definition"):
            column_notes[plan["columns"][0]] = str(parsed["user_definition"])[:200]
        plan["topic"] = str(parsed.get("topic") or "")[:40]
    except Exception as e:
        print(f"[Chat] Planning failed ({e}); answering from existing results.")
    return plan


def _run_data_query(expr, df_clean, question):
    """
    Execute the planned pandas expression safely and describe the result for the chat LLM.
    A failing expression is sent back once with its error. Returns (text, succeeded).
    """
    for attempt in range(2):
        if not expr or len(expr) > 600:
            break
        try:
            expr, not_found = match_values(expr, df_clean)
            text = _format_query_result(expr, safe_eval(expr, df_clean))
            tested = columns_tested(expr, df_clean)
            if tested:
                known = df_clean.dropna(subset=tested)
                text_known = _format_query_result(expr, safe_eval(expr, known))
                if text_known != text:
                    text = (text_known + "\nNOTE (tell the user briefly): based only on the {} of {} rows where {} is known; "
                            "the other {} are empty.").format(
                                len(known), len(df_clean), " and ".join(tested), len(df_clean) - len(known))
            if not_found:
                text += "\nNOTE (tell the user): " + "; ".join(not_found[:3]) + "."
            return text, True
        except Exception as e:
            print(f"[Chat] Data query failed: {expr} -> {type(e).__name__}: {e}")
            if attempt:
                break
            try:
                expr = json.loads(call_llm(
                    system_prompt=("Fix this pandas expression over `df`. One expression only: df, pd, np; no imports or "
                                   "assignments. Prefer simple forms such as df.groupby('a')['b'].agg(['sum','count','mean']). "
                                   'Return JSON: {"expression": "..."}'),
                    user_prompt="Question: {}\nColumns: {}\nExpression: {}\nError: {}".format(
                        question, {str(c): str(t) for c, t in df_clean.dtypes.items()}, expr, e),
                    temperature=0.0, expect_json=True)).get("expression")
            except Exception:
                break
    return ("The figure for this question could not be computed this time. Do not claim the dataset lacks it; "
            "say the calculation did not work and suggest rephrasing the question."), False


def _format_query_result(expr, res):
    note = ""
    original = res
    if isinstance(res, pd.Series) and {"sum", "count", "mean"} <= set(res.index):
        res = res.to_frame().T
    if isinstance(res, pd.DataFrame):
        res = res.copy()
        if "mean" in res.columns and {"sum", "count"} <= set(res.columns) and res["mean"].between(0, 1).all():
            res["percent"] = (res["mean"] * 100).round(1)       # share of the group, in the form people read
            res = res.drop(columns="mean").rename(columns={"sum": "how_many", "count": "group_size"})
            note = "\n(percent = how_many out of group_size)"
        res = res.head(30).round(3).to_string()
    elif isinstance(res, pd.Series):
        if len(res) and pd.api.types.is_float_dtype(res) and res.between(0, 1).all() and abs(res.sum() - 1) < .01:
            res, note = (res * 100).round(1), "\n(values are percent of the total)"
        res = res.head(30).to_string(float_format=lambda v: "{:g}".format(round(v, 3)) if abs(v) < 1e5 else "{:.2f}".format(v))
    elif isinstance(res, (float, np.floating)):
        res = round(float(res), 4)
    if not note:
        # 0.506 and 50.6% are the same figure; list both so the number check accepts either
        cells = np.ravel(original.to_numpy() if isinstance(original, (pd.Series, pd.DataFrame)) else [original])[:120]
        shares = dict.fromkeys(float(v) for v in cells if isinstance(v, (float, np.floating)) and 0 < v < 1)
        if shares:
            note = "\n(if these are shares or averages of a yes/no column, write them as percentages: {})".format(
                ", ".join("{:.3f} = {:.1f}%".format(v, v * 100) for v in list(shares)[:30]))
    return "ANSWER COMPUTED FROM THE DATA FOR THIS QUESTION (use this first)\nquery: {}\nresult:\n{}{}".format(
        expr, str(res)[:3000], note)


def _describe_models(mod):
    """Model results in the units people read: 83.3%, not 0.8333."""
    is_class = mod.get("problem_type") == "classification"
    def line(m):
        if is_class:
            return "correct {:.1f}% of the time (accuracy), F1 {:.1f}%".format(m["accuracy"] * 100, m["f1_score"] * 100)
        return "R2 = {:.3f} (explains {:.1f}% of the variation), typical error (MAE) {}".format(
            m["r2_score"], m["r2_score"] * 100, m["mae"])
    out = ["TRAINED MODELS predicting '{}' ({}), tested on {} unseen rows:".format(
        mod.get("target_col"), mod.get("problem_type"), mod.get("test_size"))]
    key = "f1_score" if is_class else "r2_score"
    for name, m in sorted(mod["results"].items(), key=lambda kv: kv[1].get(key, -9), reverse=True):
        out.append("  - {}: {}{}".format(name, line(m), "  <-- BEST" if name == mod.get("best_model") else ""))
    if mod.get("baseline"):
        out.append("  - For comparison, guessing without any features: " + line(mod["baseline"]))
    if mod.get("feature_importance"):
        out.append("What the best model relies on most (share of importance): " + ", ".join(
            "{} {:.1f}%".format(f, i * 100) for f, i in mod["feature_importance"][:6]))
    if mod.get("warning"):
        out.append("WARNING (tell the user): " + mod["warning"])
    return "\n".join(out)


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
    df_clean = job.get("df_facts")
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
        context_parts.append("NOTE: filled-in values are used only as model inputs. All statistics here use the "
                             "original values, and rows with a missing target are never used for training.")

    # EDA highlights
    eda = result.get("eda", {})
    if eda.get("correlations", {}).get("top_pairs"):
        top_corr = eda["correlations"]["top_pairs"][:5]
        corr_lines = ["  - {} <-> {}: {}".format(a, b, v) for a, b, v in top_corr]
        context_parts.append("TOP CORRELATIONS:\n" + "\n".join(corr_lines))

    if eda.get("target_correlations_strongest"):
        strong = eda["target_correlations_strongest"][:5]
        strong_lines = ["  - {}: r={}".format(col, val) for col, val in strong]
        pos = eda.get("target_positive_class")
        context_parts.append("STRONGEST PREDICTORS of target" + (" = '{}' (positive r means more '{}')".format(pos, pos) if pos else "") + ":\n" + "\n".join(strong_lines))

    if eda.get("missing_summary"):
        context_parts.append("MISSING VALUES BEFORE CLEANING:\n" + "\n".join(
            "  - {}: {} missing ({}%)".format(c, m["count"], m["pct"]) for c, m in list(eda["missing_summary"].items())[:15]))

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
            f"  Peak: {ts['peak_period']} ({ts['peak_value']}) | Low: {ts['low_period']} ({ts['low_value']}) | First vs last period only: {ts['overall_change_pct']:+.1f}%\n"
            f"  Breakdown: {ts_pairs}"
        )

    # Group-by insights (which category performs best/worst)
    group_insights = eda.get("group_by_insights", [])
    if group_insights:
        grp_lines = []
        for g in group_insights[:8]:
            grp_lines.append(
                "  - By '{}': '{}' has highest avg {} ({}) vs '{}' lowest ({}){}".format(
                    g["categorical_column"], g["best_category"], g["numeric_column"],
                    g["best_mean"], g["worst_category"], g["worst_mean"],
                    " — {}% higher".format(g["difference_pct"]) if g.get("difference_pct") is not None else "")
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
        # Columns like names or ticket numbers have a different value on every row: useless here and very long
        cat_cols = [c for c in df_clean.select_dtypes(exclude=[np.number]).columns if df_clean[c].nunique() <= 60]
        if cat_cols:
            cat_lines = []
            for col in cat_cols[:8]:
                vc = df_clean[col].value_counts()
                top_items = vc.head(12)
                parts = ["{}: {} ({:.1f}%)".format(k, v, (v / len(df_clean)) * 100) for k, v in top_items.items()]
                cat_lines.append("  - '{}' (total {} unique): {}".format(col, len(vc), ", ".join(parts)))
            context_parts.append("CATEGORICAL BREAKDOWNS & MARKET SHARE:\n" + "\n".join(cat_lines))

    # Insights (already computed by Insight Agent)
    insights = result.get("insights", [])
    if insights:
        insight_lines = ["  - {}: {}".format(ins.get("headline", ""), ins.get("narrative", "")) for ins in insights[:7]]
        context_parts.append("AI-GENERATED INSIGHTS:\n" + "\n".join(insight_lines))

    mod = result.get("modeling", {})

    # ── LIVE ON-DEMAND COMPUTATIONS TRIGGERED BY USER CHAT ──
    target_col = job.get("target_col") or result.get("strategy", {}).get("target_column")
    if target_col == "__none__":
        target_col = None
    problem_type = job.get("problem_type") or result.get("strategy", {}).get("problem_type", "classification")
    test_size = job.get("test_size", 0.2)

    general_context, context_parts = context_parts, []
    history = job.setdefault("chat_history", [])
    column_notes = job.setdefault("column_notes", {})       # what the user told us columns mean
    plan = _plan_chat_answer(question, df_clean, history, mod, column_notes)
    full_question = plan["question"]
    modeling_updated = False
    target_note = ""

    # 1. Model questions: train now if nothing suitable has been trained yet
    if plan["intent"] == "model" and df_clean is not None:
        wanted = plan["target"]
        if not mod.get("results") or (wanted and wanted != mod.get("target_col")):
            try:
                mod = _run_full_modeling_for_job(job, target_col=wanted)
                modeling_updated = True
                context_parts.append("Models were trained just now for this question.")
                if not wanted:
                    # Added by code, not left to the LLM, so an assumed target is never hidden from the user
                    target_note = "\n\nYou didn't say what to predict, so I chose **{}**. {} You can ask me to predict another column.".format(
                        mod["target_col"], result["strategy"].get("reasoning", "")).replace("  ", " ")
            except Exception as me:
                context_parts.append("MODEL TRAINING FAILED: {}. Explain this simply.".format(me))
        if mod.get("results"):
            target_col, problem_type = mod["target_col"], mod["problem_type"]
            notes = _check_and_train_requested_models(
                full_question, _training_frame(job, target_col), target_col, problem_type, test_size, result)
            if notes:
                mod, modeling_updated = result["modeling"], True
    explaining = plan["intent"] == "meaning" and bool(plan["columns"])
    if explaining:
        context_parts.append(_describe_columns(plan["columns"], df_clean))
    if column_notes:
        context_parts.append("WHAT THE USER SAID COLUMNS MEAN:\n" + "\n".join(
            "  - {}: {}".format(c, m) for c, m in column_notes.items()))
    if mod.get("results") and not explaining:
        context_parts.append(_describe_models(mod))
    answered = plan["intent"] == "model" and bool(mod.get("results"))

    # 2. Targeted entity search for words mentioned in the question (e.g. brand names, categories like Samsung vs Apple)
    entity_stats = _find_query_entity_stats(full_question, df_clean) if plan["intent"] == "data" else None
    if entity_stats:
        context_parts.append(entity_stats)

    # 3. Compute the exact figure the user asked for
    if plan["intent"] == "data":
        data_calc_note, answered = _run_data_query(plan["expression"], df_clean, full_question)
        context_parts.append(data_calc_note)

    # 4. Live visualization generation/matching if user asks for a chart/graph
    chat_chart = None if explaining else _generate_chat_chart(full_question, df_clean, result)
    if chat_chart:
        context_parts.append(
            "GENERATED VISUALIZATION ATTACHED TO THIS RESPONSE: '{}' (type={}, labels={}, values={})".format(
                chat_chart.get("title"), chat_chart.get("chart_type"),
                chat_chart.get("labels", [])[:12], chat_chart.get("values", [])[:12]
            )
        )

    # Once the exact answer is computed, the rest of the analysis only adds cost, delay and distraction.
    background = general_context[:2] if answered or explaining else general_context
    full_context = "\n\n".join(background + context_parts)

    system_prompt = (
        "You are AutoAnalyst, a friendly data expert chatting with someone who knows nothing about statistics or "
        "machine learning. Talk like a helpful person, not like a report.\n\n"
        "HOW TO ANSWER:\n"
        "- Answer the question in the first sentence, directly. Bold the key answer with **double asterisks**.\n"
        "- Then say why, or what it means in real life, in one to three short sentences.\n"
        "- Match the length to the question: a simple question gets one to three sentences. Never exceed about 120 words "
        "unless the user asks for detail.\n"
        "- Use everyday words. If a technical term is needed, explain it in the same sentence.\n"
        "- Use '- ' bullets only to compare three or more things. No headings, no tables, no numbered lists, and no labels "
        "such as 'Core Finding', 'Key Evidence' or 'Takeaway'.\n"
        "- Leave out facts the user did not ask about. Give advice only if asked.\n"
        "- Say what columns and codes mean in words when it is obvious (Survived = 1 means the person survived).\n"
        "- If useful, end with one short follow-up question as a plain sentence, not a bullet. Only offer what you "
        "can do: figures, comparisons and charts from this data, or comparing ML models. You cannot predict for one new "
        "person or item.\n\n"
        "ACCURACY:\n"
        "- Every figure about this dataset must come from the DATA below. Round naturally (83.3%, 1.22 million). Do not "
        "calculate new figures.\n"
        "- Compare groups by their percentages, not raw counts, because groups differ in size. Never write 'twice as likely', "
        "'half' or similar unless that ratio is given; state both percentages instead.\n"
        "- If the data below cannot answer the question, say so simply and say what you can answer instead.\n"
        "- Two things being related does not prove one causes the other. The data shows what happened, not why: never present "
        "your own reason as a fact or as 'likely'.\n"
        "- Do not merge several groups into a rough range such as '50-60%'; quote the groups separately.\n"
        "- For greetings or general questions, just reply naturally.\n\n"
        + ("THIS MESSAGE IS ABOUT WHAT A COLUMN MEANS. Reply in one to three short sentences and no bullets:\n"
           "- If the user told you the meaning, first say whether they are right. If only partly right, politely give the exact "
           "meaning, and name the other column that holds the rest if there is one.\n"
           "- Say it in everyday words with one small example of how to read a value.\n"
           "- Give no averages, percentages, comparisons or findings, and do not repeat statistics from earlier messages.\n"
           "- If the meaning is only a guess from the column name, say so and ask the user to confirm.\n\n" if explaining else "")
        + "DATA:\n" + full_context
    )
    recent = "\n".join("{}: {}".format(h["role"], h["text"][:600]) for h in history[-6:])
    user_prompt = ("CONVERSATION SO FAR:\n" + recent + "\n\n" if recent else "") + "USER: " + question

    try:
        answer = call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            expect_json=False,
        )

        # Same number check as the Insight Agent: one correction, then an honest label.
        evidence = full_context + "\n" + user_prompt
        unverified = find_ungrounded(answer, evidence) + find_wrong_ratios(answer)
        if unverified:
            retry = call_llm(
                system_prompt=system_prompt,
                user_prompt=("{}\n\nYour previous answer was:\n{}\n\nThese figures or claims are not supported by the data: {}. "
                             "Rewrite the answer without them, keeping the correct figures, in the same friendly style, and do not mention this correction.").format(user_prompt, answer, ", ".join(unverified)),
                temperature=0.0,
            )
            retry_unverified = find_ungrounded(retry, evidence) + find_wrong_ratios(retry)
            if len(retry_unverified) < len(unverified):
                answer, unverified = retry, retry_unverified
        if unverified:
            answer += "\n\nNote: these figures could not be verified against the data: " + ", ".join(dict.fromkeys(unverified))

        # ── InsightLens Architecture Alignment: Insight Extraction & Organization Agents ──
        # In InsightLens, each Q&A turn extracts a discrete insight card into the views and updates the Topic Tree & Minimap.
        new_insight = None
        answer += target_note
        history += [{"role": "user", "text": question}, {"role": "assistant", "text": answer}]
        del history[:-12]
        # Small talk is not a finding; only save answers that came from the data or a model.
        if answered and not unverified and re.search(r"\d", answer):
            new_insight = _extract_insight_from_answer(answer, plan.get("topic"))
        if new_insight and find_ungrounded(
                " ".join(str(v) for v in new_insight.values()), evidence):
            new_insight = None      # never save an unverified figure to the gallery
        organization = None
        if new_insight:
            if df_clean is not None:
                q_l = question.lower()
                # The computed query names the columns exactly, even when the user did not ("under 18" -> Age)
                query = str(plan.get("expression") or "") if plan["intent"] == "data" else ""
                queried_cols = [
                    str(c) for c in df_clean.columns
                    if re.search(r"(?<!\w)" + re.escape(str(c)) + r"(?!\w)", query) or str(c).lower() in q_l or str(c).lower().replace("_", " ") in q_l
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
            "unverified_numbers": unverified,
            "chart": chat_chart,
            "new_insight": new_insight,
            "organization": organization or job["result"].get("organization"),
            "visualizations": job["result"].get("visualizations", []),
            "total_insights": len(job["result"].get("insights", [])),
            "modeling": job["result"].get("modeling") if modeling_updated else None,
            "strategy": job["result"].get("strategy") if modeling_updated else None,
        })
    except Exception as e:
        print(f"[Chat] Failed: {type(e).__name__}: {str(e)[:300]}")
        if isinstance(e, LLMRateLimitError):
            message = "The AI service has reached its usage limit for now. Please try again in a few minutes."
        else:
            message = "Sorry, something went wrong while answering that. Please try asking again."
        return jsonify({"answer": message})


def _generate_chat_chart(question, df_clean, result):
    """
    If the user asks for a chart/graph/visualization in chat (e.g. 'show monthly sales bar chart',
    'pie chart of region'), either match a pre-computed dataset visualization or build one dynamically
    from df_clean.
    """
    q_lower = question.lower()
    vis_triggers = ["chart", "graph", "plot", "visual", "bar", "pie", "donut", "doughnut", "line", "histogram", "scatter", "monthly", "trend"]
    if not any(re.search(r"\b" + t + r"s?\b", q_lower) for t in vis_triggers):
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


def _extract_insight_from_answer(answer, topic):
    """
    InsightLens-style extraction: turn a verified chat answer into a gallery card.
    The card reuses the answer's own words, so nothing new can be introduced and the
    user does not wait for another LLM call.
    """
    text = answer.replace("\u202f", " ").replace("\u00a0", " ")
    sentences = [x.strip(" -") for x in re.split(r"(?<=[.!?])\s+|\n+", text.replace("**", "")) if x.strip(" -")]
    findings = [x for x in sentences if not x.endswith("?")]
    if not findings:
        return None
    return {
        "topic": topic or "Chat Finding",
        "topic_label": topic or "",       # names a new topic if no existing one fits
        "headline": findings[0].rstrip("."),
        "narrative": " ".join(findings[1:4]) or findings[0],
        "takeaway": "",
    }


if __name__ == "__main__":
    from core.llm_client import _detect_provider_config
    prov, burl, models, _ = _detect_provider_config()
    print("=" * 60)
    print(f"AutoAnalyst LLM Provider: {prov}")
    print(f"Base URL:                 {burl}")
    print(f"Active Model:             {models[0]}")
    print("AutoAnalyst Dashboard at: http://localhost:5000")
    print("=" * 60)
    app.run(debug=False, port=5000, threaded=True)
