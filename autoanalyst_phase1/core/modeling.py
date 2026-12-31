"""
Modeling module — PLAIN CODE (scikit-learn), with Recovery Agent integration.

If an individual model fails during training/evaluation (e.g. a solver
convergence crash, an unexpected data type issue), the Recovery Agent is
invoked to decide whether to skip that model and continue with the
others, rather than crashing the whole comparison. This mirrors the same
pattern already used in cleaning.py.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
)

from core.column_utils import date_columns, infer_problem_type, is_identifier, parse_dates

# These compare distances or weights, so a column in lakhs would drown one in units.
NEEDS_SCALING = {"Logistic Regression", "Linear Regression", "KNN", "SVM"}
MAX_CATEGORIES = 50

CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True),
}

REGRESSION_MODELS = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "KNN": KNeighborsRegressor(),
    "SVM": SVR(),
}


def prepare_features(df: pd.DataFrame, target_col: str):
    """
    Turn the cleaned table into model inputs.

    Rows without a known target are dropped. ID columns are dropped (a model can only
    memorise them), dates become year/month/weekday, and text with too many distinct
    values is dropped instead of becoming hundreds of columns. Missing feature values
    are filled later, inside each model's pipeline, using training rows only.
    """
    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    for col in date_columns(X):
        parsed = parse_dates(X[col])
        X[f"{col}_year"], X[f"{col}_month"], X[f"{col}_weekday"] = (
            parsed.dt.year, parsed.dt.month, parsed.dt.weekday)
        X = X.drop(columns=[col])

    drop = []
    for col in X.columns:
        s = X[col]
        if s.nunique(dropna=True) <= 1 or is_identifier(col, s):
            drop.append(col)
        elif not pd.api.types.is_numeric_dtype(s) and s.nunique() > MAX_CATEGORIES:
            drop.append(col)
    X = X.drop(columns=drop)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns are left after removing IDs, constants and free text.")

    X = pd.get_dummies(X, drop_first=True).astype(float)

    label_encoder = None
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index)

    return X, y, label_encoder


def split_data(X, y, problem_type, test_size):
    """80/20 style split; for classes, keep the same class mix in both parts when possible."""
    stratify = None
    if problem_type == "classification":
        counts = pd.Series(y).value_counts()
        if counts.min() >= 2 and min(test_size, 1 - test_size) * len(y) >= len(counts):
            stratify = y
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)


def build_model(name, registry):
    """A fresh, unfitted copy, so simultaneous analyses never share a trained model."""
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if name in NEEDS_SCALING:
        steps.append(StandardScaler())
    return make_pipeline(*steps, clone(registry[name]))


def get_feature_importance(fitted, columns, top):
    importances = getattr(fitted[-1], "feature_importances_", None)
    if importances is None:
        return None
    pairs = zip(columns, [round(float(i), 4) for i in importances])
    return sorted(pairs, key=lambda x: x[1], reverse=True)[:top]


def _train_and_evaluate_one_model(name, model, X_train, X_test, y_train, y_test, problem_type):
    """Trains and evaluates a single model. May raise — caller handles recovery."""
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    if problem_type == "classification":
        return {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(y_test, preds, average="weighted", zero_division=0), 4),
            "f1_score": round(f1_score(y_test, preds, average="weighted", zero_division=0), 4),
        }
    else:
        r2_val = round(r2_score(y_test, preds), 4)
        return {
            "mae": round(mean_absolute_error(y_test, preds), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "r2_score": r2_val,
            "r2": r2_val,
        }


def run_model_comparison(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    models_to_run: list[str] | None = None,
    test_size: float = 0.2,
) -> dict:
    """
    Trains and evaluates candidate models with automated problem-type verification
    and self-healing error recovery.
    """
    from agents.recovery_agent import handle_error

    # ─── Self-correction: does the requested problem type fit the target's values? ───
    actual = infer_problem_type(df[target_col], problem_type)
    if actual != problem_type:
        print(f"[Modeling Engine] Target '{target_col}' does not fit '{problem_type}'. Using '{actual}'.")
        problem_type = actual
        swap = {"Logistic Regression": "Linear Regression"} if actual == "regression" else {"Linear Regression": "Logistic Regression"}
        registry = REGRESSION_MODELS if actual == "regression" else CLASSIFICATION_MODELS
        models_to_run = [m for m in (swap.get(m, m) for m in (models_to_run or [])) if m in registry] or list(registry)[:4]

    X, y, _ = prepare_features(df, target_col)
    X_train, X_test, y_train, y_test = split_data(X, y, problem_type, test_size)

    model_registry = CLASSIFICATION_MODELS if problem_type == "classification" else REGRESSION_MODELS
    selected = models_to_run if models_to_run else list(model_registry.keys())

    results = {}
    skipped_models = []
    fitted = {}

    for name in selected:
        if name not in model_registry:
            continue
        model = build_model(name, model_registry)

        try:
            results[name] = _train_and_evaluate_one_model(
                name, model, X_train, X_test, y_train, y_test, problem_type
            )
            fitted[name] = model
        except Exception as e:
            err_str = str(e).lower()

            # ─── Self-Healing: Unknown label type continuous on a classifier ───
            if "unknown label type: continuous" in err_str:
                alt_name = "Linear Regression" if name == "Logistic Regression" else name
                if alt_name in REGRESSION_MODELS:
                    try:
                        print(f"[Modeling Self-Healing] Auto-switching '{name}' to Regressor for continuous target '{target_col}'...")
                        reg_model = build_model(alt_name, REGRESSION_MODELS)
                        results[alt_name] = _train_and_evaluate_one_model(
                            alt_name, reg_model, X_train, X_test, y_train, y_test, "regression"
                        )
                        problem_type = "regression"
                        fitted[alt_name] = reg_model
                        continue
                    except Exception as e_reg:
                        e = e_reg

            # Real failure — invoke recovery agent
            context = {
                "model_name": name,
                "problem_type": problem_type,
                "n_features": X.shape[1],
                "n_train_samples": len(X_train),
            }
            decision = handle_error(stage=f"modeling:{name}", error=e, context=context)
            rec_action = decision.get("action", "skip_model")

            # Autonomous Recovery Execution:
            if rec_action in ("switch_to_regressor", "treat_as_categorical"):
                alt_name = "Linear Regression" if name in ("Logistic Regression", "SVC", "LinearSVC") else name
                if alt_name in REGRESSION_MODELS:
                    try:
                        print(f"[Recovery Agent] Executing recovery action '{rec_action}': switched '{name}' to Regressor '{alt_name}'.")
                        reg_model = build_model(alt_name, REGRESSION_MODELS)
                        results[alt_name] = _train_and_evaluate_one_model(
                            alt_name, reg_model, X_train, X_test, y_train, y_test, "regression"
                        )
                        problem_type = "regression"
                        fitted[alt_name] = reg_model
                        continue
                    except Exception as e_reg:
                        e = e_reg
            elif rec_action == "switch_to_classifier":
                alt_name = "Logistic Regression" if name in ("Linear Regression", "SVR", "LinearSVR") else name
                if alt_name in CLASSIFICATION_MODELS:
                    try:
                        print(f"[Recovery Agent] Executing recovery action '{rec_action}': switched '{name}' to Classifier '{alt_name}'.")
                        clf_model = build_model(alt_name, CLASSIFICATION_MODELS)
                        results[alt_name] = _train_and_evaluate_one_model(
                            alt_name, clf_model, X_train, X_test, y_train, y_test, "classification"
                        )
                        problem_type = "classification"
                        fitted[alt_name] = clf_model
                        continue
                    except Exception as e_clf:
                        e = e_clf

            # Gracefully log skipped model with Recovery Agent's reasoning
            skipped_models.append({
                "model": name,
                "error": str(e),
                "recovery_action": rec_action,
                "recovery_reason": decision.get("reason", "Model skipped as safe default."),
            })

    if not results:
        # Every single model failed — this IS a fatal condition the
        # pipeline genuinely cannot work around silently. Raise clearly
        # rather than crashing on a confusing max()-on-empty-dict error.
        raise RuntimeError(
            f"All {len(selected)} model(s) failed during training. "
            f"Skipped models: {skipped_models}"
        )

    # If recovery switched the problem type midway, only compare like with like.
    metric = "f1_score" if problem_type == "classification" else "r2_score"
    results = {name: m for name, m in results.items() if metric in m}

    # What would a "model" that ignores every feature score? Anything near this is useless.
    dummy = DummyClassifier(strategy="most_frequent") if problem_type == "classification" else DummyRegressor()
    baseline = _train_and_evaluate_one_model("Baseline", dummy, X_train, X_test, y_train, y_test, problem_type)

    # pick the best model among the ones that succeeded
    best_model = max(results, key=lambda m: results[m][metric])
    if problem_type == "classification":
        useful = results[best_model]["f1_score"] >= baseline["f1_score"] + 0.05
    else:
        useful = results[best_model]["r2_score"] >= 0.2

    warning = None
    if not useful:
        warning = (f"No model predicts '{target_col}' reliably from these columns: the best one is barely "
                   "better than guessing. Do not use it for decisions.")
    elif len(X_test) < 30:
        warning = (f"Scores come from only {len(X_test)} test rows, so they could change a lot with more data.")

    feature_importance = get_feature_importance(fitted[best_model], X.columns.tolist(), 10)

    return {
        "problem_type": problem_type,
        "target_col": target_col,
        "models_evaluated": list(results.keys()),
        "results": results,
        "best_model": best_model,
        "feature_importance": feature_importance,
        "baseline": baseline,
        "useful": bool(useful),
        "warning": warning,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "skipped_models": skipped_models,
    }


def train_single_model(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    model_name: str,
    test_size: float = 0.2,
) -> dict | None:
    """Train and evaluate a specific model on-demand."""
    model_registry = CLASSIFICATION_MODELS if problem_type == "classification" else REGRESSION_MODELS

    matched_name = None
    query = model_name.strip().lower()

    aliases = {
        "knn": "KNN",
        "k-nearest": "KNN",
        "k nearest": "KNN",
        "kneighbors": "KNN",
        "random forest": "Random Forest",
        "rf": "Random Forest",
        "gradient boosting": "Gradient Boosting",
        "gb": "Gradient Boosting",
        "gbm": "Gradient Boosting",
        "xgboost": "Gradient Boosting",
        "xgb": "Gradient Boosting",
        "logistic": "Logistic Regression",
        "logistic regression": "Logistic Regression",
        "linear": "Linear Regression",
        "linear regression": "Linear Regression",
        "svm": "SVM",
        "svc": "SVM",
        "svr": "SVM",
        "support vector": "SVM",
        "decision tree": "Decision Tree",
        "tree": "Decision Tree",
        "dt": "Decision Tree",
    }

    for alias, canonical in aliases.items():
        if alias in query:
            if canonical in model_registry:
                matched_name = canonical
                break

    if not matched_name:
        for reg_name in model_registry:
            if reg_name.lower() in query or query in reg_name.lower():
                matched_name = reg_name
                break

    if not matched_name or matched_name not in model_registry:
        return None

    X, y, _ = prepare_features(df, target_col)
    X_train, X_test, y_train, y_test = split_data(X, y, problem_type, test_size)

    model = build_model(matched_name, model_registry)
    metrics = _train_and_evaluate_one_model(
        matched_name, model, X_train, X_test, y_train, y_test, problem_type
    )

    fi = get_feature_importance(model, X.columns.tolist(), 5)

    return {
        "model_name": matched_name,
        "metrics": metrics,
        "feature_importance": fi,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def print_model_comparison(comparison: dict) -> None:
    print(f"Problem type: {comparison['problem_type']}")
    print(f"Train/test size: {comparison['train_size']} / {comparison['test_size']}")
    print("\nModel comparison:")
    for model, metrics in comparison["results"].items():
        marker = " <-- BEST" if model == comparison["best_model"] else ""
        print(f"  - {model}: {metrics}{marker}")

    if comparison.get("skipped_models"):
        print("\nModels skipped after Recovery Agent intervention:")
        for skip in comparison["skipped_models"]:
            print(f"  - {skip['model']}: {skip['recovery_reason']}")

    if comparison["feature_importance"]:
        print("\nTop features (winning model):")
        for feat, imp in comparison["feature_importance"][:5]:
            print(f"  - {feat}: {imp}")


if __name__ == "__main__":
    from core.ingestion import load_dataset, profile_dataset
    from core.cleaning import execute_cleaning_plan
    from agents.cleaning_agent import generate_agent_cleaning_plan

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_agent_cleaning_plan(profile)
    df_clean, _ = execute_cleaning_plan(df, plan)

    comparison = run_model_comparison(df_clean, target_col="diagnosis", problem_type="classification")
    print_model_comparison(comparison)