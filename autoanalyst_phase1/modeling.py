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
from sklearn.preprocessing import LabelEncoder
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
    """One-hot encode categoricals, label-encode a categorical target if needed, and clean NaNs."""
    # Drop rows where target itself is missing
    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    X = pd.get_dummies(X, drop_first=True)

    # Impute any remaining NaNs in features
    for col in X.columns:
        if X[col].isnull().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(0)

    label_encoder = None
    if y.dtype == object or str(y.dtype) == "category":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y.astype(str))

    return X, y, label_encoder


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

    # ─── Defensive Self-Correction: Validate target_col vs problem_type ───
    y_raw = df[target_col].dropna()
    is_numeric = pd.api.types.is_numeric_dtype(y_raw)
    n_unique = y_raw.nunique()
    is_float = pd.api.types.is_float_dtype(y_raw)

    # If target is continuous but problem_type was specified as classification: auto-correct to regression!
    if problem_type == "classification" and is_numeric and (is_float or n_unique > 20):
        print(f"[Modeling Engine] Target '{target_col}' has continuous values ({n_unique} unique). Auto-correcting problem_type from 'classification' to 'regression'.")
        problem_type = "regression"
        remapped = []
        for m in (models_to_run or []):
            if m == "Logistic Regression":
                remapped.append("Linear Regression")
            elif m in REGRESSION_MODELS:
                remapped.append(m)
        models_to_run = remapped if remapped else list(REGRESSION_MODELS.keys())[:4]

    elif problem_type == "regression" and (not is_numeric or n_unique <= 10):
        print(f"[Modeling Engine] Target '{target_col}' has discrete classes ({n_unique} unique). Auto-correcting problem_type from 'regression' to 'classification'.")
        problem_type = "classification"
        remapped = []
        for m in (models_to_run or []):
            if m == "Linear Regression":
                remapped.append("Logistic Regression")
            elif m in CLASSIFICATION_MODELS:
                remapped.append(m)
        models_to_run = remapped if remapped else list(CLASSIFICATION_MODELS.keys())[:4]

    X, y, _ = prepare_features(df, target_col)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    model_registry = CLASSIFICATION_MODELS if problem_type == "classification" else REGRESSION_MODELS
    selected = models_to_run if models_to_run else list(model_registry.keys())

    results = {}
    skipped_models = []

    for name in selected:
        if name not in model_registry:
            continue
        model = model_registry[name]

        try:
            results[name] = _train_and_evaluate_one_model(
                name, model, X_train, X_test, y_train, y_test, problem_type
            )
        except Exception as e:
            err_str = str(e).lower()

            # ─── Self-Healing: Unknown label type continuous on a classifier ───
            if "unknown label type: continuous" in err_str:
                alt_name = "Linear Regression" if name == "Logistic Regression" else name
                if alt_name in REGRESSION_MODELS:
                    try:
                        print(f"[Modeling Self-Healing] Auto-switching '{name}' to Regressor for continuous target '{target_col}'...")
                        reg_model = REGRESSION_MODELS[alt_name]
                        results[alt_name] = _train_and_evaluate_one_model(
                            alt_name, reg_model, X_train, X_test, y_train, y_test, "regression"
                        )
                        problem_type = "regression"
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
                        reg_model = REGRESSION_MODELS[alt_name]
                        results[alt_name] = _train_and_evaluate_one_model(
                            alt_name, reg_model, X_train, X_test, y_train, y_test, "regression"
                        )
                        problem_type = "regression"
                        continue
                    except Exception as e_reg:
                        e = e_reg
            elif rec_action == "switch_to_classifier":
                alt_name = "Logistic Regression" if name in ("Linear Regression", "SVR", "LinearSVR") else name
                if alt_name in CLASSIFICATION_MODELS:
                    try:
                        print(f"[Recovery Agent] Executing recovery action '{rec_action}': switched '{name}' to Classifier '{alt_name}'.")
                        clf_model = CLASSIFICATION_MODELS[alt_name]
                        results[alt_name] = _train_and_evaluate_one_model(
                            alt_name, clf_model, X_train, X_test, y_train, y_test, "classification"
                        )
                        problem_type = "classification"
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

    # pick the best model among the ones that succeeded
    if problem_type == "classification":
        best_model = max(results, key=lambda m: results[m]["f1_score"])
    else:
        best_model = max(results, key=lambda m: results[m]["r2_score"])

    # feature importance for the winning model, if available (tree-based)
    feature_importance = None
    winning_model = model_registry[best_model]
    if hasattr(winning_model, "feature_importances_"):
        importances = winning_model.feature_importances_
        feature_importance = sorted(
            zip(X.columns.tolist(), [round(float(i), 4) for i in importances]),
            key=lambda x: x[1], reverse=True
        )[:10]

    return {
        "problem_type": problem_type,
        "target_col": target_col,
        "models_evaluated": list(results.keys()),
        "results": results,
        "best_model": best_model,
        "feature_importance": feature_importance,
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
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    base_model = model_registry[matched_name]
    try:
        model = clone(base_model)
    except Exception:
        model = base_model

    metrics = _train_and_evaluate_one_model(
        matched_name, model, X_train, X_test, y_train, y_test, problem_type
    )

    fi = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        fi = sorted(
            zip(X.columns.tolist(), [round(float(i), 4) for i in importances]),
            key=lambda x: x[1], reverse=True
        )[:5]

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
    from ingestion import load_dataset, profile_dataset
    from cleaning import execute_cleaning_plan
    from agents.cleaning_agent import generate_agent_cleaning_plan

    df = load_dataset("data/sample_datasets/breast_cancer_classification.csv")
    profile = profile_dataset(df)
    plan = generate_agent_cleaning_plan(profile)
    df_clean, _ = execute_cleaning_plan(df, plan)

    comparison = run_model_comparison(df_clean, target_col="diagnosis", problem_type="classification")
    print_model_comparison(comparison)