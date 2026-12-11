from pathlib import Path
from datetime import datetime, timezone
import json
import os
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data_preprocessing import FEATURES, TARGET, load_or_create_data

MODEL_PATH = Path("models/student_model.joblib")
METRICS_PATH = Path("reports/model_metrics.json")
MLFLOW_DIR = Path("mlruns")
MLFLOW_DB_PATH = MLFLOW_DIR / "mlflow.db"
EXPERIMENT_NAME = "student-performance-mlops"


def _metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(p),
        "recall_weighted": float(r),
        "f1_weighted": float(f),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
    }


def _configure_mlflow():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    artifacts_dir = (MLFLOW_DIR / "artifacts").resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifacts_dir.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def train_and_register(data_path="data/student_data.csv", compare_current=True):
    """Train candidate pipelines, log to MLflow, and promote if F1 does not regress."""
    df = load_or_create_data(data_path)
    X, y = df[FEATURES], df[TARGET]
    if len(df) < 10:
        raise ValueError("Training requires at least 10 valid rows.")
    if y.nunique() < 2:
        raise ValueError("Training requires at least two performance categories.")

    test_count = max(int(round(len(df) * 0.2)), y.nunique())
    can_stratify = y.value_counts().min() >= 2 and test_count >= y.nunique() and (len(df) - test_count) >= y.nunique()
    stratify = y if can_stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    candidates = {
        "random_forest": Pipeline([
            ("preprocess", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=180, max_depth=10, random_state=42,
                class_weight="balanced"
            ))
        ]),
        "logistic_regression": Pipeline([
            ("preprocess", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=1500, class_weight="balanced"
            ))
        ])
    }

    _configure_mlflow()
    results = {}
    best_name, best_model, best_metrics = None, None, None
    input_example = X_train.head(3).astype(float)

    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            metrics = _metrics(y_test, pred)
            mlflow.log_param("model", name)
            mlflow.log_param("training_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=input_example,
                skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            )
            results[name] = {k: v for k, v in metrics.items() if k != "classification_report"}
            if best_metrics is None or metrics["f1_weighted"] > best_metrics["f1_weighted"]:
                best_name, best_model, best_metrics = name, model, metrics

    had_existing_model = MODEL_PATH.exists()
    current_version = 0
    old_f1 = 0.0
    if had_existing_model:
        try:
            old = joblib.load(MODEL_PATH)
            current_version = int(old.get("version", 1))
            old_f1 = float(old.get("metrics", {}).get("f1_weighted", 0.0))
        except Exception:
            current_version = 0
            old_f1 = 0.0

    next_version = current_version + 1
    promoted = True
    if compare_current and had_existing_model and best_metrics["f1_weighted"] < old_f1:
        promoted = False

    trained_at = datetime.now(timezone.utc).isoformat()
    if promoted:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": best_model,
            "version": next_version,
            "model_name": best_name,
            "metrics": best_metrics,
            "trained_at": trained_at,
            "features": FEATURES,
            "classes": list(best_model.classes_)
        }, MODEL_PATH)

    active_version = next_version if promoted else max(current_version, 1)
    report = {
        "selected_model": best_name,
        "version": active_version,
        "promoted": promoted,
        "previous_f1_weighted": old_f1 if had_existing_model else None,
        "trained_at": trained_at,
        "metrics": best_metrics,
        "comparison": results,
        "dataset_rows": len(df),
        "test_rows": len(X_test)
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    return report
