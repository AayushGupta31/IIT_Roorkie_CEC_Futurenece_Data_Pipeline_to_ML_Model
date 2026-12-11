"""Reusable audit, training, scoring, and MLflow helpers for the assignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DESKS = [
    "Credit reporting",
    "Debt collection",
    "Cards",
    "Bank and transfers",
    "Mortgage",
    "Student loan",
    "Vehicle loan",
    "Other lending",
]

SEED = 42
TEXT_COLUMN = "narrative"
LABEL_COLUMN = "desk"
REQUIRED_COLUMNS = {TEXT_COLUMN, LABEL_COLUMN}


def load_complaints(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame = frame.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()
    frame[TEXT_COLUMN] = frame[TEXT_COLUMN].astype(str)
    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].astype(str)
    unknown = sorted(set(frame[LABEL_COLUMN]) - set(DESKS))
    if unknown:
        raise ValueError(f"Unknown desk labels in {path}: {unknown}")
    if frame.empty:
        raise ValueError(f"{path} has no usable complaint rows")
    return frame


def audit(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame[LABEL_COLUMN]
    texts = frame[TEXT_COLUMN]
    lengths = texts.str.len()
    openings = texts.str[:60]
    repeated = openings.map(openings.value_counts()).gt(1)
    shares = labels.value_counts(normalize=True).reindex(DESKS, fill_value=0)

    return {
        "rows": int(len(frame)),
        "desk_shares": {desk: float(shares[desk]) for desk in DESKS},
        "majority_desk": str(labels.value_counts().idxmax()),
        "majority_accuracy": float(labels.value_counts(normalize=True).max()),
        "median_narrative_length": float(lengths.median()),
        "p99_narrative_length": float(lengths.quantile(0.99)),
        "mask_token_share": float(texts.str.contains("XXXX", regex=False).mean()),
        "rows_with_repeated_first_60": int(repeated.sum()),
    }


def split_data(frame: pd.DataFrame):
    return train_test_split(
        frame[TEXT_COLUMN],
        frame[LABEL_COLUMN],
        test_size=0.2,
        random_state=SEED,
        stratify=frame[LABEL_COLUMN],
    )


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=200_000)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=SEED),
            ),
        ]
    )


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=DESKS, average="macro", zero_division=0)),
        "misroutes_per_1000": float((1 - accuracy_score(y_true, y_pred)) * 1000),
    }


def train_and_log(frame: pd.DataFrame, output_dir: str | Path = "outputs") -> dict[str, Any]:
    x_train, x_test, y_train, y_test = split_data(frame)
    model = make_model()
    predictions = model.fit(x_train, y_train).predict(x_test)
    metrics = evaluate(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=DESKS)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "classical_router.joblib"
    joblib.dump(model, model_path)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("halden-complaint-desk")
    with mlflow.start_run(run_name="tfidf-logistic-regression") as run:
        mlflow.log_params(
            {
                "vectorizer": "TfidfVectorizer",
                "ngram_range": "(1, 2)",
                "max_features": 200_000,
                "classifier": "LogisticRegression",
                "max_iter": 1000,
                "class_weight": "None",
                "test_size": 0.2,
                "random_state": SEED,
                "stratify": LABEL_COLUMN,
            }
        )
        mlflow.log_metrics(
            {
                "holdout_accuracy": metrics["accuracy"],
                "holdout_macro_f1": metrics["macro_f1"],
                "holdout_misroutes_per_1000": metrics["misroutes_per_1000"],
            }
        )
        confusion_path = output / "holdout_confusion_matrix.csv"
        pd.DataFrame(matrix, index=DESKS, columns=DESKS).to_csv(confusion_path)
        mlflow.log_artifact(str(confusion_path))
        mlflow.log_artifact(str(model_path))
        mlflow.log_dict(metrics, "holdout_metrics.json")
        mlflow.log_dict(audit(frame), "data_audit.json")

    return {
        "run_id": run.info.run_id,
        "metrics": metrics,
        "confusion_matrix": matrix,
        "model_path": str(model_path),
    }


def load_model(path: str | Path = "outputs/classical_router.joblib") -> Pipeline:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run run_classical.py first.")
    return joblib.load(model_path)


def print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))
