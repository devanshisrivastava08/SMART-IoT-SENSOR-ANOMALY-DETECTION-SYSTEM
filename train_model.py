import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "sensor_data.csv"
MODEL_PATH = BASE_DIR / "models" / "anomaly_model.pkl"
RESULTS_PATH = BASE_DIR / "dataset" / "anomaly_results.csv"
METRICS_PATH = BASE_DIR / "outputs" / "performance_metrics.txt"
FEATURE_COLUMNS = ["Temperature", "Humidity", "Vibration"]


def clean_sensor_data(data: pd.DataFrame) -> pd.DataFrame:
    required = set(FEATURE_COLUMNS + ["Actual_Anomaly"])
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    cleaned = data.copy()

    if "Timestamp" in cleaned.columns:
        cleaned["Timestamp"] = pd.to_datetime(cleaned["Timestamp"], errors="coerce")
        cleaned = cleaned.dropna(subset=["Timestamp"])

    cleaned = cleaned.drop_duplicates()
    for column in FEATURE_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=FEATURE_COLUMNS)

    cleaned = cleaned[
        (cleaned["Temperature"] >= 0)
        & (cleaned["Humidity"] >= 0)
        & (cleaned["Humidity"] <= 100)
        & (cleaned["Vibration"] >= 0)
    ].copy()

    cleaned["Actual_Anomaly"] = pd.to_numeric(
        cleaned["Actual_Anomaly"], errors="coerce"
    ).fillna(0).astype(int)
    cleaned["Actual_Anomaly"] = cleaned["Actual_Anomaly"].clip(0, 1)
    return cleaned


def train_and_evaluate(data: pd.DataFrame) -> dict:
    cleaned = clean_sensor_data(data)
    if cleaned.empty:
        raise ValueError("No valid sensor records remain after cleaning.")

    X = cleaned[FEATURE_COLUMNS]
    y_true = cleaned["Actual_Anomaly"].to_numpy()

    contamination = float(np.clip(y_true.mean(), 0.01, 0.25))
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("isolation_forest", IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X)

    raw_predictions = pipeline.predict(X)
    y_pred = (raw_predictions == -1).astype(int)
    scores = -pipeline.decision_function(X)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    results = cleaned.copy()
    results["Predicted_Status"] = np.where(y_pred == 1, "Anomaly", "Normal")
    results["Anomaly_Score"] = scores
    results.to_csv(RESULTS_PATH, index=False)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "row_count": int(len(cleaned)),
        "contamination": contamination,
    }

    text = (
        "SMART IoT SENSOR ANOMALY DETECTION - MODEL PERFORMANCE\n"
        "========================================================\n"
        "Isolation Forest is unsupervised. Ground-truth labels are used only "
        "to measure performance in this simulated dataset.\n\n"
        f"Cleaned records: {len(cleaned)}\n"
        f"Contamination: {contamination:.4f}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"F1-score: {f1:.4f}\n"
        "\nConfusion Matrix (rows=True 0/1, columns=Predicted 0/1):\n"
        f"{matrix.tolist()}\n"
        f"\nModel saved to: {MODEL_PATH}\n"
        f"Results saved to: {RESULTS_PATH}\n"
    )
    METRICS_PATH.write_text(text, encoding="utf-8")
    return metrics


def main() -> None:
    if not DATASET_PATH.exists():
        print(
            f"Error: Dataset not found at {DATASET_PATH}. "
            "Run 'python generate_data.py' first.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    try:
        data = pd.read_csv(DATASET_PATH)
        metrics = train_and_evaluate(data)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error during model training: {exc}", file=sys.stderr)
        raise SystemExit(1)

    print("=" * 48)
    print(" ISOLATION FOREST MODEL TRAINED")
    print("=" * 48)
    print(f"Model: {MODEL_PATH}")
    print(f"Results: {RESULTS_PATH}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1']:.4f}")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")
    print(f"\nMetrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
