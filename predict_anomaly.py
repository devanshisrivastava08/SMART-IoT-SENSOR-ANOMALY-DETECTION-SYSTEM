import argparse
import sys
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "anomaly_model.pkl"


def validate_readings(temperature: float, humidity: float, vibration: float) -> None:
    values = {
        "Temperature": temperature,
        "Humidity": humidity,
        "Vibration": vibration,
    }
    for name, value in values.items():
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a numeric value.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a numeric value.")
        if pd.isna(numeric_value):
            raise ValueError(f"{name} cannot be empty or NaN.")

    if temperature < 0:
        raise ValueError("Temperature cannot be negative.")
    if humidity < 0 or humidity > 100:
        raise ValueError("Humidity must be between 0 and 100 percent.")
    if vibration < 0:
        raise ValueError("Vibration cannot be negative.")


def predict_reading(
    temperature: float,
    humidity: float,
    vibration: float,
    model_path: Path = MODEL_PATH,
) -> Dict[str, object]:
    """Validate and classify a single sensor reading using the trained pipeline."""
    validate_readings(temperature, humidity, vibration)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run 'python train_model.py' first."
        )

    try:
        model = joblib.load(model_path)
    except (OSError, EOFError, ValueError, AttributeError, ModuleNotFoundError):
        # Some platforms create or restore different package versions.
        # Rebuild the model from the bundled simulated dataset instead of failing.
        try:
            from train_model import DATASET_PATH, train_and_evaluate

            if not DATASET_PATH.exists():
                raise FileNotFoundError(
                    f"Training dataset not found at {DATASET_PATH}. "
                    "Run 'python generate_data.py' first."
                )
            train_and_evaluate(pd.read_csv(DATASET_PATH))
            model = joblib.load(model_path)
        except (OSError, EOFError, ValueError, AttributeError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                f"The trained model could not be loaded or rebuilt: {exc}"
            ) from exc
    frame = pd.DataFrame([{
        "Temperature": float(temperature),
        "Humidity": float(humidity),
        "Vibration": float(vibration),
    }])
    raw_prediction = int(model.predict(frame)[0])
    status = "Anomaly" if raw_prediction == -1 else "Normal"

    score = None
    if hasattr(model, "decision_function"):
        score = float(-model.decision_function(frame)[0])

    return {
        "temperature": float(temperature),
        "humidity": float(humidity),
        "vibration": float(vibration),
        "status": status,
        "raw_prediction": raw_prediction,
        "anomaly_score": score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one simulated sensor reading.")
    parser.add_argument("--temperature", type=float, default=30.0)
    parser.add_argument("--humidity", type=float, default=55.0)
    parser.add_argument("--vibration", type=float, default=20.0)
    args = parser.parse_args()

    try:
        result = predict_reading(
            args.temperature,
            args.humidity,
            args.vibration,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)

    print("=" * 48)
    print(" SENSOR ANOMALY PREDICTION")
    print("=" * 48)
    print(f"Temperature: {result['temperature']:.2f}")
    print(f"Humidity: {result['humidity']:.2f}")
    print(f"Vibration: {result['vibration']:.2f}")
    print(f"Predicted status: {result['status']}")
    if result["anomaly_score"] is not None:
        print(f"Anomaly score: {result['anomaly_score']:.6f}")


if __name__ == "__main__":
    main()
