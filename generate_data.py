import os
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
ROW_COUNT = 5000
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_PATH = DATASET_DIR / "sensor_data.csv"


def generate_sensor_data(row_count: int = ROW_COUNT) -> pd.DataFrame:
    """Generate reproducible simulated IoT sensor readings and ground-truth labels."""
    np.random.seed(SEED)

    timestamps = pd.date_range(
        start="2026-01-01 00:00:00",
        periods=row_count,
        freq="1min",
    )

    temperature = np.clip(np.random.normal(30.0, 2.5, row_count), 15.0, 55.0)
    humidity = np.clip(np.random.normal(55.0, 7.0, row_count), 20.0, 100.0)
    vibration = np.clip(np.random.normal(20.0, 4.0, row_count), 0.0, 70.0)
    actual_anomaly = np.zeros(row_count, dtype=int)

    # Artificially generated anomaly patterns.
    anomaly_indices = set(
        np.random.choice(
            np.arange(row_count),
            size=int(row_count * 0.10),
            replace=False,
        )
    )

    for index in anomaly_indices:
        actual_anomaly[index] = 1
        pattern = np.random.choice(
            ["high_temperature", "low_temperature", "high_humidity",
             "low_humidity", "high_vibration", "sudden_change", "combined"]
        )

        if pattern == "high_temperature":
            temperature[index] = np.random.uniform(48.0, 55.0)
        elif pattern == "low_temperature":
            temperature[index] = np.random.uniform(10.0, 15.0)
        elif pattern == "high_humidity":
            humidity[index] = np.random.uniform(92.0, 100.0)
        elif pattern == "low_humidity":
            humidity[index] = np.random.uniform(5.0, 20.0)
        elif pattern == "high_vibration":
            vibration[index] = np.random.uniform(55.0, 70.0)
        elif pattern == "sudden_change":
            if index > 0:
                temperature[index] = np.clip(temperature[index - 1] + np.random.uniform(-14, 14), 10, 55)
                humidity[index] = np.clip(humidity[index - 1] + np.random.uniform(-35, 35), 5, 100)
                vibration[index] = np.clip(vibration[index - 1] + np.random.uniform(-30, 40), 0, 70)
        else:
            temperature[index] = np.random.uniform(45.0, 55.0)
            humidity[index] = np.random.uniform(88.0, 100.0)
            vibration[index] = np.random.uniform(50.0, 70.0)

    data = pd.DataFrame({
        "Timestamp": timestamps,
        "Temperature": temperature,
        "Humidity": humidity,
        "Vibration": vibration,
        "Actual_Anomaly": actual_anomaly,
    })

    # Reintroduce a few sudden-change patterns near normal records for realism.
    sudden_indices = np.random.choice(np.arange(20, row_count), size=20, replace=False)
    for index in sudden_indices:
        if actual_anomaly[index] == 0:
            temperature[index] = np.clip(temperature[index - 1] + np.random.uniform(12.0, 18.0), 10.0, 55.0)
            actual_anomaly[index] = 1

    data["Temperature"] = temperature
    data["Actual_Anomaly"] = actual_anomaly
    return data


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    data = generate_sensor_data()
    data.to_csv(DATASET_PATH, index=False)

    print("=" * 48)
    print(" SMART IoT SENSOR DATA GENERATED")
    print("=" * 48)
    print(f"Rows: {len(data):,}")
    print(f"Columns: {list(data.columns)}")
    print(f"Anomalies: {int(data['Actual_Anomaly'].sum()):,}")
    print(f"Normal records: {int((data['Actual_Anomaly'] == 0).sum()):,}")
    print(f"\nSaved to: {DATASET_PATH}")
    print("\nSample records:")
    print(data.head(10).to_string(index=False))
    print("\nNote: These are simulated demonstration values, not real industrial safety limits.")


if __name__ == "__main__":
    main()
