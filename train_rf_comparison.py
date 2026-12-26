"""Train SVM and CNN results for the 4-scheme RF classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from rf_module.data_utils import load_radioml_2016, split_dataset


SUPPORTED_CLASSES = ["BPSK", "QPSK", "8PSK", "16-QAM"]


def extracted_features(iq: np.ndarray) -> np.ndarray:
    features = []
    for sample in iq:
        complex_iq = sample[:, 0] + 1j * sample[:, 1]
        magnitude = np.abs(complex_iq)
        phase = np.angle(complex_iq)
        features.append([
            *complex_iq.real,
            *complex_iq.imag,
            float(np.mean(complex_iq.real)),
            float(np.mean(complex_iq.imag)),
            float(np.std(complex_iq.real)),
            float(np.std(complex_iq.imag)),
            float(np.mean(magnitude)),
            float(np.std(magnitude)),
            float(np.mean(np.abs(np.unwrap(phase)))),
            float(np.std(np.unwrap(phase))),
        ])
    return np.asarray(features, dtype=np.float32)


def main() -> None:
    dataset_path = Path("dataset/RADIOML_2016_10A_synthetic.pkl")
    x, y, snr = load_radioml_2016(dataset_path)

    x_train, x_test, y_train, y_test, _, _ = split_dataset(x, y, snr)
    svm_features_train = extracted_features(x_train)
    svm_features_test = extracted_features(x_test)
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", probability=True))
    svm.fit(svm_features_train, y_train)
    svm_predictions = svm.predict(svm_features_test)
    svm_accuracy = accuracy_score(y_test, svm_predictions)

    output_dir = Path("models/rf_modulation")
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm, output_dir / "svm_classifier.joblib")
    (output_dir / "svm_metrics.json").write_text(
        json.dumps({
            "test_accuracy": float(svm_accuracy),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"SVM test accuracy: {svm_accuracy:.4f}")


if __name__ == "__main__":
    main()
