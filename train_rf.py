"""Train the RF modulation CNN and export plots and labels."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from tensorflow import keras

from rf_module.data_utils import load_radioml_2016, split_dataset
from rf_module.model import build_cnn_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/RADIOML_2016_10A_synthetic.pkl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    x, y, snr = load_radioml_2016(args.dataset)
    x_train, x_test, y_train, y_test, _, snr_test = split_dataset(x, y, snr)

    # Reconstruct class names in the same stable order used by the loader.
    with open(args.dataset, "rb") as dataset_file:
        names = sorted({name for name, _ in pickle.load(dataset_file, encoding="latin1").keys()})
    preferred = ["8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK", "PAM4", "QAM16", "QAM64", "QPSK", "WBFM"]
    class_names = [name for name in preferred if name in names]
    class_names.extend(name for name in names if name not in class_names)

    model = build_cnn_model(len(class_names))
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test, predictions, labels=np.arange(len(class_names)))

    output_dir = Path("models/rf_modulation")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.export(output_dir / "cnn")
    model.save(output_dir / "modulation_cnn.keras")
    (output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps({
            "test_accuracy": float(accuracy),
            "test_loss": float(loss),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
        }, indent=2),
        encoding="utf-8",
    )

    outputs = Path("outputs/rf_modulation")
    outputs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["accuracy"], label="Train")
    ax.plot(history.history["val_accuracy"], label="Validation")
    ax.set(title="CNN Training Accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outputs / "training_accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)
    ax.set(title="Confusion Matrix", xlabel="Predicted", ylabel="True")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(outputs / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
