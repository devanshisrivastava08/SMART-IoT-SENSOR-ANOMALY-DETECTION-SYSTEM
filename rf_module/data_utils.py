"""Dataset loading and sample splitting utilities."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


MODULATION_CLASSES = [
    "8PSK",
    "AM-DSB",
    "AM-SSB",
    "BPSK",
    "CPFSK",
    "GFSK",
    "PAM4",
    "QAM16",
    "QAM64",
    "QPSK",
    "WBFM",
]


def load_radioml_2016(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RadioML 2016.10a pickle: X[(modulation, SNR)], labels, SNR."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("rb") as file:
        raw = pickle.load(file, encoding="latin1")

    if not isinstance(raw, dict):
        raise ValueError("RadioML pickle must contain a dictionary.")

    modulation_classes = sorted({name for name, _ in raw.keys()})
    snr_values = sorted({snr for _, snr in raw.keys()})
    # Ensure the canonical RadioML 2016.10a class order when possible.
    preferred = [name for name in MODULATION_CLASSES if name in modulation_classes]
    preferred.extend(name for name in modulation_classes if name not in preferred)

    class_to_index = {name: index for index, name in enumerate(preferred)}
    x_parts = []
    y_parts = []
    snr_parts = []
    for name in preferred:
        for snr in snr_values:
            key = (name, snr)
            if key not in raw:
                continue
            samples = np.asarray(raw[key], dtype=np.float32)
            if samples.ndim != 3:
                continue
            if samples.shape[1:] == (2, 128):
                samples = np.transpose(samples, (0, 2, 1))
            elif samples.shape[1:] == (128, 2):
                pass
            else:
                continue
            x_parts.append(samples)
            y_parts.append(np.full(samples.shape[0], class_to_index[name], dtype=np.int64))
            snr_parts.append(np.full(samples.shape[0], snr, dtype=np.int16))

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    snr = np.concatenate(snr_parts, axis=0)
    return x, y, snr


def split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if snr is None:
        snr = np.zeros(len(x), dtype=np.int16)
    x_train, x_test, y_train, y_test, snr_train, snr_test = train_test_split(
        x,
        y,
        snr,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return x_train, x_test, y_train, y_test, snr_train, snr_test
