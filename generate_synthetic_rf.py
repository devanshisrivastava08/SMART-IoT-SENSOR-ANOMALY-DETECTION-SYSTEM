"""Generate a lightweight synthetic I/Q RadioML-like dataset for demos and testing."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


MODULATIONS = ["BPSK", "QPSK", "8PSK", "16-QAM"]


def constellation(name: str) -> np.ndarray:
    if name == "BPSK":
        points = np.array([-1 + 0j, 1 + 0j])
    elif name == "QPSK":
        points = np.exp(1j * np.pi / 4 + 1j * np.arange(4) * np.pi / 2)
    elif name == "8PSK":
        points = np.exp(1j * np.arange(8) * np.pi / 4)
    elif name in {"QAM16", "16-QAM"}:
        levels = np.arange(-3, 4, 2)
        points = np.array([x + 1j * y for y in levels for x in levels])
    elif name == "QAM64":
        levels = np.arange(-7, 8, 2)
        points = np.array([x + 1j * y for y in levels for x in levels])
    elif name in {"GFSK", "CPFSK"}:
        points = np.array([-1 + 0j, 1 + 0j])
    else:
        points = np.array([1 + 0j])
    return points


def generate(name: str, count: int, snr_db: int, rng: np.random.Generator) -> np.ndarray:
    points = constellation(name)
    samples = np.empty((count, 128, 2), dtype=np.float32)
    for i in range(count):
        symbols = rng.choice(points, 128)
        if name in {"GFSK", "CPFSK"}:
            phase = np.unwrap(np.angle(symbols))
            signal = np.exp(1j * (phase + 0.08 * np.arange(128)))
        else:
            phase = 2 * np.pi * rng.uniform(0, 1)
            signal = symbols * np.exp(1j * phase)
        noise_power = 10 ** (-snr_db / 10)
        noise = (rng.normal(0, np.sqrt(noise_power / 2), 128) +
                 1j * rng.normal(0, np.sqrt(noise_power / 2), 128))
        signal = signal + noise
        scale = max(float(np.sqrt(np.mean(np.abs(signal) ** 2))), 1e-6)
        signal /= scale
        samples[i, :, 0] = signal.real
        samples[i, :, 1] = signal.imag
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="dataset/RADIOML_2016_10A_synthetic.pkl")
    parser.add_argument("--samples-per-class-snr", type=int, default=300)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    dataset = {}
    for name in MODULATIONS:
        for snr in [-10, -6, -2, 2, 6, 10, 14, 18]:
            dataset[(name, snr)] = generate(
                name,
                args.samples_per_class_snr,
                snr,
                rng,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        pickle.dump(dataset, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved synthetic RadioML-like dataset to {output}")


if __name__ == "__main__":
    main()
