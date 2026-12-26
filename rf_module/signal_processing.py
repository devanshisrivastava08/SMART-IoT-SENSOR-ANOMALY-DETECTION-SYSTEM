"""Signal-processing utilities for complex I/Q RF samples."""

from __future__ import annotations

import numpy as np
from scipy import signal


def as_complex(iq: np.ndarray) -> np.ndarray:
    iq = np.asarray(iq)
    if np.iscomplexobj(iq):
        return iq.astype(np.complex64).reshape(-1)
    if iq.ndim == 2 and iq.shape == (128, 2):
        return (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)).astype(np.complex64)
    if iq.ndim == 2 and iq.shape == (2, 128):
        return (iq[0].astype(np.float32) + 1j * iq[1].astype(np.float32)).astype(np.complex64)
    return iq.astype(np.float32).reshape(-1)


def normalize_iq(iq: np.ndarray) -> np.ndarray:
    """Normalize I and Q samples using their complex RMS value."""
    iq = as_complex(iq)
    if iq.size == 0:
        raise ValueError("I/Q samples cannot be empty.")
    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
    if not np.isfinite(rms) or rms == 0:
        return np.zeros_like(iq, dtype=np.float32)
    normalized = iq / rms
    if np.iscomplexobj(normalized):
        return normalized.astype(np.complex64)
    return normalized.astype(np.float32)


def iq_to_model_input(iq: np.ndarray) -> np.ndarray:
    """Convert one complex I/Q sequence to a normalized [128, 2] CNN input."""
    iq = np.asarray(iq)
    if np.iscomplexobj(iq):
        iq = iq.reshape(-1)
    elif iq.ndim == 2 and iq.shape == (128, 2):
        iq = iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)
    elif iq.ndim == 2 and iq.shape == (2, 128):
        iq = iq[0].astype(np.float32) + 1j * iq[1].astype(np.float32)
    else:
        iq = iq.reshape(-1)
    if iq.size < 128:
        iq = np.pad(iq, (0, 128 - iq.size))
    elif iq.size > 128:
        iq = iq[:128]

    iq = normalize_iq(iq)
    return np.column_stack((iq.real, iq.imag)).astype(np.float32)


def remove_dc_offset(iq: np.ndarray) -> np.ndarray:
    iq = as_complex(iq)
    return iq - np.mean(iq)


def estimate_frequency_spectrum(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    iq = remove_dc_offset(iq)
    frequencies, density = signal.periodogram(iq, fs=1.0, window="hann", scaling="density")
    return frequencies, 10.0 * np.log10(density + 1e-12)


def constellation_points(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    iq = normalize_iq(as_complex(iq))
    return iq.real, iq.imag


def waveform_points(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iq = normalize_iq(as_complex(iq))
    samples = np.arange(iq.size)
    return samples, iq.real, iq.imag
