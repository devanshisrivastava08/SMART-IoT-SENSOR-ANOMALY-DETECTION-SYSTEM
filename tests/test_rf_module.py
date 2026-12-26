import pickle
import tempfile
from pathlib import Path

import numpy as np

from rf_module.data_utils import load_radioml_2016
from rf_module.signal_processing import iq_to_model_input, normalize_iq


def test_iq_model_input_shape():
    iq = np.exp(1j * np.linspace(0, 2 * np.pi, 128))
    model_input = iq_to_model_input(iq)
    assert model_input.shape == (128, 2)
    assert np.isfinite(model_input).all()


def test_iq_model_input_accepts_iq_columns():
    iq = np.column_stack((
        np.cos(np.linspace(0, 2 * np.pi, 128)),
        np.sin(np.linspace(0, 2 * np.pi, 128)),
    ))
    assert iq_to_model_input(iq).shape == (128, 2)


def test_normalize_iq():
    iq = np.array([1 + 1j, -1 - 1j], dtype=np.complex64)
    normalized = normalize_iq(iq)
    assert np.allclose(np.sqrt(np.mean(np.abs(normalized) ** 2)), 1.0)


def test_load_radioml_formats():
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "radio.pkl"
        data = {
            ("BPSK", 0): np.zeros((20, 2, 128), dtype=np.float32),
            ("QPSK", 0): np.zeros((20, 2, 128), dtype=np.float32),
        }
        with path.open("wb") as file:
            pickle.dump(data, file)

        x, y, snr = load_radioml_2016(path)
        assert x.shape == (40, 128, 2)
        assert y.shape == (40,)
        assert snr.shape == (40,)
