"""TensorFlow/Keras CNN model for I/Q modulation classification."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(128, 2), name="iq_samples")
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="modulation")(x)
    model = keras.Model(inputs, outputs, name="rf_modulation_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_probabilities(model: keras.Model, iq: np.ndarray) -> np.ndarray:
    from rf_module.signal_processing import iq_to_model_input

    batch = iq_to_model_input(iq).reshape(1, 128, 2)
    return np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float32)
