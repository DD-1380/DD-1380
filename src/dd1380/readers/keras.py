"""Optional adapter for a Keras checkbox network.

The stage still owns cropping, resizing, and calibration. This loader only
runs the saved layers with augmentation turned off, which is what makes that
family of checkpoints deterministic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dd1380.readers.checkbox import FunctionClassifier, InputSpec, ModelManifest


def legacy_cnn_manifest() -> ModelManifest:
    """Manifest for the saved ``checkbox_CNN.keras`` network.

    That network takes a 64 by 64 grayscale crop in byte range and returns one
    score. A score above one half is the unchecked class, so the marked
    probability is one minus the score. The legacy crop pads each box by 4
    pixels, which is about 0.15 of these checkbox boxes.
    """

    return ModelManifest(
        id="checkbox_CNN",
        version="1",
        input=InputSpec(channels=1, width=64, height=64, scaling="byte"),
        context_margin=0.15,
        calibration_scale=-1.0,
        calibration_bias=1.0,
        min_coverage=0.01,
        uncertainty_low=0.5,
        uncertainty_high=0.5,
        decision_threshold=0.5,
        min_sharpness=0.0,
        max_glare=1.0,
        min_contrast=0.0,
    )


def load_keras_classifier(path: str | Path, manifest: ModelManifest) -> FunctionClassifier:
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    model = tf.keras.models.load_model(Path(path))

    def score(batch: np.ndarray) -> np.ndarray:
        value = tf.convert_to_tensor(batch, dtype=tf.float32)
        for layer in model.layers:
            if layer.__class__.__name__ in ("InputLayer", "Sequential"):
                continue
            value = layer(value, training=False)
        return np.asarray(value).reshape(-1)

    return FunctionClassifier(manifest, score)
