"""
predictors.py
-------------
Preprocessing + inference helpers for the MRI and CT Keras
models used by NeuroScan AI.

Preprocessing (target size / channel count) is read directly from
each model's `input_shape` where possible, so this stays correct
even if the underlying model architecture changes. If the shape
can't be determined, it falls back to the standard 224x224 RGB
input used by most TensorFlow image-classification models.
"""

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------
# Class labels
# ---------------------------------------------------------------

MRI_CLASS_NAMES = [
    "Mild Dementia",
    "Moderate Dementia",
    "Non Demented",
    "Very Mild Dementia",
]

# NOTE: for a single-sigmoid-output CT model we assume the raw
# output represents P(Normal) (index 1). This is a reasonable
# default for a binary head but should be verified against how
# the CT model was actually trained; swap the order below if your
# model's convention is reversed.
CT_CLASS_NAMES = [
    "Hemorrhage",
    "Normal",
]

# Dementia-contribution percentage assigned to each MRI class.
# This is only used for the final aggregated score further down
# the pipeline - it is not part of the raw model output.
MRI_DEMENTIA_CONTRIBUTION = {
    "Non Demented": 0,
    "Very Mild Dementia": 40,
    "Mild Dementia": 70,
    "Moderate Dementia": 100,
}


class PredictionError(Exception):
    """Raised when an uploaded image cannot be read or processed."""


# ---------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------

def _load_image(uploaded_file):
    """
    Safely open a Streamlit-uploaded file (or raw bytes) as a
    PIL Image. Raises PredictionError on invalid/corrupt images.
    """
    try:
        data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file
        image = Image.open(BytesIO(data))
        image.load()
        return image
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PredictionError(f"Could not read the uploaded image: {exc}") from exc


def _get_target_size(model, default_size=(224, 224), default_channels=3):
    """
    Inspect a Keras model's input_shape (typically
    (None, H, W, C)) and return ((W, H), C) to resize/prepare
    images with. Falls back to `default_size`/`default_channels`
    if the shape has undefined dimensions.
    """
    try:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        _, h, w, c = shape
        if h and w:
            channels = int(c) if c else default_channels
            return (int(w), int(h)), channels
    except Exception:
        pass
    return default_size, default_channels


def _prepare_array(image, target_size, channels):
    """
    Convert a PIL image into a normalized (1, H, W, C) float32
    NumPy batch, matching standard TensorFlow image-classification
    preprocessing (RGB/grayscale, resized, scaled to [0, 1]).
    """
    image = image.convert("L") if channels == 1 else image.convert("RGB")
    image = image.resize(target_size)

    array = np.asarray(image).astype("float32") / 255.0

    if channels == 1 and array.ndim == 2:
        array = np.expand_dims(array, axis=-1)

    return np.expand_dims(array, axis=0)


def _to_probabilities(raw_output, num_classes):
    """
    Normalize a raw model prediction (softmax output, logits, or
    a single sigmoid value) into a 1D probability array of length
    `num_classes`.
    """
    values = np.array(raw_output).flatten().astype("float64")

    if values.size == 1:
        # Single sigmoid neuron -> binary probability.
        p_positive = float(values[0])
        p_positive = min(max(p_positive, 0.0), 1.0)
        probs = np.array([1.0 - p_positive, p_positive])
    else:
        probs = values

    total = probs.sum()
    if total <= 0 or not np.isclose(total, 1.0, atol=0.05):
        # Not already a probability distribution (e.g. raw
        # logits) - apply softmax for a sane, normalized display.
        exp = np.exp(probs - np.max(probs))
        probs = exp / exp.sum()

    if probs.size != num_classes:
        probs = np.resize(probs, num_classes)
        probs = probs / probs.sum()

    return probs


# ---------------------------------------------------------------
# Public prediction functions
# ---------------------------------------------------------------

def predict_mri(model, uploaded_file):
    """
    Run the MRI dementia-classification model on an uploaded
    image.

    Returns
    -------
    dict with keys:
        prediction (str), confidence (float, 0-100),
        probabilities (dict[str, float]),
        dementia_contribution (int, 0-100), image (PIL.Image)

    Raises
    ------
    PredictionError if the image can't be read.
    """
    image = _load_image(uploaded_file)

    target_size, channels = _get_target_size(model)
    batch = _prepare_array(image, target_size, channels)

    raw_output = model.predict(batch, verbose=0)
    probs = _to_probabilities(raw_output, len(MRI_CLASS_NAMES))

    top_idx = int(np.argmax(probs))
    predicted_class = MRI_CLASS_NAMES[top_idx]
    confidence = float(probs[top_idx]) * 100.0

    probability_dist = {
        MRI_CLASS_NAMES[i]: float(probs[i]) * 100.0 for i in range(len(MRI_CLASS_NAMES))
    }

    return {
        "prediction": predicted_class,
        "confidence": confidence,
        "probabilities": probability_dist,
        "dementia_contribution": MRI_DEMENTIA_CONTRIBUTION.get(predicted_class, 0),
        "image": image,
    }


def predict_ct(model, uploaded_file):
    """
    Run the CT hemorrhage/normal classification model on an
    uploaded image.

    Returns
    -------
    dict with keys:
        prediction (str), confidence (float, 0-100),
        probabilities (dict[str, float]), image (PIL.Image)

    Raises
    ------
    PredictionError if the image can't be read.
    """
    image = _load_image(uploaded_file)

    target_size, channels = _get_target_size(model)
    batch = _prepare_array(image, target_size, channels)

    raw_output = model.predict(batch, verbose=0)
    probs = _to_probabilities(raw_output, len(CT_CLASS_NAMES))

    top_idx = int(np.argmax(probs))
    predicted_class = CT_CLASS_NAMES[top_idx]
    confidence = float(probs[top_idx]) * 100.0

    probability_dist = {
        CT_CLASS_NAMES[i]: float(probs[i]) * 100.0 for i in range(len(CT_CLASS_NAMES))
    }

    return {
        "prediction": predicted_class,
        "confidence": confidence,
        "probabilities": probability_dist,
        "image": image,
    }