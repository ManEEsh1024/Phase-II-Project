"""
model_loader.py
----------------
Loads the existing trained Keras models used by NeuroScan AI.

Both loaders are decorated with @st.cache_resource so the (large)
TensorFlow models are read from disk only once per Streamlit
session, regardless of how many times the script reruns.

No models are trained or modified here - these functions only
load the .keras files that already exist under saved_models/.
"""

from pathlib import Path

import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
# BASE_DIR = project root (one level above /utils)
BASE_DIR = Path(__file__).resolve().parent.parent

MRI_MODEL_PATH = BASE_DIR / "saved_models" / "mri" / "final_model.keras"
CT_MODEL_PATH = BASE_DIR / "saved_models" / "ct" / "final_model.keras"


@st.cache_resource(show_spinner="Loading MRI model...")
def load_mri_model():
    """
    Load the trained MRI dementia-classification model
    (saved_models/mri/final_model.keras).

    Returns
    -------
    tf.keras.Model | None
        The loaded model, or None if the file is missing or
        fails to load. Callers must check for None and show a
        Streamlit error instead of crashing.
    """
    if not MRI_MODEL_PATH.exists():
        return None

    try:
        model = tf.keras.models.load_model(str(MRI_MODEL_PATH))
        return model
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading CT model...")
def load_ct_model():
    """
    Load the trained CT hemorrhage/normal classification model
    (saved_models/ct/final_model.keras).

    Returns
    -------
    tf.keras.Model | None
        The loaded model, or None if the file is missing or
        fails to load. Callers must check for None and show a
        Streamlit error instead of crashing.
    """
    if not CT_MODEL_PATH.exists():
        return None

    try:
        model = tf.keras.models.load_model(str(CT_MODEL_PATH))
        return model
    except Exception:
        return None