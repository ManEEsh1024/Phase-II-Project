"""
app.py
------
NeuroScan AI - AI-Assisted Neurological Assessment System.

A single-page Streamlit application that combines:
  1. An MRI-based 4-class dementia classification model
  2. A CT-based hemorrhage / normal auxiliary classification model
  3. Manually entered clinical scores (MMSE, CDR)

into one aggregated, transparent dementia-possibility score.

Run from the project root with:
    streamlit run app.py

This file only loads and uses the models that already exist under
saved_models/ - no training or model creation happens here.
"""

import textwrap
from pathlib import Path

import streamlit as st
from PIL import Image

from utils.model_loader import load_ct_model, load_mri_model
from utils.predictors import PredictionError, predict_ct, predict_mri

BASE_DIR = Path(__file__).resolve().parent

# =================================================================
# PAGE CONFIGURATION
# =================================================================

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =================================================================
# CUSTOM CSS
# =================================================================

st.markdown(
    textwrap.dedent(
        """
        <style>
        .stApp { background-color: #f4f7fb; }
        .block-container { max-width: 1400px; padding-top: 2rem; padding-bottom: 3rem; }

        .main-header {
            background: linear-gradient(135deg, #1e3a5f, #2563a6);
            padding: 28px 35px;
            border-radius: 18px;
            color: white;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12);
        }
        .header-row { display: flex; align-items: center; gap: 20px; }
        .header-icon { font-size: 55px; }
        .header-title { font-size: 32px; font-weight: 700; margin: 0; }
        .header-subtitle { font-size: 16px; opacity: 0.85; margin-top: 5px; }

        .section-title {
            font-size: 26px; font-weight: 700; color: #1f2937;
            margin-top: 15px; margin-bottom: 5px;
        }
        .section-subtitle { color: #6b7280; margin-bottom: 20px; }

        .card-title { font-size: 22px; font-weight: 700; color: #1f2937; margin-bottom: 3px; }
        .card-description { color: #6b7280; font-size: 14px; margin-bottom: 15px; }

        .result-card-title { font-size: 21px; font-weight: 700; color: #1f2937; margin-bottom: 5px; }
        .result-card-subtitle { color: #6b7280; font-size: 14px; margin-bottom: 20px; }

        .prediction-label { font-size: 15px; color: #6b7280; margin-bottom: 5px; }
        .prediction-value { font-size: 24px; font-weight: 700; color: #1e3a5f; margin-bottom: 18px; }

        .confidence-label { color: #6b7280; font-size: 14px; margin-bottom: 5px; }
        .confidence-value { font-size: 26px; font-weight: 700; color: #2563a6; }

        .clinical-score {
            background: #f8fafc; border: 1px solid #e5e7eb;
            padding: 15px; border-radius: 12px; margin-bottom: 8px;
        }
        .clinical-label { color: #6b7280; font-size: 14px; }
        .clinical-value { font-size: 25px; font-weight: 700; color: #1e3a5f; }

        .final-result {
            background: linear-gradient(135deg, #1e3a5f, #2563a6);
            padding: 35px; border-radius: 20px; color: white;
            text-align: center; margin-top: 30px;
            box-shadow: 0 10px 30px rgba(37, 99, 166, 0.25);
        }
        .final-title { font-size: 22px; opacity: 0.9; margin-bottom: 10px; }
        .final-percentage { font-size: 65px; font-weight: 800; margin: 5px 0; }
        .final-risk { font-size: 24px; font-weight: 600; margin-top: 5px; }

        .footer { text-align: center; color: #9ca3af; margin-top: 40px; font-size: 13px; }

        div.stButton > button {
            width: 100%; height: 55px; border-radius: 12px; border: none;
            background: linear-gradient(135deg, #1e3a5f, #2563a6);
            color: white; font-size: 17px; font-weight: 600; transition: 0.2s;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(37, 99, 166, 0.3);
        }

        header[data-testid="stHeader"] { background: transparent; }
        </style>
        """
    ),
    unsafe_allow_html=True,
)

# =================================================================
# CLINICAL SCORING TABLES (per project spec)
# =================================================================

def mmse_interpretation(mmse: float):
    """Return (status text, dementia-contribution %) for an MMSE score."""
    if mmse >= 25:
        return "Normal / No significant impairment", 0
    if mmse >= 21:
        return "Borderline / Possible cognitive impairment", 40
    if mmse >= 10:
        return "Moderate cognitive impairment", 70
    return "Severe cognitive impairment", 100


def cdr_interpretation(cdr: float):
    """Return (status text, dementia-contribution %) for a CDR score."""
    mapping = {
        0: ("No impairment", 0),
        0.5: ("Questionable / Very Mild impairment", 40),
        1: ("Mild impairment", 65),
        2: ("Moderate impairment", 85),
        3: ("Severe impairment", 100),
    }
    return mapping[cdr]


def risk_category(score: float):
    """Return the risk-category label for an aggregated score."""
    if score <= 25:
        return "Low Risk"
    if score <= 50:
        return "Mild Risk"
    if score <= 75:
        return "Moderate Risk"
    return "High Risk"


# =================================================================
# SESSION STATE
# =================================================================

if "analysis" not in st.session_state:
    st.session_state.analysis = None

# =================================================================
# HEADER
# =================================================================

st.markdown(
    """
    <div class="main-header">
        <div class="header-row">
            <div class="header-icon">🧠</div>
            <div>
                <div class="header-title">NeuroScan AI</div>
                <div class="header-subtitle">AI-Assisted Neurological Assessment System</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Alzheimer's Disease Detection System")
st.caption("AI-assisted analysis using MRI, CT scans and clinical assessment scores")

st.markdown('<div class="section-title">Patient Assessment</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Upload medical images and enter clinical assessment scores</div>',
    unsafe_allow_html=True,
)

# =================================================================
# INPUT SECTION
# =================================================================

col1, col2, col3 = st.columns(3, gap="large")

# ---- MRI INPUT --------------------------------------------------
with col1:
    with st.container(border=True):
        st.markdown('<div class="card-title">🧠 MRI Scan</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-description">Upload brain MRI image</div>', unsafe_allow_html=True)

        mri_file = st.file_uploader(
            "MRI Image", type=["jpg", "jpeg", "png"], key="mri_upload", label_visibility="collapsed"
        )

        if mri_file is not None:
            try:
                st.image(Image.open(mri_file), caption="MRI Preview", use_container_width=True)
            except Exception:
                st.error("Could not preview this image. Please upload a valid JPG/PNG file.")
        else:
            st.info("No MRI image uploaded yet.")

# ---- CT INPUT -----------------------------------------------------
with col2:
    with st.container(border=True):
        st.markdown('<div class="card-title">🩻 CT Scan</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-description">Upload brain CT image</div>', unsafe_allow_html=True)

        ct_file = st.file_uploader(
            "CT Image", type=["jpg", "jpeg", "png"], key="ct_upload", label_visibility="collapsed"
        )

        if ct_file is not None:
            try:
                st.image(Image.open(ct_file), caption="CT Preview", use_container_width=True)
            except Exception:
                st.error("Could not preview this image. Please upload a valid JPG/PNG file.")
        else:
            st.info("No CT image uploaded yet.")

# ---- CLINICAL INPUT ----------------------------------------------
with col3:
    with st.container(border=True):
        st.markdown('<div class="card-title">📊 Clinical Assessment</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-description">Enter MMSE and CDR scores</div>', unsafe_allow_html=True)

        mmse = st.number_input("MMSE Score (0-30)", min_value=0, max_value=30, value=24, step=1)
        cdr = st.selectbox("CDR Score", options=[0, 0.5, 1, 2, 3], index=1)

        mmse_status, _ = mmse_interpretation(mmse)
        cdr_status, _ = cdr_interpretation(cdr)

        st.caption(f"**MMSE interpretation:** {mmse_status}")
        st.caption(f"**CDR interpretation:** {cdr_status}")

# =================================================================
# ANALYZE BUTTON
# =================================================================

st.markdown("<br>", unsafe_allow_html=True)
analyze_clicked = st.button("🔍 Analyze Patient")

# =================================================================
# RUN ANALYSIS (only when the button is pressed)
# =================================================================

if analyze_clicked:
    mri_result, ct_result = None, None
    mri_error, ct_error, mri_model_error, ct_model_error = None, None, None, None

    # ---- MRI ----
    if mri_file is not None:
        mri_model = load_mri_model()
        if mri_model is None:
            mri_model_error = (
                "MRI model could not be loaded from saved_models/mri/final_model.keras. "
                "Please check that the file exists and is a valid Keras model."
            )
        else:
            try:
                mri_result = predict_mri(mri_model, mri_file)
            except PredictionError as exc:
                mri_error = str(exc)

    # ---- CT ----
    if ct_file is not None:
        ct_model = load_ct_model()
        if ct_model is None:
            ct_model_error = (
                "CT model could not be loaded from saved_models/ct/final_model.keras. "
                "Please check that the file exists and is a valid Keras model."
            )
        else:
            try:
                ct_result = predict_ct(ct_model, ct_file)
            except PredictionError as exc:
                ct_error = str(exc)

    # ---- Clinical ----
    mmse_status, mmse_score = mmse_interpretation(mmse)
    cdr_status, cdr_score = cdr_interpretation(cdr)

    # ---- Aggregated dementia possibility ----
    # Per project spec: MRI 60% / MMSE 20% / CDR 20%. CT is never
    # part of this score - it is only an auxiliary assessment.
    # If MRI is unavailable, the score falls back to clinical
    # inputs only (MMSE/CDR re-weighted 50/50) and this is stated
    # clearly to the user.
    if mri_result is not None:
        final_score = (
            mri_result["dementia_contribution"] * 0.60
            + mmse_score * 0.20
            + cdr_score * 0.20
        )
        score_basis = "MRI (60%) + MMSE (20%) + CDR (20%)"
    else:
        final_score = mmse_score * 0.50 + cdr_score * 0.50
        score_basis = "MMSE (50%) + CDR (50%) - MRI not provided"

    st.session_state.analysis = {
        "mri_result": mri_result,
        "ct_result": ct_result,
        "mri_error": mri_error,
        "ct_error": ct_error,
        "mri_model_error": mri_model_error,
        "ct_model_error": ct_model_error,
        "mmse": mmse,
        "cdr": cdr,
        "mmse_status": mmse_status,
        "mmse_score": mmse_score,
        "cdr_status": cdr_status,
        "cdr_score": cdr_score,
        "final_score": final_score,
        "score_basis": score_basis,
        "mri_uploaded": mri_file is not None,
        "ct_uploaded": ct_file is not None,
    }

# =================================================================
# RESULTS
# =================================================================

if st.session_state.analysis is not None:
    a = st.session_state.analysis

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">AI Assessment Results</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Individual model predictions and aggregated patient assessment</div>',
        unsafe_allow_html=True,
    )

    result_col1, result_col2, result_col3 = st.columns(3, gap="large")

    # ---- MRI RESULT CARD ----
    with result_col1:
        with st.container(border=True):
            st.markdown('<div class="result-card-title">🧠 MRI Model</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="result-card-subtitle">MRI CNN Classification</div>', unsafe_allow_html=True
            )

            if a["mri_model_error"]:
                st.error(a["mri_model_error"])
            elif a["mri_error"]:
                st.error(a["mri_error"])
            elif a["mri_result"] is not None:
                r = a["mri_result"]
                st.markdown('<div class="prediction-label">Prediction</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="prediction-value">{r["prediction"]}</div>', unsafe_allow_html=True
                )
                st.markdown('<div class="confidence-label">Confidence</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="confidence-value">{r["confidence"]:.1f}%</div>', unsafe_allow_html=True
                )
                st.progress(min(int(r["confidence"]), 100))

                with st.expander("View class probabilities"):
                    for cls, pct in sorted(r["probabilities"].items(), key=lambda x: -x[1]):
                        st.write(f"**{cls}:** {pct:.1f}%")
            else:
                st.info("MRI image not provided.")

    # ---- CT RESULT CARD ----
    with result_col2:
        with st.container(border=True):
            st.markdown(
                '<div class="result-card-title">🩻 CT Scan Analysis – Auxiliary Assessment</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="result-card-subtitle">Hemorrhage vs. Normal Screening</div>',
                unsafe_allow_html=True,
            )

            if a["ct_model_error"]:
                st.error(a["ct_model_error"])
            elif a["ct_error"]:
                st.error(a["ct_error"])
            elif a["ct_result"] is not None:
                r = a["ct_result"]
                st.markdown('<div class="prediction-label">Prediction</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="prediction-value">{r["prediction"]}</div>', unsafe_allow_html=True
                )
                st.markdown('<div class="confidence-label">Confidence</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="confidence-value">{r["confidence"]:.1f}%</div>', unsafe_allow_html=True
                )
                st.progress(min(int(r["confidence"]), 100))
                st.caption(
                    "⚠️ CT analysis is provided as an auxiliary assessment and is not used "
                    "as a direct dementia-stage diagnosis."
                )
            else:
                st.info("CT image not provided.")

    # ---- CLINICAL RESULT CARD ----
    with result_col3:
        with st.container(border=True):
            st.markdown('<div class="result-card-title">📊 Clinical Assessment</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="result-card-subtitle">MMSE & CDR Evaluation</div>', unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="clinical-score">
                    <div class="clinical-label">MMSE</div>
                    <div class="clinical-value">{a['mmse']} / 30</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(a["mmse_status"])

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="clinical-score">
                    <div class="clinical-label">CDR</div>
                    <div class="clinical-value">{a['cdr']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(a["cdr_status"])

    # ---- AGGREGATED RESULT ----
    st.markdown(
        f"""
        <div class="final-result">
            <div class="final-title">🛡 Aggregated Dementia Assessment</div>
            <div class="final-percentage">{a['final_score']:.1f}%</div>
            <div class="final-risk">{risk_category(a['final_score'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if not a["mri_uploaded"]:
        st.info(
            "ℹ️ No MRI image was provided, so the aggregated dementia score above is "
            "based only on the available clinical inputs (MMSE and CDR)."
        )

    with st.expander("View Assessment Breakdown"):
        st.write(f"**Scoring basis:** {a['score_basis']}")
        if a["mri_result"] is not None:
            st.write(
                f"🧠 **MRI dementia contribution:** {a['mri_result']['dementia_contribution']}% "
                f"(predicted class: {a['mri_result']['prediction']})"
            )
        st.write(f"📊 **MMSE contribution:** {a['mmse_score']}%")
        st.write(f"📊 **CDR contribution:** {a['cdr_score']}%")
        if a["ct_result"] is not None:
            st.write(
                f"🩻 **CT result (auxiliary, not scored):** {a['ct_result']['prediction']} "
                f"({a['ct_result']['confidence']:.1f}% confidence)"
            )
        st.write(f"🎯 **Final aggregated score:** {a['final_score']:.1f}%")

    st.warning(
        "⚠️ This aggregated score is a project-level AI assessment metric combining "
        "model predictions and clinical input. It is **not** a medical diagnosis."
    )

# =================================================================
# FOOTER
# =================================================================

st.markdown(
    """
    <div class="footer">
        NeuroScan AI · Alzheimer's Disease Detection System
        <br><br>
        Developed by Maneesh J J & Darshini R
    </div>
    """,
    unsafe_allow_html=True,
)