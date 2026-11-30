"""Minimal Streamlit demo: paste a message → label + explanation."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import explain_message
from src.models import load_bundle

MODEL_PATH = ROOT / "models" / "tfidf_lr.joblib"

st.set_page_config(page_title="Explainable Phishing Detection", layout="centered")
st.title("Explainable phishing / spam detection")
st.caption("TF-IDF + Logistic Regression with per-word contributions")


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None
    return load_bundle(MODEL_PATH)


bundle = get_model()
if bundle is None:
    st.error(
        f"Model not found at `{MODEL_PATH}`. "
        "Run `python scripts/download_data.py && python scripts/prepare_data.py && "
        "python scripts/train.py` first."
    )
    st.stop()

pipeline, meta = bundle
st.sidebar.write("**Model**", meta.get("model_name", "logistic"))
st.sidebar.write("**Dataset**", meta.get("dataset", "n/a"))
st.sidebar.write("**Features**", meta.get("n_features", "n/a"))

text = st.text_area(
    "Message",
    height=180,
    placeholder="Paste an SMS or short email body here…",
)
top_k = st.slider("Top features", 5, 20, 10)

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("Enter a message first.")
    else:
        expl = explain_message(text, pipeline, top_k=top_k)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Prediction", expl.label_name)
        with col2:
            st.metric("P(phishing/spam)", f"{expl.probability:.3f}")
        st.write(expl.summary)

        rows = [
            {
                "feature": c.feature,
                "contribution": round(c.shap_value, 5),
                "direction": c.direction,
            }
            for c in expl.contributions
        ]
        st.subheader("Feature contributions")
        st.dataframe(rows, use_container_width=True)

        if rows:
            import pandas as pd

            chart_df = pd.DataFrame(rows).set_index("feature")["contribution"]
            st.bar_chart(chart_df)
