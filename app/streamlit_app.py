"""Minimal Streamlit demo: paste a message → label + explanation (RU/EN UI)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import explain_message
from src.i18n import DEFAULT_LANG, direction_label, normalize_lang, t
from src.models import load_bundle

MODEL_PATH = ROOT / "models" / "tfidf_lr.joblib"

# Language must be chosen before most widgets so labels switch immediately.
if "ui_lang" not in st.session_state:
    st.session_state.ui_lang = DEFAULT_LANG

st.set_page_config(
    page_title=t(st.session_state.ui_lang, "page_title"),
    layout="centered",
)

lang_choice = st.sidebar.radio(
    t(st.session_state.ui_lang, "language"),
    options=["ru", "en"],
    format_func=lambda c: "Русский" if c == "ru" else "English",
    index=0 if st.session_state.ui_lang == "ru" else 1,
    key="lang_radio",
)
lang = normalize_lang(lang_choice)
st.session_state.ui_lang = lang

st.title(t(lang, "title"))
st.caption(t(lang, "caption"))


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None
    return load_bundle(MODEL_PATH)


bundle = get_model()
if bundle is None:
    st.error(t(lang, "model_missing").format(path=MODEL_PATH))
    st.stop()

pipeline, meta = bundle
st.sidebar.write(f"**{t(lang, 'model')}**", meta.get("model_name", "logistic"))
st.sidebar.write(f"**{t(lang, 'dataset')}**", meta.get("dataset", "n/a"))
st.sidebar.write(f"**{t(lang, 'features')}**", meta.get("n_features", "n/a"))

text = st.text_area(
    t(lang, "message"),
    height=180,
    placeholder=t(lang, "placeholder"),
)
top_k = st.slider(t(lang, "top_k"), 5, 20, 10)

if st.button(t(lang, "analyze"), type="primary"):
    if not text.strip():
        st.warning(t(lang, "empty_warning"))
    else:
        expl = explain_message(text, pipeline, top_k=top_k, lang=lang)
        col1, col2 = st.columns(2)
        with col1:
            st.metric(t(lang, "prediction"), expl.label_name)
        with col2:
            st.metric(t(lang, "probability"), f"{expl.probability:.3f}")
        st.write(expl.summary)

        rows = [
            {
                t(lang, "feature"): c.feature,
                t(lang, "contribution"): round(c.shap_value, 5),
                t(lang, "direction"): direction_label(lang, c.direction),
            }
            for c in expl.contributions
        ]
        st.subheader(t(lang, "contributions"))
        st.dataframe(rows, use_container_width=True)

        if rows:
            import pandas as pd

            feat_key = t(lang, "feature")
            contrib_key = t(lang, "contribution")
            chart_df = pd.DataFrame(rows).set_index(feat_key)[contrib_key]
            st.bar_chart(chart_df)
