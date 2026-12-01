"""Smoke test on the bundled sample fixture (no network)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.explain import explain_message
from src.models import train_bundle
from src.eval import compute_metrics
from src.models import predict_label, predict_proba_positive

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "messages.csv"


def test_train_predict_explain_on_sample():
    df = pd.read_csv(SAMPLE)
    df["label"] = df["label_raw"].map({"ham": 0, "spam": 1})
    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["label"]
    )
    pipe, meta = train_bundle(
        train_df["text"], train_df["label"], model_name="logistic", random_seed=42
    )
    assert meta.n_features > 0

    y_pred = predict_label(pipe, test_df["text"].tolist())
    y_proba = predict_proba_positive(pipe, test_df["text"].tolist())
    metrics = compute_metrics(test_df["label"].tolist(), y_pred, y_proba)
    assert 0.0 <= metrics["accuracy"] <= 1.0

    msg = "URGENT: verify your bank account at http://evil.com or it will be closed"
    expl_ru = explain_message(msg, pipe, top_k=5, lang="ru")
    expl_en = explain_message(msg, pipe, top_k=5, lang="en")
    assert expl_ru.label in (0, 1)
    assert 0.0 <= expl_ru.probability <= 1.0
    assert "фишинг" in expl_ru.label_name or "легитим" in expl_ru.label_name
    assert "phishing" in expl_en.label_name or "legitimate" in expl_en.label_name
    assert len(expl_ru.contributions) >= 1
