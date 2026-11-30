"""SHAP-based per-message feature contributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from src.i18n import label_name as localized_label, normalize_lang, t
from src.preprocess import clean_text


@dataclass
class FeatureContribution:
    feature: str
    shap_value: float
    direction: str  # "towards_phishing" | "towards_legitimate"


@dataclass
class Explanation:
    label: int
    label_name: str
    probability: float
    contributions: list[FeatureContribution]
    summary: str
    lang: str = "ru"


def _direction(value: float) -> str:
    return "towards_phishing" if value > 0 else "towards_legitimate"


def _summary(contributions: list[FeatureContribution], label: str, lang: str) -> str:
    towards = [c.feature for c in contributions if c.direction == "towards_phishing"][:5]
    against = [c.feature for c in contributions if c.direction == "towards_legitimate"][:5]
    parts = [t(lang, "summary_pred").format(label=label)]
    if towards:
        words = ", ".join(f"'{w}'" for w in towards)
        parts.append(t(lang, "summary_towards").format(words=words))
    if against:
        words = ", ".join(f"'{w}'" for w in against)
        parts.append(t(lang, "summary_against").format(words=words))
    return " ".join(parts)


def explain_message(
    text: str,
    pipeline: Pipeline,
    top_k: int = 10,
    background_size: int = 64,
    background_texts: list[str] | None = None,
    lang: str = "ru",
) -> Explanation:
    """Return top-K TF-IDF feature contributions for one message.

    For LogisticRegression uses coefficient × TF-IDF value as a fast linear
    attribution (equivalent spirit to LinearSHAP). Falls back to SHAP
    Explainer when the classifier is not linear.
    """
    from src.models import predict_label, predict_proba_positive

    lang = normalize_lang(lang)
    cleaned = clean_text(text)
    proba = predict_proba_positive(pipeline, [text])[0]
    label = predict_label(pipeline, [text])[0]
    name = localized_label(lang, int(label))

    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    x = vectorizer.transform([cleaned])

    contributions = _linear_contributions(clf, x, feature_names, top_k)
    if contributions is None:
        contributions = _shap_contributions(
            pipeline,
            cleaned,
            feature_names,
            top_k=top_k,
            background_size=background_size,
            background_texts=background_texts,
        )

    return Explanation(
        label=int(label),
        label_name=name,
        probability=float(proba),
        contributions=contributions,
        summary=_summary(contributions, name, lang),
        lang=lang,
    )


def _linear_contributions(clf, x, feature_names, top_k: int) -> list[FeatureContribution] | None:
    if not hasattr(clf, "coef_"):
        return None
    # Binary LR: contrib_i = coef_i * x_i (log-odds contribution)
    coef = np.asarray(clf.coef_).ravel()
    row = x.toarray().ravel()
    values = coef * row
    nonzero = np.flatnonzero(row)
    if nonzero.size == 0:
        return []
    order = nonzero[np.argsort(-np.abs(values[nonzero]))][:top_k]
    result: list[FeatureContribution] = []
    for idx in order:
        val = float(values[idx])
        result.append(
            FeatureContribution(
                feature=str(feature_names[idx]),
                shap_value=val,
                direction=_direction(val),
            )
        )
    return result


def _shap_contributions(
    pipeline: Pipeline,
    cleaned: str,
    feature_names,
    top_k: int,
    background_size: int,
    background_texts: list[str] | None,
) -> list[FeatureContribution]:
    import shap

    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    if background_texts:
        bg = vectorizer.transform(background_texts[:background_size])
    else:
        # Degenerate background: zeros with same shape — still yields local attributions.
        x = vectorizer.transform([cleaned])
        bg = x.copy()
        bg.data[:] = 0

    x = vectorizer.transform([cleaned])

    try:
        explainer = shap.Explainer(clf.predict_proba, bg)
        shap_values = explainer(x)
        # Positive class column
        vals = np.asarray(shap_values.values)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        vals = vals.ravel()
    except Exception:
        # Last resort: feature importances × tf-idf (RF)
        if hasattr(clf, "feature_importances_"):
            row = x.toarray().ravel()
            vals = clf.feature_importances_ * row
        else:
            return []

    nonzero = np.flatnonzero(np.abs(vals) > 0)
    if nonzero.size == 0:
        row = x.toarray().ravel()
        nonzero = np.flatnonzero(row)
        vals = row  # show present tokens at least
    order = nonzero[np.argsort(-np.abs(vals[nonzero]))][:top_k]
    result: list[FeatureContribution] = []
    for idx in order:
        val = float(vals[idx])
        result.append(
            FeatureContribution(
                feature=str(feature_names[idx]),
                shap_value=val,
                direction=_direction(val),
            )
        )
    return result


def explanation_to_dict(expl: Explanation) -> dict[str, Any]:
    return {
        "label": expl.label,
        "label_name": expl.label_name,
        "probability": expl.probability,
        "summary": expl.summary,
        "contributions": [
            {
                "feature": c.feature,
                "shap_value": c.shap_value,
                "direction": c.direction,
            }
            for c in expl.contributions
        ],
    }
