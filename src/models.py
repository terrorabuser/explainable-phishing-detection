"""Train / load classifier bundles (vectorizer + model)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.features import make_tfidf
from src.preprocess import clean_series

ModelName = Literal["logistic", "random_forest"]


@dataclass
class BundleMeta:
    model_name: str
    dataset: str
    random_seed: int
    n_train: int
    n_features: int
    positive_label: str = "spam"
    negative_label: str = "ham"


def build_pipeline(model_name: ModelName, random_seed: int = 42) -> Pipeline:
    vectorizer = make_tfidf()
    if model_name == "logistic":
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_seed,
            solver="liblinear",
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=random_seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def train_bundle(
    texts,
    labels,
    model_name: ModelName = "logistic",
    random_seed: int = 42,
    dataset: str = "sms_spam_collection",
) -> tuple[Pipeline, BundleMeta]:
    cleaned = clean_series(texts)
    pipe = build_pipeline(model_name, random_seed=random_seed)
    pipe.fit(cleaned, labels)
    n_features = len(pipe.named_steps["tfidf"].get_feature_names_out())
    meta = BundleMeta(
        model_name=model_name,
        dataset=dataset,
        random_seed=random_seed,
        n_train=len(cleaned),
        n_features=n_features,
    )
    return pipe, meta


def save_bundle(pipe: Pipeline, meta: BundleMeta, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "meta": asdict(meta)}, path)


def load_bundle(path: Path | str) -> tuple[Pipeline, dict[str, Any]]:
    obj = joblib.load(path)
    return obj["pipeline"], obj["meta"]


def predict_proba_positive(pipe: Pipeline, texts) -> list[float]:
    cleaned = clean_series(texts)
    proba = pipe.predict_proba(cleaned)
    # Assume binary; class 1 is the positive (spam/phishing) class.
    classes = list(pipe.named_steps["clf"].classes_)
    pos_idx = classes.index(1) if 1 in classes else 1
    return proba[:, pos_idx].tolist()


def predict_label(pipe: Pipeline, texts) -> list[int]:
    cleaned = clean_series(texts)
    return pipe.predict(cleaned).tolist()
