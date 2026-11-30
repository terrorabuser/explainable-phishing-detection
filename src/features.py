"""TF-IDF feature factory."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def make_tfidf(
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
    )
