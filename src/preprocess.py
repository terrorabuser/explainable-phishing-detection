"""Text cleaning shared by training and inference."""

from __future__ import annotations

import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-()]{7,}\d)\b")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize message text for TF-IDF.

    Replaces URLs, emails and phone-like tokens with placeholders so the
    model can learn their presence without memorizing specific values.
    """
    if text is None:
        return ""
    text = str(text).lower()
    text = _URL_RE.sub(" <url> ", text)
    text = _EMAIL_RE.sub(" <email> ", text)
    text = _PHONE_RE.sub(" <phone> ", text)
    text = re.sub(r"[^a-z0-9<>\s]", " ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def clean_series(texts) -> list[str]:
    return [clean_text(t) for t in texts]
