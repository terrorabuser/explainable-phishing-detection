"""Bilingual RU/EN strings for demo UI and CLI."""

from __future__ import annotations

from typing import Literal

Lang = Literal["ru", "en"]
DEFAULT_LANG: Lang = "ru"

LABELS = {
    "ru": {
        "positive": "фишинг/спам",
        "negative": "легитимное",
        "towards_phishing": "за фишинг",
        "towards_legitimate": "за легитимное",
    },
    "en": {
        "positive": "phishing/spam",
        "negative": "legitimate",
        "towards_phishing": "towards phishing",
        "towards_legitimate": "towards legitimate",
    },
}

UI = {
    "ru": {
        "page_title": "Объяснимая детекция фишинга",
        "title": "Объяснимая детекция фишинговых сообщений",
        "caption": "TF-IDF + логистическая регрессия с вкладом отдельных слов",
        "language": "Язык интерфейса",
        "model": "Модель",
        "dataset": "Датасет",
        "features": "Признаки",
        "message": "Сообщение",
        "placeholder": "Вставьте SMS или короткий текст письма…",
        "top_k": "Число признаков",
        "analyze": "Анализировать",
        "empty_warning": "Сначала введите сообщение.",
        "prediction": "Предсказание",
        "probability": "P(фишинг/спам)",
        "contributions": "Вклады признаков",
        "feature": "признак",
        "contribution": "вклад",
        "direction": "направление",
        "model_missing": (
            "Модель не найдена: `{path}`. "
            "Сначала выполните: `python scripts/download_data.py && "
            "python scripts/prepare_data.py && python scripts/train.py`."
        ),
        "cli_label": "Метка",
        "cli_prob": "P(фишинг/спам)",
        "cli_top": "Топ признаков",
        "cli_empty": "Пустое сообщение",
        "cli_model_missing": "Модель не найдена: {path}. Сначала запустите scripts/train.py.",
        "summary_pred": "Предсказание: {label}.",
        "summary_towards": "Слова в пользу фишинга/спама: {words}.",
        "summary_against": "Слова в пользу легитимного: {words}.",
    },
    "en": {
        "page_title": "Explainable Phishing Detection",
        "title": "Explainable phishing / spam detection",
        "caption": "TF-IDF + Logistic Regression with per-word contributions",
        "language": "UI language",
        "model": "Model",
        "dataset": "Dataset",
        "features": "Features",
        "message": "Message",
        "placeholder": "Paste an SMS or short email body here…",
        "top_k": "Top features",
        "analyze": "Analyze",
        "empty_warning": "Enter a message first.",
        "prediction": "Prediction",
        "probability": "P(phishing/spam)",
        "contributions": "Feature contributions",
        "feature": "feature",
        "contribution": "contribution",
        "direction": "direction",
        "model_missing": (
            "Model not found at `{path}`. "
            "Run `python scripts/download_data.py && python scripts/prepare_data.py && "
            "python scripts/train.py` first."
        ),
        "cli_label": "Label",
        "cli_prob": "P(phishing/spam)",
        "cli_top": "Top features",
        "cli_empty": "Empty message",
        "cli_model_missing": "Model not found: {path}. Run scripts/train.py first.",
        "summary_pred": "Prediction: {label}.",
        "summary_towards": "Words pushing towards phishing/spam: {words}.",
        "summary_against": "Words pushing towards legitimate: {words}.",
    },
}


def normalize_lang(lang: str | None) -> Lang:
    if lang is None:
        return DEFAULT_LANG
    value = lang.strip().lower()
    if value in ("ru", "rus", "russian", "рус", "русский"):
        return "ru"
    if value in ("en", "eng", "english", "англ", "английский"):
        return "en"
    return DEFAULT_LANG


def t(lang: str | None, key: str) -> str:
    code = normalize_lang(lang)
    return UI[code].get(key, UI["en"].get(key, key))


def label_name(lang: str | None, label: int) -> str:
    code = normalize_lang(lang)
    return LABELS[code]["positive" if int(label) == 1 else "negative"]


def direction_label(lang: str | None, direction: str) -> str:
    code = normalize_lang(lang)
    if direction == "towards_phishing":
        return LABELS[code]["towards_phishing"]
    return LABELS[code]["towards_legitimate"]
