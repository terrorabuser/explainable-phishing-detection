"""Evaluation metrics helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["ham", "spam"], zero_division=0, output_dict=True
        ),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            metrics["roc_auc"] = None
    return metrics


def save_metrics(metrics: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def print_metrics_table(all_metrics: dict[str, dict[str, Any]]) -> None:
    header = f"{'model':<16} {'acc':>8} {'prec':>8} {'rec':>8} {'f1':>8} {'auc':>8}"
    print(header)
    print("-" * len(header))
    for name, m in all_metrics.items():
        auc = m.get("roc_auc")
        auc_s = f"{auc:.4f}" if isinstance(auc, float) else "n/a"
        print(
            f"{name:<16} {m['accuracy']:8.4f} {m['precision']:8.4f} "
            f"{m['recall']:8.4f} {m['f1']:8.4f} {auc_s:>8}"
        )
