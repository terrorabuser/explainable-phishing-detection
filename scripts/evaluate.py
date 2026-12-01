#!/usr/bin/env python3
"""Evaluate saved models on the hold-out test set; write reports/metrics.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import compute_metrics, print_metrics_table, save_metrics
from src.models import load_bundle, predict_label, predict_proba_positive
from src.explain import explain_message

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=PROCESSED / "test.csv")
    parser.add_argument("--out", type=Path, default=REPORTS / "metrics.json")
    args = parser.parse_args()

    if not args.test.exists():
        print(f"Missing {args.test}. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    df = pd.read_csv(args.test)
    y_true = df["label"].tolist()
    texts = df["text"].tolist()

    model_files = {
        "logistic": MODELS / "tfidf_lr.joblib",
        "random_forest": MODELS / "tfidf_rf.joblib",
    }

    all_metrics = {}
    for name, path in model_files.items():
        if not path.exists():
            print(f"Skip {name}: {path} not found")
            continue
        pipe, meta = load_bundle(path)
        y_pred = predict_label(pipe, texts)
        y_proba = predict_proba_positive(pipe, texts)
        metrics = compute_metrics(y_true, y_pred, y_proba)
        metrics["meta"] = meta
        all_metrics[name] = metrics
        print(f"\n=== {name} ===")
        print(f"F1={metrics['f1']:.4f}  Acc={metrics['accuracy']:.4f}")

    if not all_metrics:
        print("No models found. Run scripts/train.py first.", file=sys.stderr)
        return 1

    print("\nSummary")
    print_metrics_table(all_metrics)
    save_metrics(all_metrics, args.out)
    print(f"\nWrote {args.out}")

    # Qualitative example explanations for the report
    lr_path = model_files["logistic"]
    if lr_path.exists():
        pipe, _ = load_bundle(lr_path)
        # Pick one spam and one ham from test if available
        examples = []
        spam_rows = df[df["label"] == 1].head(2)
        ham_rows = df[df["label"] == 0].head(1)
        for _, row in pd.concat([spam_rows, ham_rows]).iterrows():
            expl = explain_message(row["text"], pipe, top_k=8)
            examples.append(
                {
                    "text": row["text"][:240],
                    "true_label": int(row["label"]),
                    "pred_label": expl.label,
                    "probability": expl.probability,
                    "summary": expl.summary,
                    "top_features": [
                        {"feature": c.feature, "value": c.shap_value, "direction": c.direction}
                        for c in expl.contributions
                    ],
                }
            )
        examples_path = REPORTS / "explanation_examples.json"
        save_metrics({"examples": examples}, examples_path)
        print(f"Wrote {examples_path}")

        # Optional bar chart for first example
        try:
            import matplotlib.pyplot as plt

            figs = REPORTS / "figures"
            figs.mkdir(parents=True, exist_ok=True)
            if examples and examples[0]["top_features"]:
                feats = examples[0]["top_features"]
                labels = [f["feature"] for f in feats][::-1]
                vals = [f["value"] for f in feats][::-1]
                colors = ["#c0392b" if v > 0 else "#2980b9" for v in vals]
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.barh(labels, vals, color=colors)
                ax.set_title("Feature contributions (example)")
                ax.axvline(0, color="black", linewidth=0.8)
                fig.tight_layout()
                fig_path = figs / "shap_example_bar.png"
                fig.savefig(fig_path, dpi=120)
                plt.close(fig)
                print(f"Wrote {fig_path}")
        except Exception as exc:
            print(f"Figure skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
