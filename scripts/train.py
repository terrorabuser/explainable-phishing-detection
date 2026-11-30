#!/usr/bin/env python3
"""Train TF-IDF + Logistic Regression (primary) and Random Forest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import save_bundle, train_bundle

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=PROCESSED / "train.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic", "random_forest"],
        choices=["logistic", "random_forest"],
    )
    args = parser.parse_args()

    if not args.train.exists():
        print(f"Missing {args.train}. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    df = pd.read_csv(args.train)
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    MODELS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in args.models:
        print(f"Training {name} ...")
        pipe, meta = train_bundle(
            texts, labels, model_name=name, random_seed=args.seed
        )
        out = MODELS / f"tfidf_{'lr' if name == 'logistic' else 'rf'}.joblib"
        save_bundle(pipe, meta, out)
        meta_path = out.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": meta.model_name,
                    "dataset": meta.dataset,
                    "random_seed": meta.random_seed,
                    "n_train": meta.n_train,
                    "n_features": meta.n_features,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  saved {out} (features={meta.n_features})")
        summary[name] = str(out)

    print("Done:", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
