#!/usr/bin/env python3
"""Prepare stratified train/test CSVs from raw SMS Spam Collection."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DEFAULT = ROOT / "data" / "raw" / "SMSSpamCollection"
SAMPLE_DEFAULT = ROOT / "data" / "sample" / "messages.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

LABEL_MAP = {"ham": 0, "spam": 1, "legitimate": 0, "phishing": 1}


def load_uci_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label_raw", "text"],
        encoding="utf-8",
        on_bad_lines="skip",
        engine="python",
    )
    return df


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "label_raw" not in df.columns and "label" in df.columns:
        # numeric label already
        if df["label"].dtype != object:
            return df.rename(columns={"label": "label"})[["label", "text"]]
        df = df.rename(columns={"label": "label_raw"})
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    if "label" in df.columns and "label_raw" not in df.columns:
        out = df[["label", "text"]].copy()
        out["text"] = out["text"].astype(str)
        out = out.dropna(subset=["text"])
        out = out[out["text"].str.strip().astype(bool)]
        return out.reset_index(drop=True)

    df = df.copy()
    df["label_raw"] = df["label_raw"].astype(str).str.strip().str.lower()
    df["label"] = df["label_raw"].map(LABEL_MAP)
    unknown = df["label"].isna().sum()
    if unknown:
        print(f"Dropping {unknown} rows with unknown labels")
        df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().astype(bool)]
    return df[["label", "text"]].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW_DEFAULT)
    parser.add_argument("--sample", action="store_true", help="Use tiny sample fixture")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    if args.sample or not args.raw.exists():
        src = SAMPLE_DEFAULT
        if not args.raw.exists() and not args.sample:
            print(f"Raw file missing ({args.raw}); falling back to sample fixture.")
        print(f"Loading sample fixture: {src}")
        df = normalize(load_csv(src))
    else:
        print(f"Loading: {args.raw}")
        df = normalize(load_uci_tsv(args.raw))

    print(f"Total messages: {len(df)}")
    print("Class balance:")
    print(df["label"].value_counts().rename({0: "ham/legit", 1: "spam/phishing"}))

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Wrote {train_path} ({len(train_df)} rows)")
    print(f"Wrote {test_path} ({len(test_df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
