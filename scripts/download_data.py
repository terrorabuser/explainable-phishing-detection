#!/usr/bin/env python3
"""Download SMS Spam Collection (UCI) into data/raw/."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
# UCI ML repository mirror of SMS Spam Collection
URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)
FALLBACK_URL = (
    "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
)


def download_uci(dest: Path) -> Path:
    print(f"Downloading UCI SMS Spam Collection from {URL} ...")
    resp = requests.get(URL, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        # Prefer SMSSpamCollection file
        target = next((n for n in names if n.endswith("SMSSpamCollection")), names[0])
        out = dest / "SMSSpamCollection"
        out.write_bytes(zf.read(target))
    print(f"Saved {out} ({out.stat().st_size} bytes)")
    return out


def download_fallback(dest: Path) -> Path:
    """Fallback: Kaggle-style CSV (v1=label, v2=text) from a public GitHub mirror."""
    print(f"UCI failed; trying fallback CSV from {FALLBACK_URL} ...")
    resp = requests.get(FALLBACK_URL, timeout=120)
    resp.raise_for_status()
    # Convert to TSV label\\ttext like UCI format
    import pandas as pd

    df = pd.read_csv(io.BytesIO(resp.content), encoding="latin-1")
    # Common columns: v1/v2 or label/text
    cols = {c.lower(): c for c in df.columns}
    label_col = cols.get("v1") or cols.get("label") or df.columns[0]
    text_col = cols.get("v2") or cols.get("text") or df.columns[1]
    out = dest / "SMSSpamCollection"
    lines = [f"{row[label_col]}\t{row[text_col]}" for _, row in df.iterrows()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out} ({out.stat().st_size} bytes)")
    return out


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        download_uci(RAW_DIR)
    except Exception as exc:
        print(f"Primary download failed: {exc}", file=sys.stderr)
        try:
            download_fallback(RAW_DIR)
        except Exception as exc2:
            print(f"Fallback download failed: {exc2}", file=sys.stderr)
            print(
                "Place SMSSpamCollection manually in data/raw/ "
                "(TSV: label\\ttext) or use data/sample/ for a tiny fixture.",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
