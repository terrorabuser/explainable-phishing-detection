#!/usr/bin/env python3
"""CLI: predict + explain one message."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import explain_message, explanation_to_dict
from src.models import load_bundle

DEFAULT_MODEL = ROOT / "models" / "tfidf_lr.joblib"


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict phishing/spam for a message")
    parser.add_argument("text", nargs="?", help="Message text (or pass via --file)")
    parser.add_argument("--file", type=Path, help="Read message from file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"Model not found: {args.model}. Run scripts/train.py first.", file=sys.stderr)
        return 1

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()
    text = text.strip()
    if not text:
        print("Empty message", file=sys.stderr)
        return 1

    pipe, _ = load_bundle(args.model)
    expl = explain_message(text, pipe, top_k=args.top_k)
    if args.json:
        print(json.dumps(explanation_to_dict(expl), indent=2, ensure_ascii=False))
    else:
        print(f"Label: {expl.label_name} ({expl.label})")
        print(f"P(phishing/spam): {expl.probability:.4f}")
        print(expl.summary)
        print("\nTop features:")
        for c in expl.contributions:
            sign = "+" if c.shap_value >= 0 else ""
            print(f"  {sign}{c.shap_value:.4f}  {c.feature:20s}  [{c.direction}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
