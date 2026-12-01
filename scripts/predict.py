#!/usr/bin/env python3
"""CLI: predict + explain one message (RU/EN output)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import explain_message, explanation_to_dict
from src.i18n import DEFAULT_LANG, direction_label, normalize_lang, t
from src.models import load_bundle

DEFAULT_MODEL = ROOT / "models" / "tfidf_lr.joblib"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Predict phishing/spam for a message (RU/EN UI strings)"
    )
    parser.add_argument("text", nargs="?", help="Message text (or pass via --file)")
    parser.add_argument("--file", type=Path, help="Read message from file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--lang",
        default=DEFAULT_LANG,
        choices=["ru", "en"],
        help="UI language (default: ru)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    lang = normalize_lang(args.lang)

    if not args.model.exists():
        print(
            t(lang, "cli_model_missing").format(path=args.model),
            file=sys.stderr,
        )
        return 1

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()
    text = text.strip()
    if not text:
        print(t(lang, "cli_empty"), file=sys.stderr)
        return 1

    pipe, _ = load_bundle(args.model)
    expl = explain_message(text, pipe, top_k=args.top_k, lang=lang)
    if args.json:
        payload = explanation_to_dict(expl)
        payload["lang"] = lang
        payload["contributions"] = [
            {
                "feature": c.feature,
                "shap_value": c.shap_value,
                "direction": c.direction,
                "direction_label": direction_label(lang, c.direction),
            }
            for c in expl.contributions
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"{t(lang, 'cli_label')}: {expl.label_name} ({expl.label})")
        print(f"{t(lang, 'cli_prob')}: {expl.probability:.4f}")
        print(expl.summary)
        print(f"\n{t(lang, 'cli_top')}:")
        for c in expl.contributions:
            sign = "+" if c.shap_value >= 0 else ""
            dlabel = direction_label(lang, c.direction)
            print(f"  {sign}{c.shap_value:.4f}  {c.feature:20s}  [{dlabel}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
