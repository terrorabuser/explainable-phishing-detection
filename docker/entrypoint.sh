#!/bin/sh
set -e

# If the model volume is empty or missing, rebuild from sample data.
if [ ! -f models/tfidf_lr.joblib ]; then
  echo "[entrypoint] Model missing — preparing sample data and training logistic model..."
  python scripts/prepare_data.py --sample
  python scripts/train.py --models logistic
fi

exec "$@"
