#!/usr/bin/env bash
# One-command demo for macOS / Linux:
#   creates a virtual environment, installs packages, builds a small synthetic
#   dataset, trains a model, evaluates it and starts the web app.
# Usage:  bash quickstart.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "==> Creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Installing packages (first time takes a few minutes)"
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "==> Generating synthetic demo dataset"
python scripts/make_demo_dataset.py --out data/demo

echo "==> Training a small CNN (CPU friendly, ~2-4 minutes)"
python -m deepfake_detector.train --data-dir data/demo --model simple_cnn --img-size 128 --epochs 5

echo "==> Evaluating on the test split"
python -m deepfake_detector.evaluate --data-dir data/demo --out-dir outputs/eval_demo --robustness

echo
echo "==> Starting the web app: open http://127.0.0.1:8000  (Ctrl+C to stop)"
python -m uvicorn api.main:app --port 8000
