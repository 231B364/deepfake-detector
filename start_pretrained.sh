#!/usr/bin/env bash
# Start the web app with the ready-made pretrained detector (no training needed).
# First run downloads about 1 GB of model weights from Hugging Face.
# Usage:  bash start_pretrained.sh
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
pip install -r requirements.txt -r requirements-pretrained.txt -q

echo
echo "==> Starting the web app with the pretrained detector: open http://127.0.0.1:8000  (Ctrl+C to stop)"
echo "    The first check downloads the model and can take a few minutes."
DFD_BACKEND=pretrained python -m uvicorn api.main:app --port 8000
