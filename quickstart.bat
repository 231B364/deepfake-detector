@echo off
REM One-command demo for Windows:
REM   creates a virtual environment, installs packages, builds a small synthetic
REM   dataset, trains a model, evaluates it and starts the web app.
REM Usage: double-click quickstart.bat, or run it from Command Prompt.
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo ==^> Creating virtual environment in .venv
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error

echo ==^> Installing packages (first time takes a few minutes)
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q || goto :error

echo ==^> Generating synthetic demo dataset
python scripts\make_demo_dataset.py --out data\demo || goto :error

echo ==^> Training a small CNN (CPU friendly, ~2-4 minutes)
python -m deepfake_detector.train --data-dir data\demo --model simple_cnn --img-size 128 --epochs 5 || goto :error

echo ==^> Evaluating on the test split
python -m deepfake_detector.evaluate --data-dir data\demo --out-dir outputs\eval_demo --robustness || goto :error

echo.
echo ==^> Starting the web app: open http://127.0.0.1:8000  (Ctrl+C to stop)
python -m uvicorn api.main:app --port 8000
goto :eof

:error
echo.
echo Something failed. Read the message above and the "Troubleshooting" section of README.md.
pause
exit /b 1
