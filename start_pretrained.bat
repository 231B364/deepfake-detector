@echo off
REM Start the web app with the ready-made pretrained detector (no training needed).
REM First run downloads about 1 GB of model weights from Hugging Face.
REM Usage: double-click start_pretrained.bat, or run it from Command Prompt.
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo ==^> Creating virtual environment in .venv
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error

echo ==^> Installing packages (first time takes a few minutes)
python -m pip install --upgrade pip -q
pip install -r requirements.txt -r requirements-pretrained.txt -q || goto :error

echo.
echo ==^> Starting the web app with the pretrained detector: open http://127.0.0.1:8000  (Ctrl+C to stop)
echo     The first check downloads the model and can take a few minutes.
set DFD_BACKEND=pretrained
python -m uvicorn api.main:app --port 8000
goto :eof

:error
echo.
echo Something failed. Read the message above and the "Troubleshooting" section of README.md.
pause
exit /b 1
