@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto problem
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\ricevision-ready" (
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto problem
  "%PY%" smoke_test.py
  if errorlevel 1 goto problem
  echo ready>.venv\ricevision-ready
)
echo Buka http://127.0.0.1:8531 di browser. Tekan Ctrl+C untuk berhenti.
"%PY%" -m streamlit run app.py --server.port=8531 --server.address=127.0.0.1 --server.headless=false --browser.serverAddress=127.0.0.1
if errorlevel 1 goto problem
exit /b 0
:problem
echo Periksa Python 3.10-3.12 64-bit, akses internet untuk instalasi, dan ketersediaan port 8531.
pause
exit /b 1
