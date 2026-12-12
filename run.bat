@echo off
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:5003"
"%PY%" app.py
pause
