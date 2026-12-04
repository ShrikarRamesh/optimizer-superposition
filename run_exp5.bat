@echo off
REM Exp 5: pre-registered confirmation (capacity sweep). Resumable. ~15-25 min on the 4070 Ti.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
if not exist logs mkdir logs
echo ===== %time% Exp 5 start
"%PY%" exp5_capacity.py
"%PY%" analyze_contested.py
echo ===== %time% DONE. Send back results\exp5 and figures\
pause
