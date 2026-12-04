@echo off
REM Stage 3 of the transformer phase: second seed of the main runs. Run after run_lm.bat finished.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
"%PY%" lm.py seeds
echo ===== %time% DONE. Send back results\lm and figures\
pause
