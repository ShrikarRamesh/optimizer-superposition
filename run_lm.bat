@echo off
REM Transformer phase. Resumable: rerun any time, finished runs are skipped.
REM Order: install hf hub -> download data (~400 MB) -> LR sweep (6 short runs) -> main (6 runs) -> report
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
if not exist logs mkdir logs
"%PY%" -m pip install -q huggingface_hub
"%PY%" lm.py download
if errorlevel 1 (echo DOWNLOAD FAILED - see message above. & pause & exit /b 1)
echo ===== %time% Stage 1: LR sweep
"%PY%" lm.py sweep
if errorlevel 1 (echo SWEEP STOPPED - see message above. & pause & exit /b 1)
echo ===== %time% Stage 2: main runs
"%PY%" lm.py main
echo ===== %time% DONE. Send back results\lm and figures\
pause
