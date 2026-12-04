@echo off
REM Learning-rate check (~40 min on the 4070 Ti). Resumable: rerun to continue.
REM A) 3 short sweep runs past the old grid edges (AdamW 0.003, 0.008; Muon 0.005)
REM B) AdamW at width 128 with LR 0.003, seeds 0 and 1 (2 full runs)
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
echo ===== %time% LR check start
"%PY%" lm.py lrcheck
echo ===== %time% DONE. Send back results\lm\LRCHECK.md (or this window's log)
pause
