@echo off
REM Final runs (~2.5 h on the 4070 Ti). Resumable: rerun to continue where it stopped.
REM 1) toy LR-grid extension (~5-10 min)
REM 2) LM: AdamW at LR 0.003 for widths 256/512, seeds 0/1 (4 runs, ~1 h)
REM 3) LM: AdamW -> Muon switch at 30%, widths 128/256/512, seeds 0/1 (6 runs, ~1.5 h)
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
echo ===== %time% final runs start
"%PY%" mech_rep.py extend
"%PY%" lm.py final
echo ===== %time% DONE. Send back results\mech_rep\REPORT.md and results\lm\FINAL.md (or this window's log)
pause
