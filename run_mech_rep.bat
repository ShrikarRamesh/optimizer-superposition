@echo off
REM Mechanism replication + AdamW-then-Muon schedule (toy models). Resumable: rerun to continue.
REM 3 configs x 6 optimizer arms x 10 seeds, plus 4 switch points. Uses the GPU if there is one.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
echo ===== %time% mechanism replication start
"%PY%" mech_rep.py run
echo ===== %time% DONE. Send back results\mech_rep\REPORT.md (or this window's log)
pause
