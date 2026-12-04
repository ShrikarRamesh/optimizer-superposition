@echo off
REM Run this if you stopped run_priority.bat early: builds tables/figures from whatever finished.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if exist results\exp4 "%PY%" summarize_exp4.py
if exist results\exp2b_control_bias.json "%PY%" fig_tail.py
if exist results\exp1_classic.json "%PY%" analyze_exp1.py
echo Done. Copy results\ and figures\ back.
pause
