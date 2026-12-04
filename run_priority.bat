@echo off
REM Time-limited run: most important experiments first, skips Exp 4b (momentum).
REM Safe to close the window at any point: finished parts are saved; run summarize.bat after.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
echo ===== %time% 1/5 Exp 3: positive control (~5-10 min)
"%PY%" exp3_assoc_memory.py
echo ===== %time% 2/5 Exp 4: main robustness sweep (~20-40 min)
"%PY%" exp4_robustness.py
"%PY%" summarize_exp4.py
echo ===== %time% 3/5 Exp 2b: matched bias-LR control + figure (~5 min)
"%PY%" exp2_tail.py --control
"%PY%" fig_tail.py
echo ===== %time% 4/5 Exp 2: power-law tail (~5 min)
"%PY%" exp2_tail.py
echo ===== %time% 5/5 Exp 1: classic toy model (~5 min)
"%PY%" toy_superposition.py
"%PY%" analyze_exp1.py
echo ===== %time% ALL PRIORITY STEPS DONE. Copy results\ and figures\ back.
pause
