@echo off
REM Embedding-LR control (see HYPOTHESES.md, "Embedding-LR control"). Laptop (RTX 4050, 6 GB): micro-batch 8, accum 4.
REM Order: width 128 (seeds 0,1), 256 (0,1), then 512 (0,1, optional). Resumable: finished runs are skipped.
REM Plug in the laptop, set the power plan to maximum performance, turn off sleep, keep the lid open.
REM If it runs out of memory, change --micro 8 to --micro 4.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (echo No .venv found - run setup.bat first. & pause & exit /b 1)
echo ===== %time% embcheck start
"%PY%" lm.py embcheck --micro 8
echo ===== %time% DONE. Send back results\lm\EMBCHECK.md (and this window's log)
pause
