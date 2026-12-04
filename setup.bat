@echo off
REM One-time setup: Python venv + CUDA PyTorch + deps + GPU check.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
pause
