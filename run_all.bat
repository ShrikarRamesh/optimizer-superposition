@echo off
REM Run all experiments (resumable).  Usage: run_all.bat   or   run_all.bat quick
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %1
pause
