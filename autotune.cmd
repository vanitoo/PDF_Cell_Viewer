@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Start the portal with start.cmd first.
  exit /b 1
)
.venv\Scripts\python.exe autotune.py %*
