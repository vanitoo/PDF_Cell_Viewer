@echo off
setlocal
set "PROJECT=C:\project\PDF_Cell_Viewer"
set "INPUT=C:\project\pythonProject-OpenCV-PDF\test_out"
set "OUTPUT=%PROJECT%\autotune_results"
set "RESUME=%OUTPUT%\multi-20261203-152954-d93ac8"
cd /d "%PROJECT%" || goto fail
if not exist ".venv\Scripts\python.exe" goto fail
if not exist "%INPUT%\*.pdf" (
    echo No PDF files found in "%INPUT%".
    goto fail
)
if not exist "%RESUME%\report.json" (
    echo Resume checkpoint not found: "%RESUME%\report.json"
    echo Stopped to avoid starting a new training run by accident.
    goto fail
)
powershell -NoProfile -Command "try { $r=Invoke-RestMethod 'http://127.0.0.1:8765/api/v1/health' -TimeoutSec 5; if ($r.status -eq 'ok' -and $r.version -eq '0.3.3') { exit 0 } } catch {}; exit 1"
if errorlevel 1 (
    echo Server v0.3.3 is not responding. Run 01_Start_Server.cmd first.
    goto fail
)
title PDF Cell Viewer - AutoTune Resume
echo Resuming: "%RESUME%"
".venv\Scripts\python.exe" -u autotune.py ^
    --input-dir "%INPUT%" ^
    --trials 100 ^
    --pages-per-file 5 ^
    --consensus 0.8 ^
    --validation all ^
    --warm-start "%OUTPUT%" ^
    --output "%OUTPUT%" ^
    --resume "%RESUME%"
set "RC=%ERRORLEVEL%"
echo.
echo AutoTune exit code: %RC%
echo Results: "%RESUME%"
pause
exit /b %RC%
:fail
echo AutoTune was not started.
pause
exit /b 1
