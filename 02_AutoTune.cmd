@echo off
setlocal
set "PROJECT=%~dp0"
set "INPUT=C:\project\pythonProject-OpenCV-PDF\test_out"
set "OUTPUT=%PROJECT%autotune_results"
cd /d "%PROJECT%" || goto fail
if not exist ".venv\Scripts\python.exe" goto fail
if not exist "%INPUT%\*.pdf" (
    echo No PDF files found in "%INPUT%".
    goto fail
)
powershell -NoProfile -Command "try { $r=Invoke-RestMethod 'http://127.0.0.1:8765/api/v1/health' -TimeoutSec 5; if ($r.status -eq 'ok' -and $r.version -eq '0.3.3') { exit 0 } } catch {}; exit 1"
if errorlevel 1 (
    echo Server v0.3.3 is not responding. Run 01_Start_Server.cmd first.
    goto fail
)
title PDF Cell Viewer - AutoTune
echo.
echo [1] Start NEW training
echo [2] Resume latest compatible unfinished training
echo [3] Exit
choice /c 123 /n /m "Select [1/2/3]: "
if errorlevel 3 exit /b 0
if errorlevel 2 goto resume
if errorlevel 1 goto new
goto fail
:new
echo Starting new training. Previous results will be preserved.
".venv\Scripts\python.exe" -u autotune.py ^
    --input-dir "%INPUT%" ^
    --trials 100 ^
    --pages-per-file 5 ^
    --consensus 0.8 ^
    --validation all ^
    --warm-start "%OUTPUT%" ^
    --output "%OUTPUT%"
set "RC=%ERRORLEVEL%"
goto done
:resume
set "RESUME="
for /f "usebackq delims=" %%D in (`.venv\Scripts\python.exe find_resume.py "%INPUT%" "%OUTPUT%"`) do set "RESUME=%%D"
if not defined RESUME (
    echo No compatible unfinished checkpoint found.
    echo If the PDF collection changed, choose option 1 for a new run.
    goto fail
)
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
goto done
:done
echo.
echo AutoTune exit code: %RC%
echo Results folder: "%OUTPUT%"
pause
exit /b %RC%
:fail
echo AutoTune was not started.
pause
exit /b 1
