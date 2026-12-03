@echo off
setlocal
set "PROJECT=C:\project\PDF_Cell_Viewer"
cd /d "%PROJECT%" || goto fail
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run start.cmd once to install dependencies.
    goto fail
)
powershell -NoProfile -Command "try { $r=Invoke-RestMethod 'http://127.0.0.1:8765/api/v1/health' -TimeoutSec 3; if ($r.status -eq 'ok') { exit 0 } } catch {}; exit 1" >nul 2>&1
if not errorlevel 1 (
    echo PDF Cell Viewer is already running.
    pause
    exit /b 0
)
start "PDF Cell Viewer - Server" /D "%PROJECT%" "%PROJECT%\.venv\Scripts\python.exe" -u app.py
if errorlevel 1 goto fail
echo Server launched in a separate window.
echo Keep that window open. Then run 02_AutoTune.cmd.
timeout /t 3 /nobreak >nul
exit /b 0
:fail
echo Could not start PDF Cell Viewer.
pause
exit /b 1
