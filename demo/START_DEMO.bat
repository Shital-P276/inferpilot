@echo off
setlocal
cd /d "%~dp0.."
title InferPilot Demo

set "PY="
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    where py >nul 2>nul && set "PY=py"
)
if not defined PY (
    echo.
    echo ERROR: Python was not found.
    echo Install Python or run this from a machine with Python on PATH.
    echo.
    pause
    exit /b 1
)

echo Starting InferPilot demo with %PY% ...
"%PY%" demo\app.py %*
if errorlevel 1 (
    echo.
    echo The demo exited with an error. Read the message above.
    pause
)
endlocal
