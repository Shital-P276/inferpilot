@echo off
setlocal
cd /d "%~dp0.."
title InferPilot Load Examples

echo [1/2] always_heavy: 25 workers, 45 seconds
python demo\demo_load.py --strategy always_heavy --workers 25 --duration 45
if errorlevel 1 goto failed

echo.
echo Pausing 5 seconds before correctness_gate_router...
timeout /t 5 /nobreak >nul

echo [2/2] correctness_gate_router: 25 workers, 45 seconds
python demo\demo_load.py --strategy correctness_gate_router --workers 25 --duration 45
if errorlevel 1 goto failed

echo.
echo Load examples finished.
pause
exit /b 0

:failed
echo.
echo A load run exited with an error. Read the message above.
pause
exit /b 1
