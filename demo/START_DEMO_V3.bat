@echo off
cd /d "%~dp0\.."
echo Starting InferPilot demo (Docker must already be running)...
(py -3 demo\app_v3.py || python demo\app_v2.py)
pause
