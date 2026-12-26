@echo off
cd /d "%~dp0"
set ARGS=%*
if "%ARGS%"=="" set ARGS=--agc --threshold 0.5 --nearmiss 0.15
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" wake_listen.py %ARGS%
) else (
    python wake_listen.py %ARGS%
)
pause
