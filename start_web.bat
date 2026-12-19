@echo off
cd /d "%~dp0"
echo Starting AutoLitho Studio Web Server at http://127.0.0.1:8088 ...
start "" http://127.0.0.1:8088
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run.py
) else if exist "%USERPROFILE%\.autolitho_venv\Scripts\python.exe" (
    "%USERPROFILE%\.autolitho_venv\Scripts\python.exe" run.py
) else (
    python run.py
)
pause
