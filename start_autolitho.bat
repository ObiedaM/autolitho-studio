@echo off
cd /d "%~dp0"
echo Launching AutoLitho Studio (Native Desktop Window)...
if exist ".venv\Scripts\pythonw.exe" (
    ".venv\Scripts\pythonw.exe" desktop_app.py
) else if exist "%USERPROFILE%\.autolitho_venv\Scripts\pythonw.exe" (
    "%USERPROFILE%\.autolitho_venv\Scripts\pythonw.exe" desktop_app.py
) else (
    pythonw desktop_app.py
)
