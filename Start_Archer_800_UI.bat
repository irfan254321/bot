@echo off
REM Opens Vikings Archer Studio 800x600 as Administrator (Guest VM 800x600 Archer Solo + AHK + F8 Capture Tab).
cd /d "%~dp0"
net session >nul 2>&1
if %errorlevel% neq 0 (
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)
".venv\Scripts\python.exe" -m ryl_ai_bot.cli --config config/archer_800x600.yaml ui
pause
