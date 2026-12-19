@echo off
REM Opens Vikings Drill Studio 1080p as Administrator (Main Windows 1920x1080 Drill Mode + F8 Capture Tab).
cd /d "%~dp0"
net session >nul 2>&1
if %errorlevel% neq 0 (
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)
".venv\Scripts\python.exe" -m ryl_ai_bot.cli --config config/drill_1920x1080.yaml ui
pause
