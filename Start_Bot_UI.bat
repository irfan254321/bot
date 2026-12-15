@echo off
REM Opens the Vikings AI Studio control deck as Administrator (required to send input to Minia.exe).
cd /d "%~dp0"
net session >nul 2>&1
if %errorlevel% neq 0 (
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)
".venv\Scripts\python.exe" -m ryl_ai_bot.cli ui
pause
