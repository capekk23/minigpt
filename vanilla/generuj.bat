@echo off
setlocal
title MiniGPT - psani s modelem
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\MiniGPT-trenink\venv"
set "PYTHONDONTWRITEBYTECODE=1"

if not exist "%VENV%\hotovo.txt" (
    echo Nejdriv spust START.bat, ten pripravi prostredi a natrenuje model.
    pause
    exit /b 1
)
"%VENV%\Scripts\python.exe" src\generuj.py
echo.
pause
