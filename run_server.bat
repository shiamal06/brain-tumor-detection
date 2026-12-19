@echo off
title NeuroScan AI - Brain Tumor Server (Port 5000)
cd /d "%~dp0"
echo ================================================================
echo Starting NeuroScan AI Web Server on Port 5000...
echo ================================================================
echo Checking Python...
python --version
if errorlevel 1 (
    echo [ERROR] Python is not found in your system PATH.
    echo Please make sure Python is installed.
    echo Alternatively, you can open index.html directly by double-clicking open_website.bat!
    pause
    exit /b
)
echo.
echo Installing/Verifying requirements...
pip install -r requirements.txt
echo.
echo Starting web server...
python app.py
pause
