@echo off
title AI-Powered Karaoke App - Web Server
color 0A

echo.
echo ========================================
echo  AI-Powered Karaoke App - Web Server
echo ========================================
echo.
echo Starting Flask web server...
echo.

cd /d "%~dp0\src"
python server.py

pause
