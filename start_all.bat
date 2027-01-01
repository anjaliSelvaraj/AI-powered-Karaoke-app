@echo off
title AI-Powered Karaoke App - Full Setup
color 0A

echo.
echo ========================================
echo  AI-Powered Karaoke App - Full Setup
echo ========================================
echo.
echo This will start the web server AND process all songs.
echo.
echo The server will run at: http://localhost:5000
echo.

cd /d "%~dp0\src"

REM Start server in background
start "Karaoke Server" python server.py

REM Wait a moment for server to start
timeout /t 3 /nobreak

REM Run pipeline
echo.
echo Starting song processing pipeline...
echo.
python main.py

echo.
echo ========================================
echo  Processing Complete!
echo ========================================
echo The web server is still running.
echo Open your browser and go to: http://localhost:5000
echo.
pause
