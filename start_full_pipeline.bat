@echo off
title AI-Powered Karaoke App - Full Pipeline
color 0A

echo.
echo ========================================
echo  AI-Powered Karaoke App - Full Pipeline
echo ========================================
echo.
echo This will:
echo 1. Separate vocals from all songs
echo 2. Transcribe vocals to lyrics using Tamil Whisper model
echo.
echo Processing may take 10-30 minutes depending on your hardware.
echo.
pause

cd /d "%~dp0\src"
python main.py

echo.
echo ========================================
echo  Processing Complete!
echo ========================================
echo.
pause
