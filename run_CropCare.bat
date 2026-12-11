@echo off
title CropCare AI - Plant Disease Detection System
echo =======================================================
echo   Starting CropCare AI Server on Port 5050...
echo =======================================================
cd /d "%~dp0"
timeout /t 2 /nobreak >nul
start http://localhost:5050
python server.py
pause
