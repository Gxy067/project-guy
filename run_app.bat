@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ===============================================================================
echo          STARTING ANIMAL IMAGE CLASSIFIER - DESKTOP APPLICATION
echo ===============================================================================
echo.

python src/app.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application closed with an error.
    pause
)
