@echo off
cd /d "%~dp0"
echo ============================================
echo   ServiceHive ML Model - Training...
echo ============================================
echo.
python train.py
echo.
echo ============================================
echo   Done! model.pkl aur metrics.json ban gaye.
echo ============================================
pause
