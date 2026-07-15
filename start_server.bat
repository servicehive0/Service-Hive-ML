@echo off
cd /d "%~dp0"
echo ============================================
echo   ServiceHive ML Server - Starting...
echo ============================================
echo.
echo Yeh window khuli rehne dein jab tak demo chal raha hai.
echo Band karne ke liye is window ko close kar dein.
echo.
python -m uvicorn app:app --host 127.0.0.1 --port 8001
pause
