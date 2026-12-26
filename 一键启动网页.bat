@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo   ============================================
echo   Leaf-disease web app is starting...
echo   Loading the model takes ~10s, then your browser opens automatically.
echo   Close this window to stop the app.
echo   ============================================
echo.

python -m src.app
pause
