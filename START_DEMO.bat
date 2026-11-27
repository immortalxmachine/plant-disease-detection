@echo off
setlocal
title Plant Disease Detection - Interactive Demo
cd /d "%~dp0"

echo.
echo   ============================================================
echo     Multimodal Plant Disease Detection -- starting demo
echo   ============================================================
echo.

rem  Prefer the project's own virtual environment (torch lives there).
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" (
    echo   [!] venv not found -- falling back to the system Python.
    set "PY=python"
)

rem  Sanity-check the trained checkpoint before booting the server.
if not exist "%~dp0models\best_model.pth" (
    echo   [X] models\best_model.pth is missing.
    echo       Train the model first:  python src\train.py
    echo.
    pause
    exit /b 1
)

echo   Loading PyTorch and the trained checkpoint...
echo   Your browser will open automatically at http://127.0.0.1:7860
echo   Leave this window open. Press Ctrl+C here to stop the demo.
echo.

"%PY%" "%~dp0webapp\server.py"

echo.
echo   Demo stopped.
pause
