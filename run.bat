@echo off
cd /d "%~dp0"
echo Starting Auto Subtitler...

if not exist .venv\Scripts\python.exe (
    echo The app is not installed yet. Running install.bat first...
    call install.bat || exit /b 1
)

echo Please wait while the application loads...
echo.
.venv\Scripts\python.exe app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ----------------------------------------------------
    echo The application stopped with an error.
    echo Details are in logs\app.log - attach it to bug reports.
    echo ----------------------------------------------------
    pause
)
