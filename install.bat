@echo off
rem One-time setup on Windows: creates a private Python environment in .venv
rem so the app's packages never conflict with other Python programs.
cd /d "%~dp0"

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    set PYTHON=py -3
) else (
    set PYTHON=python
)

%PYTHON% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if %ERRORLEVEL% NEQ 0 (
    echo Python 3.10 or newer is required. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup.
    pause
    exit /b 1
)

if not exist .venv (
    echo Creating virtual environment...
    %PYTHON% -m venv .venv || goto :error
)

echo Installing packages...
.venv\Scripts\python.exe -m pip install --upgrade pip || goto :error
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error

if not exist .env (
    copy .env.example .env >nul
    echo Created .env - open it and paste your GROQ_API_KEY and GEMINI_API_KEY.
)

rem "if errorlevel" is evaluated when the line runs; %ERRORLEVEL% inside a
rem parenthesised block would be expanded too early.
if exist ffmpeg_bin\ffmpeg.exe goto :ffmpeg_ok
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo.
    echo FFmpeg is not installed. Download a build from https://www.gyan.dev/ffmpeg/builds/
    echo and copy ffmpeg.exe and ffprobe.exe into the ffmpeg_bin folder.
)
:ffmpeg_ok

echo.
echo Setup complete. Start the app with run.bat
pause
exit /b 0

:error
echo.
echo Setup failed. Please check the messages above.
pause
exit /b 1
