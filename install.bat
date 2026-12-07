@echo off
setlocal EnableExtensions
rem One-time setup on Windows: creates a private Python environment in .venv
rem so the app's packages never conflict with other Python programs.
cd /d "%~dp0"

rem Find a Python 3.10+ that can create virtual environments. The first
rem "python" on PATH is not always usable: the "embeddable" ZIP build has no
rem venv module, and the Microsoft Store alias only opens the Store. So every
rem candidate is tested, in this order: the py launcher, python on PATH, the
rem standard per-user and all-users installs, then Anaconda and Miniconda.
set "PYTHON="

where py >nul 2>nul
if not errorlevel 1 call :try_python py -3
if defined PYTHON goto :found

call :try_python python
if defined PYTHON goto :found

for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if not defined PYTHON call :try_python "%%~fD\python.exe"
)
if defined PYTHON goto :found
for /d %%D in ("%ProgramFiles%\Python3*") do (
    if not defined PYTHON call :try_python "%%~fD\python.exe"
)
if defined PYTHON goto :found

for %%P in (
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "%ProgramData%\anaconda3\python.exe"
    "%ProgramData%\miniconda3\python.exe"
    "%LOCALAPPDATA%\anaconda3\python.exe"
    "%LOCALAPPDATA%\miniconda3\python.exe"
) do (
    if not defined PYTHON if exist %%P call :try_python %%P
)
if defined PYTHON goto :found

echo.
echo No usable Python was found. The app needs Python 3.10 or newer with the
echo "venv" module. Note: the "embeddable" ZIP version of Python does not
echo include it and cannot be used.
echo Install Python from https://www.python.org/downloads/ and tick
echo "Add python.exe to PATH" during setup, then run install.bat again.
pause
exit /b 1

:found
echo Using Python: %PYTHON%

rem A .venv left half-made by an earlier failed run has no python.exe;
rem remove it so it is created again instead of failing later.
if exist .venv if not exist .venv\Scripts\python.exe (
    echo Removing an incomplete .venv from an earlier attempt...
    rmdir /s /q .venv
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

rem --- :try_python <command...> -------------------------------------------------
rem Sets PYTHON to the command if it runs Python 3.10+ and has venv and ensurepip
rem (venv needs ensurepip to put pip into the new environment).
:try_python
%* -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PYTHON=%*"
exit /b 0
