@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

cd /d "%~dp0"

echo ================================================================
echo  CMDF-Net Demo - One-click Launcher
echo ================================================================
echo.

REM ---------- 1. Prefer the user's existing EdgeYOLO conda environment ----------
set "PY="
set "PINNED_PY=E:\Codes\edgeyolo-main\edgeyolo\python.exe"
set USING_ACTIVE_ENV=
set ACTIVE_ENV_NAME=

if exist "!PINNED_PY!" (
    set "PY=!PINNED_PY!"
    echo [INFO] Using pinned Python environment:
    echo        !PY!
    "!PY!" --version
    echo.
    goto CHECK_DEPS
)

REM ---------- 2. Reuse active environment if possible ----------
if defined CONDA_DEFAULT_ENV (
    where python >nul 2>&1 && set PY=python
    if not "!PY!"=="" (
        set USING_ACTIVE_ENV=1
        set ACTIVE_ENV_NAME=conda: !CONDA_DEFAULT_ENV!
    )
)

if "!USING_ACTIVE_ENV!"=="" if defined VIRTUAL_ENV (
    where python >nul 2>&1 && set PY=python
    if not "!PY!"=="" (
        set USING_ACTIVE_ENV=1
        set ACTIVE_ENV_NAME=venv: !VIRTUAL_ENV!
    )
)

if not "!USING_ACTIVE_ENV!"=="" (
    echo [INFO] Using active environment: !ACTIVE_ENV_NAME!
    python --version
    echo.
    goto CHECK_DEPS
)

REM ---------- 3. Fall back to local .venv ----------
where py >nul 2>&1 && set PY=py -3
if "!PY!"=="" where python >nul 2>&1 && set PY=python
if "!PY!"=="" (
    echo [ERROR] Python not found in PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo Be sure to check "Add Python to PATH" during install.
    echo.
    pause
    exit /b 1
)

echo [INFO] Python launcher: !PY!
!PY! --version
echo.

if not exist .venv (
    echo [SETUP] Creating virtual environment in .venv ...
    !PY! -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

if not exist .venv\.installed (
    echo [SETUP] Installing dependencies into local .venv, this may take 5-10 minutes ...
    !PY! -m pip install --upgrade pip
    !PY! -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        echo Try opening this file in a text editor and check Internet/pip mirror.
        pause
        exit /b 1
    )
    echo done > .venv\.installed
    echo.
    echo [SETUP] Dependencies installed.
    echo.
)
goto LAUNCH

:CHECK_DEPS
!PY! -c "import torch, torchvision, cv2, numpy, matplotlib, yaml, gradio" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Active environment is missing required packages.
    echo [SETUP] Installing dependencies into current environment ...
    !PY! -m pip install --upgrade pip
    !PY! -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies into current environment.
        echo Try opening this file in a text editor and check Internet/pip mirror.
        pause
        exit /b 1
    )
    echo.
    echo [SETUP] Dependencies installed.
    echo.
)

:LAUNCH
REM ---------- 3. Launch demo ----------
echo ================================================================
echo  Starting CMDF-Net demo ...
echo  After model loads, open your browser to:  http://localhost:7860
echo  Press Ctrl+C in this window to stop.
echo ================================================================
echo.

!PY! demo.py %*

echo.
echo [INFO] Demo stopped.
pause
