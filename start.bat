@echo off
rem Launch image-lab on Windows (double-click this file).
rem
rem Installs uv if it is missing (after asking), lets uv fetch Python and the exact
rem dependency versions in uv.lock, and opens the app in the browser. Safe to run
rem again: later starts reuse .venv and only take a few seconds.
setlocal

cd /d "%~dp0"

rem The uv installer puts the binary here; a fresh install is not yet on PATH.
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

where uv >nul 2>nul
if errorlevel 1 (
    echo image-lab needs uv ^(https://docs.astral.sh/uv/^) to install Python and its dependencies.
    choice /c YN /m "Install uv now from astral.sh"
    if errorlevel 2 (
        echo Cancelled. Install uv yourself and run this file again.
        pause
        exit /b 1
    )
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    where uv >nul 2>nul
    if errorlevel 1 (
        echo uv could not be installed. See https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
)

echo Starting image-lab. The first start downloads the dependencies and can take a few minutes.
echo Close this window or press Ctrl+C to stop the app.
rem --frozen: install exactly what uv.lock pins, so every machine gives the same numbers.
uv run --frozen streamlit run app.py
if errorlevel 1 pause
endlocal
