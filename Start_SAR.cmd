@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if exist "sar_local_env.cmd" call "sar_local_env.cmd"
if not defined SAR_PYTHON set "SAR_PYTHON=python"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"%SAR_PYTHON%" gui\launch.py %*
if errorlevel 1 pause
