@echo off
set PYTHONUNBUFFERED=1
REM Flash hello.bin via SE Tools (skips maintenance if already in maintenance mode)
REM Run from the project root directory (alif_slm_r)
cd /d "%~dp0.."
python -u deploy_setools.py "alif_vscode-template\out\hello\E8-HE\debug\hello.bin" --com COM3 --skip-maint
exit /b %ERRORLEVEL%
