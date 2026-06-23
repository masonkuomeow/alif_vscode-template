@echo off
set PYTHONUNBUFFERED=1
REM Flash stories260k_runner via SE Tools - auto-enters soft maintenance mode
REM Run from the project root directory (alif_slm_r)
cd /d "%~dp0.."
python -u deploy_setools.py "alif_vscode-template\out\stories260k_runner\E8-HE\debug\stories260k_runner.bin" --com COM3
exit /b %ERRORLEVEL%
