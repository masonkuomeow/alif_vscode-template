@echo off
set PYTHONUNBUFFERED=1
REM Flash stories260k_runner via SE Tools - auto-enters soft maintenance mode
"C:\Users\mason\alif_slm\python\python.exe" -u "C:\Users\mason\alif_slm\deploy_setools.py" "C:\Users\mason\alif_slm_r\alif_vscode-template\out\stories260k_runner\E8-HE\debug\stories260k_runner.bin" --com COM3
exit /b %ERRORLEVEL%
