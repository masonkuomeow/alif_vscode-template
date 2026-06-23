@echo off
set PYTHONUNBUFFERED=1
"C:\Users\mason\alif_slm\python\python.exe" -u "C:\Users\mason\alif_slm\deploy_setools.py" "C:\Users\mason\alif_slm_r\alif_vscode-template\out\hello\E8-HE\debug\hello.bin" --com COM3 --skip-maint
exit /b %ERRORLEVEL%
