@echo off
cd /d "%~dp0"
if not exist CT999_TEMPLATE.knwf (
 echo Export a reset one-node template named CT999_TEMPLATE.knwf here first.
 pause
 exit /b 1
)
if exist .venv\Scripts\python.exe (
 .venv\Scripts\python.exe scripts\build_knime_workflows.py --template CT999_TEMPLATE.knwf
) else (
 py -3 scripts\build_knime_workflows.py --template CT999_TEMPLATE.knwf
)
pause
