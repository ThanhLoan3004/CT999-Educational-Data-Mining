@echo off
cd /d "%~dp0"
py -3 -m venv .venv
if errorlevel 1 goto fail
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
python scripts\run_csv_experiments.py
if errorlevel 1 goto fail
python scripts\rules.py
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo ERROR: check the message above.
pause
exit /b 1
