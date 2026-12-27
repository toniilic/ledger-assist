@echo off
rem ledger-assist: run.bat = offline demo, run.bat test = tests, run.bat <command> = the CLI
cd /d "%~dp0"
set "PY=venv\Scripts\python.exe"
if exist venv\ready goto run
echo First run: creating venv and installing requirements...
py -3.12 -m venv venv 2>nul || python -m venv venv || goto fail
%PY% -m pip install -q -r requirements.txt || goto fail
type nul > venv\ready
:run
if "%~1"=="" goto demo
if /i "%~1"=="test" (%PY% -m pytest -q & goto end)
rem values from .env are used unless already set in the environment
%PY% -c "import os; [os.environ.setdefault(k.strip(), v.strip().strip(chr(39))) for k, v in (l.split(chr(61), 1) for l in (open('.env', encoding='utf-8-sig') if os.path.exists('.env') else []) if chr(61) in l and not l.lstrip().startswith(chr(35)))]; from ledger_assist.cli import main; main()" %*
goto end
:demo
if not exist out mkdir out
if exist out\demo.db del out\demo.db
set "CLI=%PY% -m ledger_assist --db out\demo.db"
echo. & echo === Offline demo with a fake model, synthetic data ===
%CLI% suggest data\train.jsonl --limit 3 --fake || goto fail
%CLI% list
%CLI% approve 1
%CLI% reject 2
%CLI% export out\train.jsonl
echo. & echo === Client messages ===
%CLI% triage data\messages.jsonl --fake
%CLI% list --messages
echo. & pause
goto end
:fail
echo FAILED. See the message above.
pause
exit /b 1
:end
