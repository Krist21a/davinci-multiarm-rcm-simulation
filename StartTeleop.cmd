@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Please run python -B scripts/project.py setup in this folder first.
    pause
    popd
    exit /b 1
)
set PYTHONUTF8=1
".venv\Scripts\python.exe" -B scripts/project.py sim-python -- scripts/teleop/run.py %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
popd
exit /b %result%
