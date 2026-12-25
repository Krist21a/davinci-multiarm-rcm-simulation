@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. Follow docs\QUICKSTART.md. 1>&2
    popd
    exit /b 1
)
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -B -m davinci_rcm.cli teleop %*
set "result=%errorlevel%"
popd
exit /b %result%
