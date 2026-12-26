@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not defined DAVINCI_CHOLE_PYTHON if exist ".chole-python.local" set /p "DAVINCI_CHOLE_PYTHON="<".chole-python.local"
if not defined DAVINCI_CHOLE_PYTHON if exist ".venv-chole\Scripts\python.exe" set "DAVINCI_CHOLE_PYTHON=.venv-chole\Scripts\python.exe"
if not defined DAVINCI_CHOLE_PYTHON set "DAVINCI_CHOLE_PYTHON=python"
"%DAVINCI_CHOLE_PYTHON%" -B -m davinci_rcm.cli teleop --backend chole %*
set "result=%errorlevel%"
popd
exit /b %result%
