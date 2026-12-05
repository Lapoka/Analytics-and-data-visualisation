@echo off
rem Start the Taipy prototype from any directory (cmd.exe or double-click).
setlocal
set "ROOT=%~dp0.."
pushd "%ROOT%"
if not exist ".venv\Scripts\python.exe" (
    echo venv not found: run "poetry install" in %ROOT%
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -m app.main
popd
endlocal
