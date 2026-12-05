# Start the Taipy prototype from any directory.
#   powershell -ExecutionPolicy Bypass -File app\run_app.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "venv not found: $python. Run 'poetry install' in $root first."
    exit 1
}
Push-Location $root
try {
    & $python -m app.main
} finally {
    Pop-Location
}
