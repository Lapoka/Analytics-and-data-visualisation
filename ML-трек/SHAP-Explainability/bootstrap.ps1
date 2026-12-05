# Bootstrap without Poetry: local venv + pinned dependencies from requirements.lock.
# Windows PowerShell:  powershell -ExecutionPolicy Bypass -File bootstrap.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $here ".venv"
$py = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Creating virtual environment in $venv ..."
    python -m venv $venv
}

# requirements.lock may keep the author's machine line `-e <path>`; pip fails on it
# elsewhere, so only pinned third-party packages are installed.
$req = Join-Path $env:TEMP "iavd_requirements.txt"
Get-Content -LiteralPath (Join-Path $here "requirements.lock") -Encoding UTF8 |
    Where-Object { $_.Trim() -and $_ -notmatch '^\s*#' -and $_ -notmatch '^\s*-e\s' } |
    Set-Content -LiteralPath $req -Encoding ASCII

Write-Host "Installing pinned dependencies (requirements.lock) ..."
& $py -m pip install --upgrade pip
& $py -m pip install -r $req

& $py -c "import importlib.metadata as m; print({p: m.version(p) for p in ('pandas','pyarrow','scikit-learn','lightgbm','shap','taipy')})"
Write-Host ""
Write-Host "Done. Self-check of the course model:"
Write-Host "  & '$py' '$here\models\lgbm_gate1__v001\predict_demo.py'"
Write-Host "Note (Windows): import course_ml (or lightgbm) before pandas/pyarrow in your scripts."
