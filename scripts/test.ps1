# Full local test run (CPU only, synthetic data, no network, no training on real data).
# Usage (repo root):  powershell -File scripts/test.ps1 [extra pytest args]
# Needs:              uv sync --extra web --extra dev
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    uv run --extra web --extra dev python -m pytest @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Push-Location web_app
    try {
        uv run --extra web --extra dev python manage.py test
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally { Pop-Location }
} finally { Pop-Location }
