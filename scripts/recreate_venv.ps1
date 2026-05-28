# Proje tasindiktan sonra venv'i temiz sekilde yeniden olusturur.
# Kullanim (repo kokunden): .\scripts\recreate_venv.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "Repo: $RepoRoot"

$venvPath = Join-Path $RepoRoot "venv"
if (Test-Path $venvPath) {
    Write-Host "Eski venv kaldiriliyor..."
    Remove-Item -Recurse -Force $venvPath
}

Write-Host "Yeni venv olusturuluyor..."
python -m venv $venvPath

$pip = Join-Path $venvPath "Scripts\pip.exe"
& $pip install --upgrade pip
& $pip install -r (Join-Path $RepoRoot "requirements.txt")
if (Test-Path (Join-Path $RepoRoot "requirements-dev.txt")) {
    & $pip install -r (Join-Path $RepoRoot "requirements-dev.txt")
}

$py = Join-Path $venvPath "Scripts\python.exe"
Write-Host "Dogrulama: $py"
& $py -c "import pandas, yaml, dotenv; print('venv hazir')"

Write-Host ""
Write-Host "Tamam. Sonraki adim:"
Write-Host "  .\venv\Scripts\activate"
Write-Host "  python -m src.preflight_check_engine"
