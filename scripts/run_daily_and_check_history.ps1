$ErrorActionPreference = "Stop"

# Bu script scripts/ altinda; repo kok = bir ust dizin
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repoRoot

if (-not (Test-Path "reports\history")) {
  New-Item -ItemType Directory -Path "reports\history" | Out-Null
}

$before = @()
try {
  $before = Get-ChildItem -File "reports\history" | Select-Object -ExpandProperty Name
} catch {
  $before = @()
}

Write-Host "RUN_COMMAND_START"
Write-Host "cmd /c ""run_daily.bat"""
Write-Host "RUN_COMMAND_END"

cmd /c ".\run_daily.bat"
$exitCode = $LASTEXITCODE

Write-Host "EXIT_CODE=$exitCode"

$after = @()
try {
  $after = Get-ChildItem -File "reports\history" | Select-Object -ExpandProperty Name
} catch {
  $after = @()
}

$new = Compare-Object -ReferenceObject $before -DifferenceObject $after |
  Where-Object { $_.SideIndicator -eq "=>" } |
  Select-Object -ExpandProperty InputObject

Write-Host "NEW_HISTORY_FILES_START"
if ($null -eq $new -or $new.Count -eq 0) {
  Write-Host "(none)"
} else {
  $new | ForEach-Object { Write-Host $_ }
}
Write-Host "NEW_HISTORY_FILES_END"

exit $exitCode

