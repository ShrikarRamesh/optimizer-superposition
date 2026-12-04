# Runs every experiment in order. Finished experiments are skipped, so after an interruption
# (reboot, someone closes the window) just run it again and it continues where it stopped.
#   run_all.bat            full run
#   run_all.bat quick      1-minute smoke test (writes quick_* files only)
param([string]$Mode = "full")

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { Write-Host "No .venv found - run setup.bat first." -ForegroundColor Red; exit 1 }

$q = @(); if ($Mode -eq "quick") { $q = @("--quick") }
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs\run_{0}_{1}.log" -f $Mode, (Get-Date -Format "yyyyMMdd_HHmmss")
$failed = @()

function Run($label, [string[]]$cmd) {
    Write-Host "`n### $label" -ForegroundColor Cyan
    "`n### $label  ($(Get-Date -Format 'HH:mm:ss'))  python $($cmd -join ' ')" | Out-File -Append -Encoding utf8 $log
    & $vpy @cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { $script:failed += $label; Write-Host "!! $label failed (see $log)" -ForegroundColor Red }
}

$start = Get-Date
Run "Environment check"                @("check_env.py", "--no-bench")
Run "Exp 1: classic toy model"         (@("toy_superposition.py") + $q)
Run "Exp 1: analysis"                  (@("analyze_exp1.py") + $q)
Run "Exp 2: power-law tail"            (@("exp2_tail.py") + $q)
Run "Exp 2b: matched bias-LR control"  (@("exp2_tail.py", "--control") + $q)
Run "Exp 2: main figure"               (@("fig_tail.py") + $q)
Run "Exp 3: associative-memory control" (@("exp3_assoc_memory.py") + $q)
Run "Exp 4: robustness sweep"          (@("exp4_robustness.py") + $q)
Run "Exp 4: summary"                   (@("summarize_exp4.py") + $q)
Run "Exp 4b: Muon momentum 0.9"        (@("exp4_robustness.py", "--muon-momentum", "0.9") + $q)
Run "Exp 4b: summary"                  (@("summarize_exp4.py", "--tag", "exp4_mom0.9") + $q)

$mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
if ($failed.Count -eq 0) {
    Write-Host "`nALL DONE in $mins min. Results: results\   Figures: figures\   Log: $log" -ForegroundColor Green
} else {
    Write-Host "`nFinished in $mins min with failures: $($failed -join ', '). Log: $log" -ForegroundColor Yellow
    exit 1
}
