# toysup one-time setup for Windows + NVIDIA GPU (RTX 4070 Ti / any RTX 30xx-50xx).
# Run via setup.bat (double-click), or:  powershell -ExecutionPolicy Bypass -File setup_windows.ps1
# Safe to re-run: it reuses .venv and only reinstalls torch if CUDA is not working.

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
function Step($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }
function Fail($m) { Write-Host "`nSETUP FAILED: $m" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------- 1. NVIDIA driver
Step "Checking NVIDIA driver"
$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
if (-not $smi -and (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe")) { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
$driverCuda = $null
if ($smi) {
    $smiOut = (& $smi) -join "`n"
    if ($smiOut -match "CUDA Version:\s*(\d+)\.(\d+)") { $driverCuda = [int]$Matches[1] * 10 + [int]$Matches[2] }
    $gpuLine = (& $smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join "; "
    Write-Host "GPU: $gpuLine"
    Write-Host ("Max CUDA supported by driver: " + ($(if ($driverCuda) { "{0}.{1}" -f [math]::Floor($driverCuda/10), ($driverCuda%10) } else { "unknown" })))
} else {
    Write-Warning "nvidia-smi not found. Install/update the NVIDIA driver for your RTX GPU (nvidia.com/drivers), then re-run. Continuing; CUDA will be checked again at the end."
}

# ---------------------------------------------------------------- 2. Python 3.10-3.13
Step "Finding Python (3.10 - 3.13)"
$pyCmd = $null
foreach ($cand in @(@("py","-3.12"), @("py","-3.11"), @("py","-3.13"), @("py","-3.10"), @("python"))) {
    if ($cand -is [string]) { $cand = @($cand) }
    $exe = $cand[0]; $rest = @($cand | Select-Object -Skip 1)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    $ver = & $exe @rest -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -eq 0 -and $ver -match "^3\.(1[0-3])$") { $pyCmd = $cand; Write-Host "Using: $($cand -join ' ') (Python $ver)"; break }
}
if (-not $pyCmd) {
    Write-Warning "No Python 3.10-3.13 found. Trying: winget install Python.Python.3.12"
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
        Fail "Python was just installed. CLOSE this window and run setup.bat again."
    }
    Fail "Install Python 3.12 from python.org (tick 'Add python.exe to PATH'), then run setup.bat again."
}

# ---------------------------------------------------------------- 3. venv
Step "Creating virtual environment .venv"
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) {
    $exe = $pyCmd[0]; $rest = @($pyCmd | Select-Object -Skip 1)
    & $exe @rest -m venv .venv
    if (-not (Test-Path $vpy)) { Fail "could not create .venv" }
}
& $vpy -m pip install --upgrade pip --quiet

# ---------------------------------------------------------------- 4. PyTorch with CUDA
Step "Installing PyTorch (CUDA build)"
& $vpy -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "PyTorch with working CUDA already installed - skipping."
} else {
    # newest first; only tags the driver supports. RTX 40-series (Ada, sm_89) works with all of them.
    $tags = @(@("cu130",130), @("cu129",129), @("cu128",128), @("cu126",126), @("cu124",124), @("cu121",121))
    if ($driverCuda) { $tags = @($tags | Where-Object { $_[1] -le $driverCuda }) }
    $ok = $false
    foreach ($t in $tags) {
        $tag = $t[0]
        Write-Host "Trying torch from https://download.pytorch.org/whl/$tag ..."
        & $vpy -m pip uninstall -y torch --quiet 2>$null
        & $vpy -m pip install torch --index-url "https://download.pytorch.org/whl/$tag"
        if ($LASTEXITCODE -ne 0) { Write-Host "  no build for $tag (or download failed), trying next"; continue }
        & $vpy -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -eq 0) { Write-Host "  CUDA works with $tag" -ForegroundColor Green; $ok = $true; break }
        Write-Host "  installed but CUDA not usable with $tag, trying next"
    }
    if (-not $ok) {
        Write-Warning "Could not get a CUDA build working. Installing CPU torch so the code still runs (slow)."
        Write-Warning "Fix: update the NVIDIA driver, then delete the .venv folder and run setup.bat again."
        & $vpy -m pip install torch
    }
}

# ---------------------------------------------------------------- 5. other deps + lock file
Step "Installing numpy, matplotlib"
& $vpy -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) { Fail "pip install -r requirements.txt failed (network/proxy? see README)" }
& $vpy -m pip freeze | Out-File -Encoding ascii requirements-lock.txt

# ---------------------------------------------------------------- 6. verify
Step "Verifying environment (GPU check + speed benchmark, ~1 min)"
& $vpy check_env.py --require-cuda
if ($LASTEXITCODE -ne 0) { Fail "CUDA not working - see messages above and README troubleshooting." }
Write-Host "`nSETUP COMPLETE. Next: double-click run_all.bat (or 'run_all.bat quick' for a 1-minute smoke test)." -ForegroundColor Green
