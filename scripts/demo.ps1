<#
.SYNOPSIS
    Offline demo launcher and 60-90s recording cue sheet for Portfolio Regime Explainer.

.DESCRIPTION
    Checks .venv (Python 3.11), optionally runs pytest and the headless CLI
    comparison/ablation pipeline, prints a concise 4-beat demo cue sheet with
    key verified numbers, and launches the local Streamlit dashboard.

.EXAMPLE
    .\scripts\demo.ps1 -PrintOnly
    .\scripts\demo.ps1 -SkipTests -Port 8502
    .\scripts\demo.ps1 -NoBrowser
#>
[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$NoBrowser,
    [switch]$PrintOnly,
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$HasVenv = Test-Path $VenvPython

function Show-CueSheet {
    Write-Host ""
    Write-Host "=== Portfolio Regime Explainer — 60-90s Demo Cue Sheet ===" -ForegroundColor Cyan
    Write-Host "Educational only: synthetic data, no investment advice or return promises." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Beat 1 (0-15s)  Framing & Reproducibility" -ForegroundColor Green
    Write-Host "  - Show top educational disclaimer banner and synthetic 4-asset dataset."
    Write-Host "  - Note 100% offline Python 3.11 reproducibility: 34 tests passed (pytest -q)."
    Write-Host ""
    Write-Host "Beat 2 (15-40s) Baseline vs. Causal Gaussian HMM (2022 test, n_obs = 255)" -ForegroundColor Green
    Write-Host "  - Baseline (rolling 60d VaR + 20d vol threshold):"
    Write-Host "      F1 = 0.7273 | Kupiec p = 0.2442 | breach = 0.0667 | pinball = 0.000787"
    Write-Host "  - HMM v1 (2-state full-cov, train-only EM, one-step-ahead filtering):"
    Write-Host "      F1 = 0.8172 | Kupiec p = 0.6070 | breach = 0.0431 | pinball = 0.000727"
    Write-Host ""
    Write-Host "Beat 3 (40-65s) Honesty & Ablation Guard (HMM v2 Rollback)" -ForegroundColor Green
    Write-Host "  - Validation-selected HMM v2 (tau = 0.4) scored F1 = 0.7917 on 2022 test"
    Write-Host "    (< guard 0.7972) with higher turnover (0.0433 vs 0.0354) and no lag gain."
    Write-Host "  - Pre-registered verdict: ROLLBACK: keep HMM v1 as primary."
    Write-Host ""
    Write-Host "Beat 4 (65-90s) Clean UI & Limitations" -ForegroundColor Green
    Write-Host "  - Toggle 'Print / screenshot-friendly layout' and 'Show Markdown report summary'."
    Write-Host "  - Close on Limitations, Failure Modes & Stress Caveats + DISCLAIMER.md."
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host ""
}

function Test-PortInUse {
    param([int]$TargetPort)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $TargetPort, $null, $null)
        $connected = $async.AsyncWaitHandle.WaitOne(250, $false)
        if ($connected -and $client.Connected) {
            $client.EndConnect($async)
            return $true
        }
        return $false
    }
    catch {
        return $false
    }
    finally {
        $client.Close()
    }
}

Show-CueSheet

if ($PrintOnly) {
    if (-not $HasVenv) {
        Write-Warning ".venv not found at $VenvPython (run setup commands in README.md before launching)."
    }
    exit 0
}

if (-not $HasVenv) {
    Write-Error "Virtual environment not found at $VenvPython. Create .venv and run 'pip install -r requirements.txt' first."
    exit 1
}

if (-not $SkipTests) {
    Write-Host "[1/3] Running offline test suite (pytest -q)..." -ForegroundColor Cyan
    & $VenvPython -m pytest -q
    if ($LASTEXITCODE -ne 0) {
        Write-Error "pytest failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[1/3] Skipping pytest (-SkipTests)." -ForegroundColor DarkGray
}

Write-Host "[2/3] Running headless CLI comparison & ablation (python -m app.main --cli --compare)..." -ForegroundColor Cyan
& $VenvPython -m app.main --cli --compare | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "CLI comparison failed with exit code $LASTEXITCODE."
    exit $LASTEXITCODE
}

$ComparisonReport = Join-Path $RepoRoot "reports\comparison_report.md"
if (-not (Test-Path $ComparisonReport)) {
    Write-Error "Expected report not found: $ComparisonReport"
    exit 1
}
Write-Host "Verified report: $ComparisonReport" -ForegroundColor Green

if (Test-PortInUse -TargetPort $Port) {
    Write-Warning "Port $Port is already in use. Re-run with a different port, e.g.:"
    Write-Host "  .\scripts\demo.ps1 -SkipTests -Port 8502" -ForegroundColor Yellow
    exit 1
}

Write-Host "[3/3] Launching Streamlit dashboard on http://localhost:$Port ..." -ForegroundColor Cyan
$stArgs = @("-m", "streamlit", "run", "app/main.py", "--server.port", "$Port")
if ($NoBrowser) {
    $stArgs += @("--server.headless", "true")
}
& $VenvPython @stArgs
exit $LASTEXITCODE
