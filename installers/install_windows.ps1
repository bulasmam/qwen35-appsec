<#
.SYNOPSIS
    One-Click Local Installer for Qwen3.5-9B-AppSec-v2.1 (Windows CUDA / Vulkan / CPU)
.DESCRIPTION
    Auto-detects your GPU VRAM (4 GB - 32+ GB), picks the optimal imatrix-calibrated
    GGUF quantization (Q5_K_M / Q4_K_M / IQ4_XS / IQ3_M), sets up llama-server,
    downloads the model with resume support, and generates start/stop launchers +
    Hermes Agent configuration.
#>
[CmdletBinding()]
param(
    [string]$HfRepo = "alfonsomartin/Qwen3.5-9B-AppSec-v2.1",
    [string]$InstallDir = "$env:USERPROFILE\qwen35-appsec-local",
    [ValidateSet("auto", "Q5_K_M", "Q4_K_M", "IQ4_XS", "IQ3_M")]
    [string]$Quant = "auto",
    [int]$Port = 8080,
    [string]$LlamaBinDir = "",
    [string]$LocalModelPath = "",
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Qwen3.5-9B-AppSec-v2.1  -  One-Click Windows Installer" -ForegroundColor White
Write-Host "  Apache-2.0  |  Zero Eval Leakage  |  imatrix Quant Pack" -ForegroundColor DarkGray
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Detect NVIDIA GPU VRAM (MiB) & Driver CUDA Version
$GpuName = "CPU / Non-NVIDIA GPU"
$VramMiB = 0
$HasNvidia = $false
$DriverCudaVer = $null

$NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($NvidiaSmi) {
    try {
        $RawGpu = & $NvidiaSmi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        if ($RawGpu -and ($RawGpu -match "^(.+?),\s*(\d+)")) {
            $GpuName = $Matches[1].Trim()
            $VramMiB = [int]$Matches[2]
            $HasNvidia = $true
        }
        $SmiHeader = (& $NvidiaSmi.Source 2>$null | Out-String)
        if ($SmiHeader -match "CUDA(?:\s+UMD)?\s+Version:\s*(\d+\.\d+)") {
            $DriverCudaVer = [version]$Matches[1]
        }
    } catch { }
}

if ($HasNvidia) {
    $VramGB = [math]::Round($VramMiB / 1024.0, 1)
    $CudaNote = if ($DriverCudaVer) { ", Driver CUDA $DriverCudaVer" } else { "" }
    Write-Host "[GPU] Detected: $GpuName ($VramGB GB VRAM$CudaNote)" -ForegroundColor Green
} else {
    Write-Host "[GPU] No NVIDIA GPU detected via nvidia-smi. CPU / Vulkan fallback mode ready." -ForegroundColor Yellow
}

# 2. Recommend Quant & Launch Flags
function Get-QuantConfig {
    param([string]$QName, [int]$DetectedMiB, [bool]$NvidiaPresent)
    $ngl = if ($NvidiaPresent) { 99 } else { 0 }
    switch ($QName) {
        "Q5_K_M" {
            return @{
                Quant = "Q5_K_M"
                File = "Qwen3.5-9B-AppSec-v2.1-Q5_K_M.gguf"
                Ctx = 32768
                Ngl = $ngl
                Desc = "12-32 GB VRAM  |  Highest accuracy (~99.5% quality)"
            }
        }
        "Q4_K_M" {
            return @{
                Quant = "Q4_K_M"
                File = "Qwen3.5-9B-AppSec-v2.1-Q4_K_M.gguf"
                Ctx = 16384
                Ngl = $ngl
                Desc = "8-10 GB VRAM   |  Gold standard balance (RTX 3060 Ti / 4060 / 3070)"
            }
        }
        "IQ4_XS" {
            return @{
                Quant = "IQ4_XS"
                File = "Qwen3.5-9B-AppSec-v2.1-IQ4_XS.gguf"
                Ctx = 16384
                Ngl = $ngl
                Desc = "6-8 GB VRAM    |  Best low-VRAM smart pick (RTX 2060 / 3060 / 4050)"
            }
        }
        "IQ3_M" {
            $ctxVal = 8192
            if ($NvidiaPresent -and $DetectedMiB -lt 4500) { $ngl = 22 }
            return @{
                Quant = "IQ3_M"
                File = "Qwen3.5-9B-AppSec-v2.1-IQ3_M.gguf"
                Ctx = $ctxVal
                Ngl = $ngl
                Desc = "4-6 GB VRAM    |  Ultra-compact imatrix floor (or CPU/partial offload)"
            }
        }
    }
}

$Recommended = "Q4_K_M"
if ($HasNvidia) {
    if ($VramMiB -ge 10000) { $Recommended = "Q5_K_M" }
    elseif ($VramMiB -ge 7000) { $Recommended = "Q4_K_M" }
    elseif ($VramMiB -ge 5500) { $Recommended = "IQ4_XS" }
    else { $Recommended = "IQ3_M" }
} else {
    $Recommended = "IQ3_M"
}

$ChosenQuant = if ($Quant -eq "auto") { $Recommended } else { $Quant }

if (-not $NonInteractive -and $Quant -eq "auto" -and -not $LocalModelPath) {
    Write-Host ""
    Write-Host "Available imatrix-calibrated quantizations:" -ForegroundColor Cyan
    Write-Host "  [1] Q5_K_M  - 12-32 GB VRAM (recommended for >=10 GB GPUs)"
    Write-Host "  [2] Q4_K_M  - 8-10 GB VRAM  (recommended for 8 GB GPUs)"
    Write-Host "  [3] IQ4_XS  - 6-8 GB VRAM   (recommended for 6 GB GPUs)"
    Write-Host "  [4] IQ3_M   - 4-6 GB VRAM   (ultra-compact / partial offload / CPU)"
    Write-Host ""
    $Choice = Read-Host "Press Enter for recommended [$Recommended], or pick 1-4"
    switch ($Choice.Trim()) {
        "1" { $ChosenQuant = "Q5_K_M" }
        "2" { $ChosenQuant = "Q4_K_M" }
        "3" { $ChosenQuant = "IQ4_XS" }
        "4" { $ChosenQuant = "IQ3_M" }
        default { $ChosenQuant = $Recommended }
    }
}

$Cfg = Get-QuantConfig -QName $ChosenQuant -DetectedMiB $VramMiB -NvidiaPresent $HasNvidia
Write-Host "[PLAN] Quant=$($Cfg.Quant) | Ctx=$($Cfg.Ctx) | NGL=$($Cfg.Ngl) | $($Cfg.Desc)" -ForegroundColor Green

# 3. Prepare Install Directory
$BinDir = Join-Path $InstallDir "bin"
$ModelDir = Join-Path $InstallDir "models"
New-Item -ItemType Directory -Force -Path $BinDir, $ModelDir | Out-Null

# 4. Ensure llama-server.exe
$ResolvedServer = ""
if ($LlamaBinDir -and (Test-Path (Join-Path $LlamaBinDir "llama-server.exe"))) {
    $BinDir = $LlamaBinDir
    $ResolvedServer = Join-Path $BinDir "llama-server.exe"
    Write-Host "[LLAMA] Using provided llama-server.exe at $ResolvedServer" -ForegroundColor Green
} elseif (Test-Path (Join-Path $BinDir "llama-server.exe")) {
    $ResolvedServer = Join-Path $BinDir "llama-server.exe"
    Write-Host "[LLAMA] Found existing llama-server.exe at $ResolvedServer" -ForegroundColor Green
} else {
    Write-Host "[LLAMA] Fetching latest llama.cpp releases from GitHub..." -ForegroundColor Cyan
    $Headers = @{ "User-Agent" = "Qwen35-AppSec-Installer" }
    $ReleasesRaw = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20" -Headers $Headers
    $Releases = @($ReleasesRaw | ForEach-Object { $_ })

    $SelectedRelease = $null
    $PrimaryAsset = $null
    $RuntimeAsset = $null
    $InspectedTags = @()

    foreach ($Rel in $Releases) {
        if ($Rel.draft -eq $true) { continue }
        $Assets = @($Rel.assets | ForEach-Object { $_ } | Where-Object { $_ -and $_.name })
        if ($Assets.Count -eq 0) { continue }
        $InspectedTags += $Rel.tag_name

        if ($HasNvidia) {
            $CudaCandidates = @()
            foreach ($Asset in $Assets) {
                if ($Asset.name -match "^llama-.*-bin-win-cuda-(\d+\.\d+)-x64\.zip$") {
                    $CudaCandidates += [PSCustomObject]@{
                        Ver    = [version]$Matches[1]
                        VerStr = $Matches[1]
                        Asset  = $Asset
                    }
                }
            }
            if ($CudaCandidates.Count -gt 0) {
                $Chosen = $null
                if ($DriverCudaVer) {
                    $Compat = @($CudaCandidates | Where-Object { $_.Ver -le $DriverCudaVer } | Sort-Object Ver -Descending)
                    if ($Compat.Count -gt 0) { $Chosen = $Compat[0] }
                }
                if (-not $Chosen) {
                    $Cuda12 = @($CudaCandidates | Where-Object { $_.Ver.Major -eq 12 } | Sort-Object Ver)
                    if ($Cuda12.Count -gt 0) {
                        $Chosen = $Cuda12[0]
                    } else {
                        $Chosen = @($CudaCandidates | Sort-Object Ver) | Select-Object -First 1
                    }
                }
                $PrimaryAsset = $Chosen.Asset
                $EscVer = [regex]::Escape($Chosen.VerStr)
                $RuntimeAsset = $Assets | Where-Object { $_.name -match "^cudart-llama-.*bin-win-cuda-$EscVer-x64\.zip$" } | Select-Object -First 1
                if (-not $RuntimeAsset) {
                    $RuntimeAsset = $Assets | Where-Object { $_.name -match "^cudart-llama-bin-win-cuda-$EscVer-x64\.zip$" } | Select-Object -First 1
                }
            }
        }
        if (-not $PrimaryAsset) {
            $PrimaryAsset = $Assets | Where-Object { $_.name -match "^llama-.*-bin-win-vulkan-x64\.zip$" } | Select-Object -First 1
        }
        if (-not $PrimaryAsset) {
            $PrimaryAsset = $Assets | Where-Object { $_.name -match "^llama-.*-bin-win-cpu-x64\.zip$" } | Select-Object -First 1
        }
        if ($PrimaryAsset) {
            $SelectedRelease = $Rel
            break
        }
    }

    if (-not $PrimaryAsset) {
        throw ("Could not find a compatible Windows llama.cpp zip asset across GitHub releases: " + ($InspectedTags -join ", "))
    }
    Write-Host "[LLAMA] Selected release $($SelectedRelease.tag_name): $($PrimaryAsset.name)" -ForegroundColor Green
    if ($RuntimeAsset) {
        Write-Host "[LLAMA] Runtime package: $($RuntimeAsset.name)" -ForegroundColor DarkGray
    }

    foreach ($Asset in @($PrimaryAsset, $RuntimeAsset)) {
        if (-not $Asset) { continue }
        $ZipPath = Join-Path $env:TEMP $Asset.name
        Write-Host "[DOWNLOAD] $($Asset.name)..." -ForegroundColor Cyan
        & curl.exe -fL -C - --retry 3 -o $ZipPath $Asset.browser_download_url
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $($Asset.name)" }
        Expand-Archive -Path $ZipPath -DestinationPath $BinDir -Force
        Remove-Item $ZipPath -Force -ErrorAction SilentlyContinue
    }
    $Found = Get-ChildItem -Path $BinDir -Recurse -Filter "llama-server.exe" | Select-Object -First 1
    if (-not $Found) { throw "llama-server.exe not found after extracting llama.cpp archive." }
    $BinDir = $Found.DirectoryName
    $ResolvedServer = $Found.FullName
    Write-Host "[LLAMA] Ready: $ResolvedServer" -ForegroundColor Green
}

# 5. Model Path or Hugging Face Download
$ModelPath = Join-Path $ModelDir $Cfg.File
if ($LocalModelPath) {
    if (-not (Test-Path $LocalModelPath)) { throw "LocalModelPath not found: $LocalModelPath" }
    $ModelPath = (Resolve-Path $LocalModelPath).Path
    Write-Host "[MODEL] Using local GGUF: $ModelPath" -ForegroundColor Green
} elseif (Test-Path $ModelPath) {
    Write-Host "[MODEL] Found cached GGUF: $ModelPath" -ForegroundColor Green
} else {
    if ($HfRepo -like "YOUR_HF_USERNAME*") {
        throw "Set -HfRepo <username/repo> or -LocalModelPath <path.gguf> once your Hugging Face repo is live."
    }
    $Url = "https://huggingface.co/$HfRepo/resolve/main/$($Cfg.File)"
    Write-Host "[DOWNLOAD] Fetching $($Cfg.File) from Hugging Face (resumable)..." -ForegroundColor Cyan
    & curl.exe -fL -C - --retry 5 -o $ModelPath $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed from $Url" }
    Write-Host "[MODEL] Saved to $ModelPath" -ForegroundColor Green
}

# 6. Write Launcher Scripts
$StartCmd = Join-Path $InstallDir "start_server.cmd"
$StopCmd = Join-Path $InstallDir "stop_server.cmd"

$StartContent = @"
@echo off
title Qwen3.5-9B-AppSec-v2.1 ($($Cfg.Quant))
echo Starting Qwen3.5-9B-AppSec-v2.1 ($($Cfg.Quant)) on http://127.0.0.1:$Port ...
"$ResolvedServer" ^
  -m "$ModelPath" ^
  -ngl $($Cfg.Ngl) ^
  -c $($Cfg.Ctx) ^
  -ctk q8_0 ^
  -ctv q8_0 ^
  --jinja ^
  --host 127.0.0.1 ^
  --port $Port
"@

$StopContent = @"
@echo off
taskkill /F /IM llama-server.exe 2>nul
echo Stopped llama-server.exe (if running).
"@

Set-Content -Path $StartCmd -Value $StartContent -Encoding ASCII
Set-Content -Path $StopCmd -Value $StopContent -Encoding ASCII

Write-Host ""
Write-Host "==============================================================" -ForegroundColor Green
Write-Host "  INSTALLATION COMPLETE" -ForegroundColor White
Write-Host "==============================================================" -ForegroundColor Green
Write-Host "  Launcher     : $StartCmd"
Write-Host "  Stop Script  : $StopCmd"
Write-Host "  Web Chat UI  : http://127.0.0.1:$Port"
Write-Host "  OpenAI API   : http://127.0.0.1:$Port/v1"
Write-Host ""
Write-Host "  Hermes Agent Setup:" -ForegroundColor Cyan
Write-Host "    Base URL   : http://127.0.0.1:$Port/v1"
Write-Host "    Model ID   : $($Cfg.File)"
Write-Host "    API Key    : local-no-key-needed"
Write-Host ""
