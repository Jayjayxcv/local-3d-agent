<#
.SYNOPSIS
    One-click launcher for the Local Sequential Multi-Modal 3D Pipeline.
    Verifies Ollama, starts ComfyUI (with --lowvram) if not already listening,
    runs preflight checks, and launches the Gradio UI on http://127.0.0.1:7860.
#>

[CmdletBinding()]
param(
    [switch]$SkipChecks
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# Ensure second-drive environment variables are active in this session
if (-not $env:OLLAMA_MODELS) { $env:OLLAMA_MODELS = "D:\LocalAI\models\ollama" }
if (-not $env:HF_HOME) { $env:HF_HOME = "D:\LocalAI\models\huggingface" }
if (-not $env:PYTORCH_CUDA_ALLOC_CONF) { $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True" }

# Activate local orchestrator venv if present
$localVenvActivate = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"
if (Test-Path -LiteralPath $localVenvActivate) {
    Write-Host "Activating workspace virtual environment (.venv)..." -ForegroundColor Cyan
    & $localVenvActivate
}

function Test-HttpEndpoint {
    param([string]$Url)
    try {
        $null = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
        return $true
    } catch {
        return $false
    }
}

# 1. Check / start Ollama
Write-Host "`n[1/4] Checking Ollama (http://127.0.0.1:11434)..." -ForegroundColor Cyan
if (-not (Test-HttpEndpoint "http://127.0.0.1:11434/api/tags")) {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaCmd) {
        Write-Host "  Ollama is not responding. Starting 'ollama serve' in background..." -ForegroundColor Yellow
        Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Minimized
        $ready = $false
        for ($i = 0; $i -lt 15; $i++) {
            Start-Sleep -Seconds 1
            if (Test-HttpEndpoint "http://127.0.0.1:11434/api/tags") {
                $ready = $true
                break
            }
        }
        if ($ready) {
            Write-Host "  Ollama is now online." -ForegroundColor Green
        } else {
            Write-Warning "  Ollama did not respond within 15s. Please verify Ollama installation."
        }
    } else {
        Write-Warning "  'ollama' CLI not found on PATH and 127.0.0.1:11434 is unreachable."
    }
} else {
    Write-Host "  Ollama is already running." -ForegroundColor Green
}

# 2. Check / start ComfyUI
Write-Host "`n[2/4] Checking ComfyUI (http://127.0.0.1:8188)..." -ForegroundColor Cyan
if (-not (Test-HttpEndpoint "http://127.0.0.1:8188/system_stats")) {
    $comfyDir = "D:\LocalAI\runtimes\ComfyUI"
    $comfyVenvPython = Join-Path $comfyDir "venv\Scripts\python.exe"
    $comfyMain = Join-Path $comfyDir "main.py"
    $comfyEmbeddedPython = "D:\LocalAI\runtimes\ComfyUI\python_embeded\python.exe"
    $comfyPortableMain = "D:\LocalAI\runtimes\ComfyUI\ComfyUI\main.py"

    $logsDir = Join-Path $PSScriptRoot "logs"
    if (-not (Test-Path -LiteralPath $logsDir)) {
        New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
    }
    $comfyOutLog = Join-Path $logsDir "comfyui_stdout.log"
    $comfyErrLog = Join-Path $logsDir "comfyui_stderr.log"

    if ((Test-Path -LiteralPath $comfyVenvPython) -and (Test-Path -LiteralPath $comfyMain)) {
        Write-Host "  Starting ComfyUI (--listen 127.0.0.1 --port 8188 --lowvram)..." -ForegroundColor Yellow
        Write-Host "  ComfyUI logs -> $comfyOutLog" -ForegroundColor DarkGray
        Start-Process -FilePath $comfyVenvPython `
            -ArgumentList @($comfyMain, "--listen", "127.0.0.1", "--port", "8188", "--lowvram") `
            -WorkingDirectory $comfyDir `
            -RedirectStandardOutput $comfyOutLog `
            -RedirectStandardError $comfyErrLog `
            -WindowStyle Hidden
    } elseif ((Test-Path -LiteralPath $comfyEmbeddedPython) -and (Test-Path -LiteralPath $comfyPortableMain)) {
        Write-Host "  Starting ComfyUI Portable (--listen 127.0.0.1 --port 8188 --lowvram)..." -ForegroundColor Yellow
        Write-Host "  ComfyUI logs -> $comfyOutLog" -ForegroundColor DarkGray
        Start-Process -FilePath $comfyEmbeddedPython `
            -ArgumentList @("-s", $comfyPortableMain, "--listen", "127.0.0.1", "--port", "8188", "--lowvram") `
            -WorkingDirectory $comfyDir `
            -RedirectStandardOutput $comfyOutLog `
            -RedirectStandardError $comfyErrLog `
            -WindowStyle Hidden
    } else {
        Write-Warning "  ComfyUI not found at $comfyDir and 127.0.0.1:8188 is unreachable."
    }

    if ((Test-Path -LiteralPath $comfyVenvPython) -or (Test-Path -LiteralPath $comfyEmbeddedPython)) {
        $comfyReady = $false
        for ($i = 0; $i -lt 45; $i++) {
            Start-Sleep -Seconds 1
            if (Test-HttpEndpoint "http://127.0.0.1:8188/system_stats") {
                $comfyReady = $true
                break
            }
        }
        if ($comfyReady) {
            Write-Host "  ComfyUI is now online." -ForegroundColor Green
        } else {
            Write-Warning "  ComfyUI did not respond within 45s. Check its console window."
        }
    }
} else {
    Write-Host "  ComfyUI is already running." -ForegroundColor Green
}

# 3. Preflight check
if (-not $SkipChecks) {
    Write-Host "`n[3/4] Running preflight checks (python main.py --check)..." -ForegroundColor Cyan
    python main.py --check
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Preflight checks reported issues. Launching UI anyway so you can inspect or use available tabs."
    }
} else {
    Write-Host "`n[3/4] Skipping preflight checks (-SkipChecks)." -ForegroundColor Yellow
}

# 4. Launch Gradio UI
Write-Host "`n[4/4] Launching Gradio browser UI at http://127.0.0.1:7860 ..." -ForegroundColor Cyan
python app.py
