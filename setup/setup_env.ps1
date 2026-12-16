<#
.SYNOPSIS
    Configures D:\LocalAI\ directories and persistent Windows User environment variables
    so Ollama, Hugging Face, PyTorch, and pip caches stay off C:\.
#>

[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$directories = @(
    "D:\LocalAI\models\ollama",
    "D:\LocalAI\models\huggingface",
    "D:\LocalAI\models\huggingface\hub",
    "D:\LocalAI\models\torch",
    "D:\LocalAI\runtimes",
    "D:\LocalAI\cache\pip",
    "D:\LocalAI\local-3d-agent\outputs\images",
    "D:\LocalAI\local-3d-agent\outputs\meshes",
    "D:\LocalAI\local-3d-agent\logs"
)

Write-Host "Creating D:\LocalAI directory structure..." -ForegroundColor Cyan
foreach ($dir in $directories) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "  Created: $dir"
    } else {
        Write-Host "  Exists:  $dir"
    }
}

$envVars = @{
    "OLLAMA_MODELS"           = "D:\LocalAI\models\ollama"
    "HF_HOME"                 = "D:\LocalAI\models\huggingface"
    "HUGGINGFACE_HUB_CACHE"   = "D:\LocalAI\models\huggingface\hub"
    "TORCH_HOME"              = "D:\LocalAI\models\torch"
    "PIP_CACHE_DIR"           = "D:\LocalAI\cache\pip"
    "PYTORCH_CUDA_ALLOC_CONF" = "expandable_segments:True"
}

Write-Host "`nSetting persistent User environment variables..." -ForegroundColor Cyan
foreach ($key in $envVars.Keys) {
    $value = $envVars[$key]
    [System.Environment]::SetEnvironmentVariable($key, $value, [System.EnvironmentVariableTarget]::User)
    Set-Item -Path "Env:$key" -Value $value
    Write-Host "  $key = $value"
}

Write-Host "`nDone!" -ForegroundColor Green
Write-Host "IMPORTANT: Close and reopen any open terminals and restart the Ollama app/service" -ForegroundColor Yellow
Write-Host "so running background processes pick up the updated User environment variables." -ForegroundColor Yellow
