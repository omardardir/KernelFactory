# Start one Kernel Factory agent session in workspaces/ with a prompt file as its first message.
#   & data\prompts\run_session.ps1 -PromptFile data\prompts\<run_id>.txt [-Model sonnet] [-Effort high]
# Effort goes through CLAUDE_CODE_EFFORT_LEVEL so the coordinator's workers get it too.
param(
    [Parameter(Mandatory = $true)][string]$PromptFile,
    [string]$Model = "sonnet",
    [string]$Effort = "high",
    [string]$PermissionMode = "acceptEdits"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$prompt = Get-Content -Raw -Encoding UTF8 (Resolve-Path $PromptFile)
$settings = Join-Path $PSScriptRoot "session_settings.json"
'{ "autoMemoryEnabled": false }' | Set-Content -Encoding ASCII $settings
$env:CLAUDE_CODE_EFFORT_LEVEL = $Effort
Set-Location (Join-Path $root "workspaces")
Write-Host "model=$Model effort=$env:CLAUDE_CODE_EFFORT_LEVEL cwd=$(Get-Location) prompt=$PromptFile ($($prompt.Length) chars)"
# Windows PowerShell 5.1 drops embedded double quotes from native arguments unless they are escaped.
$arg = $prompt.Replace('"', '\"')
Write-Host "permission-mode=$PermissionMode, Claude in Chrome off"
& claude --model $Model --permission-mode $PermissionMode --no-chrome --allowedTools "Bash(date)" --settings $settings $arg
