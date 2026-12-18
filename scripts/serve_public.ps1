# Optional: serves the API from this machine (local GPU models) via a quick tunnel; -PointVercel/-RestoreVercel switch the live site
param([int]$Port = 8000, [string]$WebOrigin = "https://yor-silk.vercel.app", [switch]$PointVercel, [switch]$RestoreVercel, [string]$HostedApiUrl = "https://yor-api.vercel.app")

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

# NEXT_PUBLIC_* values are baked in at build time, so each change needs a fresh production build from GitHub main
function Set-WebApiUrl([string]$url) {
    Push-Location $repoRoot
    try {
        vercel env add NEXT_PUBLIC_API_URL --environment production --value $url --force --yes | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not set NEXT_PUBLIC_API_URL on Vercel (is the Vercel CLI logged in?)" }
        $project = vercel api /v9/projects/yor | ConvertFrom-Json
        $body = @{ name = "yor"; project = "yor"; target = "production"; gitSource = @{ type = "github"; repoId = $project.link.repoId; ref = "main" } } | ConvertTo-Json -Compress
        $bodyFile = Join-Path $env:TEMP "yor-deploy.json"
        [System.IO.File]::WriteAllText($bodyFile, $body)
        $deployment = vercel api /v13/deployments -X POST --input $bodyFile | ConvertFrom-Json
        Write-Host "Vercel rebuild started with API $url : https://$($deployment.url) (about 30 s)"
    } finally { Pop-Location }
}

if ($RestoreVercel) { Set-WebApiUrl $HostedApiUrl; return }
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$apiDir = Join-Path $repoRoot "services\api"

# A terminal opened before the winget install still has the old PATH, so also check the install folders
$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) {
    $cloudflared = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $cloudflared) { throw "cloudflared was not found. Install it with: winget install --id Cloudflare.cloudflared -e" }
if (-not (Test-Path (Join-Path $apiDir ".env"))) {
    throw "services\api\.env is missing. It must set YOR_JWTSECRET (python -c `"import secrets;print(secrets.token_urlsafe(48))`")."
}

# Start the tunnel first: the API needs its public URL for signed download links
$tunnelLog = Join-Path $env:TEMP "yor-tunnel.log"
Remove-Item $tunnelLog -ErrorAction SilentlyContinue
$tunnel = Start-Process $cloudflared -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://localhost:$Port" -RedirectStandardError $tunnelLog -PassThru -WindowStyle Hidden
$publicUrl = $null
for ($i = 0; $i -lt 60 -and -not $publicUrl; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $tunnelLog) {
        $match = Select-String -Path $tunnelLog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($match) { $publicUrl = $match.Matches[0].Value }
    }
}
if (-not $publicUrl) { Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue; throw "The tunnel did not report a URL. See $tunnelLog" }
Write-Host "Public API URL: $publicUrl"

$env:YOR_PUBLICBASEURL = $publicUrl
$env:YOR_CORSORIGINS = "$WebOrigin,http://localhost:3000,http://localhost:8081"

if ($PointVercel) { Set-WebApiUrl $publicUrl }
else { Write-Host "The Vercel site still uses $HostedApiUrl. Enter $publicUrl as the API server on the login page to use this machine." }

Write-Host "Starting the API on port $Port. Press Ctrl+C to stop; the tunnel stops with it."
Push-Location $apiDir
try {
    # SQLite databases the API created on its own have the tables but no alembic revision; mark them current
    $revision = & $python -m alembic current 2>$null
    if (-not ($revision -match "[0-9a-f]{4}") -and (Test-Path (Join-Path $repoRoot "data\yor.db"))) { & $python -m alembic stamp head }
    & $python -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw "alembic upgrade head failed; see the error above" }
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
    Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue
}
