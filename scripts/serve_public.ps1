# Runs the YOR API on this machine behind a Cloudflare quick tunnel and points the Vercel site at it.
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts\serve_public.ps1 [-SkipVercel]
param([int]$Port = 8000, [string]$WebOrigin = "https://yor-silk.vercel.app", [switch]$SkipVercel)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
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

if (-not $SkipVercel) {
    # NEXT_PUBLIC_* values are baked in at build time, so a fresh production build follows
    Push-Location $repoRoot
    try {
        vercel env add NEXT_PUBLIC_API_URL --environment production --value $publicUrl --force --yes | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Could not set NEXT_PUBLIC_API_URL on Vercel (is the Vercel CLI logged in?)" }
        $project = vercel api /v9/projects/yor | ConvertFrom-Json
        $body = @{ name = "yor"; project = "yor"; target = "production"; gitSource = @{ type = "github"; repoId = $project.link.repoId; ref = "main" } } | ConvertTo-Json -Compress
        $bodyFile = Join-Path $env:TEMP "yor-deploy.json"
        [System.IO.File]::WriteAllText($bodyFile, $body)
        $deployment = vercel api /v13/deployments -X POST --input $bodyFile | ConvertFrom-Json
        Write-Host "Vercel rebuild started: https://$($deployment.url) (about 30 s)"
    } finally { Pop-Location }
}

Write-Host "Starting the API on port $Port. Press Ctrl+C to stop; the tunnel stops with it."
Push-Location $apiDir
try {
    & $python -m alembic upgrade head
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
    Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue
}
