# Runs the YOR API on this machine (docs/local-server.md); -Public adds a Cloudflare quick tunnel for other devices
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts\serve_local.ps1 [-Public] [-Lan] [-Port 8000]
param([int]$Port = 8000, [switch]$Public, [switch]$Lan, [string]$WebOrigins = "https://yor-reconstruction.vercel.app,https://yor-silk.vercel.app")

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$apiDir = Join-Path $repoRoot "services\api"
$envFile = Join-Path $apiDir ".env"

if (-not (Test-Path $python)) { throw "No virtual environment at .venv. Follow 'One-time setup' in docs\local-server.md first." }

# First run: a private signing key for this machine's accounts, kept out of git
if (-not (Test-Path $envFile)) {
    $secret = & $python -c "import secrets;print(secrets.token_urlsafe(48))"
    [System.IO.File]::WriteAllText($envFile, "# Local API settings for this machine. Not committed.`nYOR_JWTSECRET=$secret`n")
    Write-Host "Created services\api\.env with a new YOR_JWTSECRET"
}

$tunnel = $null
$publicUrl = "http://localhost:$Port"
if ($Public) {
    # A terminal opened before the winget install still has the old PATH, so also check the install folders
    $cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
    if (-not $cloudflared) {
        $cloudflared = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    }
    if (-not $cloudflared) { throw "cloudflared was not found. Install it with: winget install --id Cloudflare.cloudflared -e" }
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
}

$bindHost = "127.0.0.1"
if ($Lan) {
    $bindHost = "0.0.0.0"
    $lanIp = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.PrefixOrigin -in "Dhcp", "Manual" -and $_.IPAddress -notlike "169.254*" } | Select-Object -First 1).IPAddress
    if (-not $Public) { $publicUrl = "http://${lanIp}:$Port" }
}

$env:YOR_PUBLICBASEURL = $publicUrl
$env:YOR_CORSORIGINS = "$WebOrigins,http://localhost:3000,http://localhost:8081"

Write-Host ""
Write-Host "YOR API for this session: $publicUrl"
Write-Host "In the YOR site choose Server > My own server and enter that URL. Press Ctrl+C to stop."
Write-Host ""

Push-Location $apiDir
try {
    # SQLite databases the API created on its own have the tables but no alembic revision; mark them current
    $revision = & $python -m alembic current 2>$null
    if (-not ($revision -match "[0-9a-f]{4}") -and (Test-Path (Join-Path $repoRoot "data\yor.db"))) { & $python -m alembic stamp head 2>$null }
    & $python -m alembic upgrade head 2>$null
    if ($LASTEXITCODE -ne 0) { throw "alembic upgrade head failed; run it in services\api to see the error" }
    & $python -m uvicorn app.main:app --host $bindHost --port $Port
} finally {
    Pop-Location
    if ($tunnel) { Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue }
}
