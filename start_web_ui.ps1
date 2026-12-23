param(
    [int]$Port = 7860,
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Device = "auto",
    [switch]$Lan,
    [switch]$Mock,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# Keep all temporary files and caches strictly inside the workspace
$TmpDir = Join-Path $Root ".tmp"
$CacheDir = Join-Path $Root ".cache"
$PyCacheDir = Join-Path $CacheDir "pycache"
$TorchDir = Join-Path $CacheDir "torch"
$HfDir = Join-Path $CacheDir "hf"

foreach ($d in @($TmpDir, $CacheDir, $PyCacheDir, $TorchDir, $HfDir)) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:TMPDIR = $TmpDir
$env:TORCH_HOME = $TorchDir
$env:HF_HOME = $HfDir
$env:PYTHONPYCACHEPREFIX = $PyCacheDir

$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Error "Workspace Python not found at: $PythonExe"
    exit 1
}

$ServerScript = Join-Path $Root "web\server.py"
$BindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
$Url = "http://127.0.0.1:$Port"

$ArgsList = @($ServerScript, "--host", $BindHost, "--port", "$Port", "--device", $Device)
if ($Mock) {
    $ArgsList += "--mock"
}

if ($Lan) {
    $LanIps = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.InterfaceAlias -notlike "*WSL*" -and $_.InterfaceAlias -notlike "*Default Switch*" } |
        Select-Object -ExpandProperty IPAddress
    foreach ($ip in $LanIps) {
        Write-Host "LAN URL (iPad / phone on same Wi-Fi): http://${ip}:${Port}" -ForegroundColor Green
    }
}

if (-not $NoBrowser) {
    # Open browser once server begins listening (non-blocking)
    Start-Job -ScriptBlock {
        param($TargetUrl)
        Start-Sleep -Milliseconds 900
        Start-Process $TargetUrl
    } -ArgumentList $Url | Out-Null
}

Write-Host "Starting GoodNotes Handwriting AI Studio on $Url ..." -ForegroundColor Cyan
& $PythonExe @ArgsList
