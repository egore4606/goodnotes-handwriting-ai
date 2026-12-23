param(
    [switch]$IncludeOutputs,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$targets = @(
    (Join-Path $root ".venv"),
    (Join-Path $root ".cache"),
    (Join-Path $root ".tmp"),
    (Join-Path $root "errors.log")
)

if ($IncludeOutputs) {
    $targets += @(
        (Join-Path $root "outputs"),
        (Join-Path $root "runtime-tmp")
    )
}

Write-Host "Project root: $root" -ForegroundColor Cyan
$totalBytes = 0

foreach ($path in $targets) {
    if (Test-Path $path) {
        $item = Get-Item $path
        if ($item.PSIsContainer) {
            $size = (Get-ChildItem $path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
        } else {
            $size = $item.Length
        }
        if (-not $size) { $size = 0 }
        $totalBytes += $size
        $mb = [math]::Round($size / 1MB, 1)
        if ($DryRun) {
            Write-Host "  [DRY-RUN] Would remove: $path ($mb MB)" -ForegroundColor Yellow
        } else {
            Write-Host "  Removing: $path ($mb MB)..." -ForegroundColor Yellow
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
}

$totalGb = [math]::Round($totalBytes / 1GB, 2)
if ($DryRun) {
    Write-Host "Total reclaimable space: $totalGb GB" -ForegroundColor Green
} else {
    Write-Host "Cleanup complete! Reclaimed $totalGb GB. Zero global files were installed." -ForegroundColor Green
}
