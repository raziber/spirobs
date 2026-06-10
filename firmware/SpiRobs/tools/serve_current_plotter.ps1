param(
  [int]$Port = 8765
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Url = "http://127.0.0.1:$Port/current_plotter.html"

Write-Host "Serving current plotter at $Url"
Write-Host "Press Ctrl+C to stop."

python -m http.server $Port --bind 127.0.0.1 --directory $Root
