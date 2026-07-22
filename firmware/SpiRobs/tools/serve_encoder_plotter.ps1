param(
  [int]$Port = 8765
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Url = "http://127.0.0.1:$Port/encoder_plotter.html"

Write-Host "Serving encoder plotter at $Url"
Write-Host "Press Ctrl+C to stop."

python -m http.server $Port --bind 127.0.0.1 --directory $Root
