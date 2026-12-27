$url = "https://huggingface.co/datasets/NovaBenya/N-CMAPSS_DS02-006.h5/resolve/main/N-CMAPSS_DS02-006.h5"
$repoRoot = Split-Path -Parent $PSScriptRoot
$out = Join-Path $repoRoot "data\raw\ncmapss\N-CMAPSS_DS02-006.h5"
$logDir = Join-Path $repoRoot "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$log = Join-Path $logDir "dl_ncmapss_loop.err"
$total = 2450472504
for ($i = 0; $i -lt 60; $i++) {
  $len = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
  if ($len -eq $total) { break }
  curl.exe -C - -L --retry 3 --retry-delay 2 -s -S -o $out $url 2>> $log
  Start-Sleep -Seconds 2
}
$len = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
"final length: $len / $total" | Out-File -Append $log
