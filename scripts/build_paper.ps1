param([string]$TinyTexBin = "")
# Builds final.pdf, anonymized.pdf and supplementary.pdf from paper_icphm sources.
$paper = Join-Path (Split-Path -Parent $PSScriptRoot) "paper_icphm"
if ($TinyTexBin) { $env:PATH = "$TinyTexBin;" + $env:PATH }
Push-Location $paper
try {
  foreach ($name in @("main", "anonymized")) {
    pdflatex -interaction=nonstopmode "$name.tex" | Select-Object -Last 1
  }
  bibtex main | Select-Object -Last 1
  bibtex anonymized | Select-Object -Last 1
  foreach ($name in @("main", "anonymized")) {
    pdflatex -interaction=nonstopmode "$name.tex" | Select-Object -Last 1
    pdflatex -interaction=nonstopmode "$name.tex" | Select-Object -Last 1
  }
  Copy-Item main.pdf final.pdf -Force
  pdflatex -interaction=nonstopmode supplementary.tex | Select-Object -Last 1
} finally { Pop-Location }
