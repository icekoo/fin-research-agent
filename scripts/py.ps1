# scripts/py.ps1
# Run the project with its pinned Python 3.12 interpreter plus the two external
# dependency directories, so tests and downstream pipelines do not depend on
# whatever "python" happens to be first on PATH.
#
# Usage (from anywhere; the script enters the repo root first):
#   .\scripts\py.ps1 -m unittest discover -s tests
#   .\scripts\py.ps1 scripts/refresh_subset.py --match "美的集团" --match "格力电器"
#   .\scripts\py.ps1 -m src.ingestion.indexer --match "美的集团" --match "格力电器" --mode bm25
#   .\scripts\py.ps1 eval/eval_rag.py --index-dir data/index_mvp
#   .\scripts\py.ps1 -c "import pdfplumber, pymupdf; print(pdfplumber.__version__)"

$python = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe'
if (-not (Test-Path $python)) {
    throw "Python 3.12 interpreter not found: $python"
}

$depDirs = @(
    'D:\shixi\tmp\pdf-validation-deps',
    'D:\shixi\tmp\pdf-deps-extra',
    'D:\shixi\tmp\rag-deps',
    'D:\shixi\tmp\agent-deps'
)
$missing = @($depDirs | Where-Object { -not (Test-Path $_) })
if ($missing.Count -gt 0) {
    throw "Missing dependency directory: $($missing -join ', ')"
}

$sep = [IO.Path]::PathSeparator
$env:PYTHONPATH = (@($depDirs) + @($env:PYTHONPATH) | Where-Object { $_ }) -join $sep
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

# Python emits UTF-8; make the PowerShell host decode it as UTF-8 so Chinese
# report lines are readable instead of mojibake.
try {
    [Console]::OutputEncoding = [Text.Encoding]::UTF8
    $OutputEncoding = [Text.Encoding]::UTF8
} catch {
    # Non-interactive hosts may not expose a console; encoding is cosmetic only.
}

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    # Merge stderr into stdout so unittest progress (written to stderr) is not
    # rendered as a red NativeCommandError while keeping the real exit code.
    & $python @args 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $_.Exception.Message
        } else {
            Write-Host $_
        }
    }
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($null -ne $code) { exit $code }
