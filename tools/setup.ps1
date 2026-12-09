# Windows 一鍵安裝:在 repo 根目錄執行  powershell -ExecutionPolicy Bypass -File tools\setup.ps1
# 有 conda 就建 conda 環境 cubestitch;沒有就用 python -m venv .venv
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Get-Command conda -ErrorAction SilentlyContinue) {
    conda env create -f environment.yml
    if (-not $?) { conda env update -f environment.yml --prune }
    conda run -n cubestitch python tools\check_env.py
    Write-Host "完成:conda activate cubestitch ; python -m cubestitch"
} else {
    python -m venv .venv
    .\.venv\Scripts\python -m pip install --upgrade pip
    .\.venv\Scripts\python -m pip install -r requirements.txt
    .\.venv\Scripts\python tools\check_env.py
    Write-Host "完成:.\.venv\Scripts\activate ; python -m cubestitch"
}
