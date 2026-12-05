# Start Looma Backend and Frontend in local development mode (Windows PowerShell)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Write-Host "Starting Looma Backend (FastAPI on port 8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\backend'; uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"

Write-Host "Starting Looma Frontend (Next.js on port 3000)..." -ForegroundColor Magenta
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\frontend'; npm run dev"
