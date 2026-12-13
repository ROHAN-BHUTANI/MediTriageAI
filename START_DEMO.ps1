# Start the MediTriageAI dashboard on the first free port from 8791. Stop it with Ctrl+C.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$port = 8791
while (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { $port++ }
Write-Host "Starting on http://localhost:$port (research prototype, not a medical device)"
Start-Process "http://localhost:$port"
python -m streamlit run prototype/app.py --server.port $port --server.address localhost --server.headless true
