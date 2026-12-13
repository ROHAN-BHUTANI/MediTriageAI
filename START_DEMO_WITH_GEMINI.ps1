# Asks for your Gemini API key (hidden input), keeps it only in this window's environment, then starts the dashboard.
# The key is never written to a file or to the repository. Closing this window forgets it.
$k = Read-Host "Paste your Gemini API key and press Enter (input is hidden)" -AsSecureString
$env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($k))
if (-not $env:GEMINI_API_KEY) { Write-Host "No key entered; starting without the AI second opinion."; Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue }
& "$PSScriptRoot\START_DEMO.ps1"
