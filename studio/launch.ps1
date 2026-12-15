$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Get-StudioPort {
    $listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    foreach ($port in 7865..7874) {
        if ($listeners.Port -notcontains $port) { return $port }
        $url = "http://127.0.0.1:$port"
        try {
            $status = Invoke-RestMethod -Uri "$url/status" -TimeoutSec 2 -MaximumRedirection 0
        } catch { continue }
        if ($status.studio_version -eq 3 -and $status.device) {
            Write-Host "Studio is already running at $url"
            Start-Process -FilePath $url
            return 0
        }
    }
    throw 'Ports 7865 through 7874 are busy. Close an old Studio window and try again.'
}

function Get-StudioTrainingPython {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { return }
    $distros = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss\*' -ErrorAction SilentlyContinue
    if ($distros.DistributionName -notcontains 'Ubuntu') { return }
    try {
        $linuxHome = & wsl.exe -d Ubuntu --exec /usr/bin/printenv HOME 2>$null
        if ($LASTEXITCODE -ne 0 -or $linuxHome -notlike '/*') { return }
        $candidate = "$($linuxHome.Trim())/projects/CodeGenAI/.venv/bin/python"
        & wsl.exe -d Ubuntu --exec /usr/bin/test -x $candidate *> $null
        if ($LASTEXITCODE -eq 0) { return $candidate }
    } catch { return }
}

function Initialize-StudioPython {
    if (-not (Test-Path -LiteralPath $python)) {
        Write-Host 'Preparing a Windows Python environment...'
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        $native = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($launcher) {
            & $launcher.Source -3.11 -m venv .venv
        } elseif ($native -and $native.Source -notlike '*\WindowsApps\*') {
            & $native.Source -m venv .venv
        }
        if (-not (Test-Path -LiteralPath $python) -or $LASTEXITCODE -ne 0) {
            throw 'Install 64-bit Python 3.11 with the Python launcher from python.org. Then reopen Studio.'
        }
    }
    $signature = (Get-FileHash -LiteralPath 'requirements.txt' -Algorithm SHA256).Hash
    $stamp = '.venv\studio-ready'
    if ((Test-Path $stamp) -and (Get-Content $stamp -TotalCount 1) -eq $signature) { return }
    Write-Host 'Installing Windows dependencies. Leave this window open.'
    & $python -m pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed. Check the messages above and retry.' }
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Check the messages above and retry.' }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Package checks failed. Check the messages above and retry.' }
    Set-Content -LiteralPath $stamp -Value $signature -Encoding Ascii
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
foreach ($item in 'studio.py','studio.html','requirements.txt','adapter\adapter_config.json','adapter\adapter_model.safetensors','adapter\tokenizer.json') {
    if (-not (Test-Path -LiteralPath $item -PathType Leaf)) {
        throw "Missing $item. Extract the entire Studio ZIP first."
    }
}
$port = Get-StudioPort
if ($port -eq 0) { exit 0 }
$trainingPython = Get-StudioTrainingPython
if (-not $trainingPython) { Initialize-StudioPython }

$url = "http://127.0.0.1:$port"
Write-Host "Starting Studio at $url. Keep this window open. Press Ctrl+C to stop."
$browser = Start-Job -ArgumentList $url -ScriptBlock {
    param($url)
    while ($true) {
        Start-Sleep -Seconds 2
        try {
            $status = Invoke-RestMethod -Uri "$url/status" -TimeoutSec 3 -MaximumRedirection 0
        } catch { continue }
        if ($status.studio_version -eq 3 -and $status.device) {
            Start-Process -FilePath $url
            break
        }
    }
}
try {
    if ($trainingPython) {
        Write-Host 'Using the existing CodeGenAI training environment.'
        & wsl.exe -d Ubuntu --cd $PSScriptRoot --exec $trainingPython ./studio.py --port $port
    } else {
        & $python studio.py --port $port
    }
    if ($LASTEXITCODE -ne 0) { throw 'Studio exited. Check the error above.' }
} finally {
    Remove-Job -Job $browser -Force -ErrorAction SilentlyContinue
}
