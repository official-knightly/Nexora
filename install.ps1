$ErrorActionPreference = 'Stop'
$root = Join-Path $env:LOCALAPPDATA 'SearchbotCLI'
New-Item -ItemType Directory -Force -Path $root | Out-Null
py -3 -m venv "$root\venv"
if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.10+ with the Python launcher first.' }
& "$root\venv\Scripts\python.exe" -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
& "$root\venv\Scripts\python.exe" -m pip install 'git+https://github.com/official-knightly/searchbot.git'
if ($LASTEXITCODE -ne 0) { throw 'Searchbot installation failed' }
$bin = "$root\venv\Scripts"
$userPath = [Environment]::GetEnvironmentVariable('Path','User')
if (($userPath -split ';') -notcontains $bin) {
  [Environment]::SetEnvironmentVariable('Path', "$userPath;$bin", 'User')
}
$env:Path = "$bin;$env:Path"
Write-Host 'Installed. Run searchbot. Open a new terminal if needed.'
