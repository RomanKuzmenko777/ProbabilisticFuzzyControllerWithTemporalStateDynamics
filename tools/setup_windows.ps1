$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pins = Get-Content -LiteralPath (Join-Path $repoRoot 'integrity\environment_downloads.json') -Raw | ConvertFrom-Json
$cache = Join-Path $repoRoot '.local\downloads'
$runtime = Join-Path $repoRoot '.local\python385'
New-Item -ItemType Directory -Path $cache -Force | Out-Null
New-Item -ItemType Directory -Path $runtime -Force | Out-Null

function Get-VerifiedArchive($url, $sha256, $destination) {
    if (-not (Test-Path -LiteralPath $destination)) {
        Invoke-WebRequest -Uri $url -OutFile $destination
    }
    $actual = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $sha256) { throw "Download checksum mismatch: $destination" }
}

$pythonZip = Join-Path $cache 'python-3.8.5-embed-amd64.zip'
$numpyWheel = Join-Path $cache 'numpy-1.24.4-cp38-cp38-win_amd64.whl'
Get-VerifiedArchive $pins.python.url $pins.python.sha256 $pythonZip
Get-VerifiedArchive $pins.numpy.url $pins.numpy.sha256 $numpyWheel
$python = Join-Path $runtime 'python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Expand-Archive -LiteralPath $pythonZip -DestinationPath $runtime
}
$packages = Join-Path $runtime 'Lib\site-packages'
New-Item -ItemType Directory -Path $packages -Force | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $packages 'numpy\__init__.py'))) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($numpyWheel, $packages)
}
@('python38.zip', '.', 'Lib\site-packages') | Set-Content -LiteralPath (Join-Path $runtime 'python38._pth') -Encoding ascii
& $python -X utf8 -c "import sys,numpy; assert sys.version_info[:3]==(3,8,5); assert numpy.__version__=='1.24.4'; print(sys.version); print('NumPy',numpy.__version__); print('Native sum:',sum([0.1]*10))"
if ($LASTEXITCODE -ne 0) { throw 'Reference environment validation failed' }
Write-Output "Reference interpreter ready: $python"
