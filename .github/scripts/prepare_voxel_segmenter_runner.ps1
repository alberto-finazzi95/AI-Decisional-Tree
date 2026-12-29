$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$projectRoot = Join-Path $repositoryRoot "ai-decisional-tree"
$configPath = Join-Path $projectRoot "config\config.ini"

if ([string]::IsNullOrWhiteSpace($env:GH_TOKEN)) {
    throw "GH_TOKEN is missing; the workflow needs a token to publish the Release."
}

if ([string]::IsNullOrWhiteSpace($env:VOXEL_PYTHON_PATH)) {
    throw "Set the repository Actions variable VOXEL_PYTHON_PATH to the venv's python.exe."
}

$pythonPath = (Resolve-Path -LiteralPath $env:VOXEL_PYTHON_PATH).Path
$pythonOutput = & $pythonPath --version 2>&1
$pythonExitCode = $LASTEXITCODE
$pythonVersion = ($pythonOutput | Out-String).Trim()
if ($pythonExitCode -ne 0 -or $pythonVersion -notmatch 'Python 3\.14(\.|$)') {
    throw @"
The runner service account cannot execute the configured Python 3.14 interpreter at '$pythonPath'.
Grant it access to both the venv and its base Python installation, or run the runner service under an account that can.
Details: $pythonVersion
"@
}

& $pythonPath -m pip --version
if ($LASTEXITCODE -ne 0) {
    throw "The configured Python environment does not have pip installed."
}

$pythonDirectory = Split-Path -Parent $pythonPath
Add-Content -Path $env:GITHUB_PATH -Value $pythonDirectory -Encoding ASCII

if ([string]::IsNullOrWhiteSpace($env:VOXEL_DATA_PATH)) {
    throw "Set the repository Actions variable VOXEL_DATA_PATH to the persistent dataset folder."
}

$dataPath = (Resolve-Path -LiteralPath $env:VOXEL_DATA_PATH).Path
foreach ($relativePath in @(
    "dataset\summary.csv",
    "train\volumes",
    "val\volumes",
    "test\volumes"
)) {
    $requiredPath = Join-Path $dataPath $relativePath
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required dataset path is missing: $requiredPath"
    }
}

foreach ($split in @("train", "val", "test")) {
    $volumePath = Join-Path $dataPath "$split\volumes"
    $parquetFile = Get-ChildItem -LiteralPath $volumePath -Filter "*.parquet" -File |
        Select-Object -First 1
    if (-not $parquetFile) {
        throw "No Parquet files found in $volumePath."
    }
}

$configContent = Get-Content -LiteralPath $configPath -Raw
if ($configContent -notmatch '(?im)^\s*import data\s*=\s*False\s*$') {
    throw "Set 'import data = False' to reuse the persistent Parquet files."
}
if ($configContent -notmatch '(?im)^\s*train voxel segmenter\s*=\s*True\s*$') {
    throw "Set 'train voxel segmenter = True' in config.ini."
}

$projectDataPath = Join-Path $projectRoot "file"
if (Test-Path -LiteralPath $projectDataPath) {
    throw "Refusing to replace existing path: $projectDataPath"
}

New-Item -ItemType Directory -Path $projectDataPath | Out-Null
Add-Content -Path $env:GITHUB_ENV -Value "VOXEL_DATA_JUNCTION_CREATED=true" -Encoding ASCII

foreach ($directoryName in @("dataset", "train", "val", "test")) {
    $linkPath = Join-Path $projectDataPath $directoryName
    $targetPath = Join-Path $dataPath $directoryName
    New-Item -ItemType Junction -Path $linkPath -Target $targetPath | Out-Null
}
