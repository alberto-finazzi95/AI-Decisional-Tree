$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$projectRoot = Join-Path $repositoryRoot "ai-decisional-tree"
$configPath = Join-Path $projectRoot "config\config.ini"

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI (gh) is required on the self-hosted runner."
}

gh auth status --hostname github.com
if ($LASTEXITCODE -ne 0) {
    throw "GitHub CLI authentication failed. Check the workflow GH_TOKEN."
}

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

New-Item -ItemType Junction -Path $projectDataPath -Target $dataPath | Out-Null
Add-Content -Path $env:GITHUB_ENV -Value "VOXEL_DATA_JUNCTION_CREATED=true" -Encoding ASCII
