param()

$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$projectRoot = Join-Path $repositoryRoot "ai-decisional-tree"
$configPath = Join-Path $projectRoot "config\config.ini"

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI (gh) is required. Install it and authenticate with 'gh auth login'."
}

gh auth status --hostname github.com
if ($LASTEXITCODE -ne 0) {
    throw "GitHub CLI is not authenticated. Run 'gh auth login' and retry."
}

$trainSetting = Select-String -Path $configPath -Pattern '^\s*train voxel segmenter\s*=\s*(.*?)\s*$' |
    Select-Object -First 1
if (-not $trainSetting) {
    throw "The 'train voxel segmenter' option is missing from $configPath."
}

$trainEnabled = $trainSetting.Matches[0].Groups[1].Value.Trim().Trim('"')
if ($trainEnabled.ToLowerInvariant() -ne "true") {
    throw "Set 'train voxel segmenter = True' in config.ini before running this script."
}

$outputSetting = Select-String -Path $configPath -Pattern '^\s*output_path\s*=\s*(.*?)\s*$' |
    Select-Object -First 1
if (-not $outputSetting) {
    throw "The 'output_path' option is missing from $configPath."
}

$outputPath = $outputSetting.Matches[0].Groups[1].Value.Trim().Trim([char]'"')
if ([System.IO.Path]::IsPathRooted($outputPath)) {
    $outputDirectory = $outputPath
} else {
    $outputDirectory = Join-Path $projectRoot $outputPath
}
$modelDirectory = Join-Path $outputDirectory "models"
$modelPath = Join-Path $modelDirectory "voxel_segmenter.joblib"
$metricsPath = Join-Path $modelDirectory "voxel_segmenter_validation.json"

Set-Location $projectRoot
python "__main__.py"
if ($LASTEXITCODE -ne 0) {
    throw "Voxel segmenter training failed with exit code $LASTEXITCODE."
}

foreach ($artifactPath in @($modelPath, $metricsPath)) {
    if (-not (Test-Path -LiteralPath $artifactPath -PathType Leaf)) {
        throw "Expected training artifact was not created: $artifactPath"
    }
}

$commit = (& git -C $repositoryRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "Could not determine the current Git commit."
}
$shortCommit = (& git -C $repositoryRoot rev-parse --short HEAD).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "Could not determine the abbreviated Git commit."
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$releaseTag = "voxel-segmenter-$timestamp-$shortCommit"
$releaseTitle = "Voxel segmenter $timestamp ($shortCommit)"
$releaseNotes = "Voxel segmenter model and validation metrics trained from commit $commit."

Set-Location $repositoryRoot
gh release create $releaseTag $modelPath $metricsPath `
    --title $releaseTitle `
    --notes $releaseNotes `
    --target $commit
if ($LASTEXITCODE -ne 0) {
    throw "Could not create GitHub Release $releaseTag."
}

Write-Host "Published model and validation metrics in GitHub Release $releaseTag."
