param()

$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$projectRoot = Join-Path $repositoryRoot "ai-decisional-tree"
$configPath = Join-Path $projectRoot "config\config.ini"

$githubToken = $env:GH_TOKEN
if ([string]::IsNullOrWhiteSpace($githubToken)) {
    if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
        throw "Set GH_TOKEN or install and authenticate GitHub CLI for local publishing."
    }

    $githubToken = & gh auth token --hostname github.com
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($githubToken)) {
        throw "Could not obtain a GitHub token. Authenticate with 'gh auth login' or set GH_TOKEN."
    }
    $githubToken = $githubToken.Trim()
}

$repository = $env:GITHUB_REPOSITORY
if ([string]::IsNullOrWhiteSpace($repository)) {
    $remoteUrl = & git -C $repositoryRoot remote get-url origin
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($remoteUrl)) {
        throw "Could not determine the GitHub repository from the origin remote."
    }
    $remoteUrl = $remoteUrl.Trim()

    $repository = $remoteUrl -replace '^.*github\.com[:/]', ''
    $repository = ($repository -replace '\.git$', '').TrimEnd('/')
}
if ($repository -notmatch '^[^/]+/[^/]+$') {
    throw "Invalid GitHub repository name: $repository"
}

$apiHeaders = @{
    Authorization = "Bearer $githubToken"
    Accept = "application/vnd.github+json"
    "X-GitHub-Api-Version" = "2022-11-28"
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

$releaseRequest = @{
    tag_name = $releaseTag
    target_commitish = $commit
    name = $releaseTitle
    body = $releaseNotes
    draft = $false
    prerelease = $false
} | ConvertTo-Json
$release = Invoke-RestMethod `
    -Uri "https://api.github.com/repos/$repository/releases" `
    -Method Post `
    -Headers $apiHeaders `
    -ContentType "application/vnd.github+json" `
    -Body $releaseRequest

$uploadUrl = $release.upload_url -replace '\{\?name,label\}$', ''
$ProgressPreference = "SilentlyContinue"
foreach ($artifactPath in @($modelPath, $metricsPath)) {
    $assetName = [System.IO.Path]::GetFileName($artifactPath)
    $assetUrl = "$uploadUrl?name=$([uri]::EscapeDataString($assetName))"
    Invoke-WebRequest `
        -Uri $assetUrl `
        -Method Post `
        -Headers $apiHeaders `
        -ContentType "application/octet-stream" `
        -InFile $artifactPath `
        -UseBasicParsing | Out-Null
}

Write-Host "Published model and validation metrics in GitHub Release $releaseTag."
