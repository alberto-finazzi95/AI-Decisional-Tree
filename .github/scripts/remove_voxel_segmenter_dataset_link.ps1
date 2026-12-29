$ErrorActionPreference = "Stop"

if ($env:VOXEL_DATA_JUNCTION_CREATED -eq "true") {
    $repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
    $projectDataPath = Join-Path $repositoryRoot "ai-decisional-tree\file"

    & $env:ComSpec /c rmdir "$projectDataPath"
    if ($LASTEXITCODE -ne 0) {
        throw "Could not remove temporary dataset junction: $projectDataPath"
    }
}
