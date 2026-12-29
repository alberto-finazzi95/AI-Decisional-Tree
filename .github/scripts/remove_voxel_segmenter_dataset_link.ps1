$ErrorActionPreference = "Stop"

if ($env:VOXEL_DATA_JUNCTION_CREATED -eq "true") {
    $repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
    $projectDataPath = Join-Path $repositoryRoot "ai-decisional-tree\file"

    foreach ($directoryName in @("dataset", "train", "val", "test")) {
        $linkPath = Join-Path $projectDataPath $directoryName
        $link = Get-Item -LiteralPath $linkPath -Force -ErrorAction SilentlyContinue
        if ($link -and $link.LinkType -eq "Junction") {
            & $env:ComSpec /c rmdir "$linkPath"
            if ($LASTEXITCODE -ne 0) {
                throw "Could not remove temporary dataset junction: $linkPath"
            }
        }
    }
}
