$ErrorActionPreference = 'Stop'
$targetRoot = Join-Path $PSScriptRoot '..\third_party\preprocessing'
New-Item -ItemType Directory -Force -Path $targetRoot | Out-Null
$sources = @(
    @{name='ibm-multi-gnn'; url='https://github.com/IBM/Multi-GNN.git'; patterns=@('/*.py','/README*','/LICENSE*','/NOTICE*','/data_config.json','/env.yml','/model_settings.json')},
    @{name='paysim-fraud-detection'; url='https://github.com/rayenlatrech/fraud-detection-paysim.git'; patterns=@('/src/','/README*','/LICENSE*','/NOTICE*','/requirements*','/pyproject.toml')},
    @{name='paysim-etl'; url='https://github.com/ShenggKai/paysim.git'; patterns=@('/scripts/','/README*','/LICENSE*','/NOTICE*','/requirements*','/sql/')},
    @{name='amlsim-python-lab'; url='https://github.com/TigerGraph-DevLabs/AMLSim_Python_Lab.git'; patterns=@('/notebooks/','/db_scripts/','/README*','/LICENSE*','/NOTICE*')}
)
$manifest = @()
foreach ($source in $sources) {
    $destination = Join-Path $targetRoot $source.name
    if (-not (Test-Path -LiteralPath $destination)) {
        & git -c http.version=HTTP/1.1 clone --depth 1 --filter=blob:none --no-checkout $source.url $destination
        if ($LASTEXITCODE -ne 0) { throw "Clone failed: $($source.name)" }
    }
    $origin = & git -C $destination remote get-url origin
    if ($LASTEXITCODE -ne 0 -or $origin -ne $source.url) { throw "Unexpected checkout: $destination" }
    $trackedChanges = & git -C $destination diff --name-only HEAD
    # A fresh --no-checkout clone has missing working files; do not reset an existing checkout.
    if ((Test-Path (Join-Path $destination 'README.md')) -and $trackedChanges) {
        throw "Local edits detected; preserving checkout: $destination"
    }
    & git -C $destination -c http.version=HTTP/1.1 sparse-checkout set --no-cone @($source.patterns)
    if ($LASTEXITCODE -ne 0) { throw "Sparse checkout failed: $($source.name)" }
    & git -C $destination -c http.version=HTTP/1.1 checkout
    if ($LASTEXITCODE -ne 0) { throw "Checkout failed: $($source.name)" }
    $commit = & git -C $destination rev-parse HEAD
    $selected = & git -C $destination ls-files
    $files = @()
    foreach ($relative in $selected) {
        $file = Join-Path $destination $relative
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            $files += @{path=$relative; sha256=(Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()}
        }
    }
    $manifest += @{name=$source.name; repository=$source.url; commit=$commit; files=$files; sparse_patterns=$source.patterns}
    Write-Output "Ready: $($source.name), commit=$commit, files=$($files.Count)"
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $targetRoot 'manifest.json') -Encoding utf8
