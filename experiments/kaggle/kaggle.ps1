param(
    [Parameter(Position=0)]
    [ValidateSet('check','login','init','push','status','output')]
    [string]$Action = 'check',
    [string]$Username,
    [string]$Kernel = 'lifemate-gpu-check'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$linuxRepo = '/mnt/' + $repo.Substring(0,1).ToLowerInvariant() + $repo.Substring(2).Replace('\','/')
$python = "$linuxRepo/.kaggle/cli/bin/python"
$launcher = "$linuxRepo/experiments/kaggle/kaggle_cli.py"
$config = "$linuxRepo/.kaggle"
function Invoke-Kaggle {
    & wsl -d Ubuntu-22.04 -- env "KAGGLE_CONFIG_DIR=$config" $python $launcher @args
    if ($LASTEXITCODE -ne 0) { throw "Kaggle command failed (exit $LASTEXITCODE)." }
}
switch ($Action) {
    'check' {
        & wsl -d Ubuntu-22.04 -- $python --version
        if ($LASTEXITCODE -ne 0) { throw 'Kaggle environment is missing.' }
        Invoke-Kaggle --version
    }
    'login' {
        New-Item -ItemType Directory -Force -Path (Join-Path $repo '.kaggle') | Out-Null
        Write-Output "Save legacy API credentials as $repo\.kaggle\kaggle.json from https://www.kaggle.com/settings/api"
    }
    'init' {
        if ($Username -notmatch '^[a-zA-Z0-9_-]+$' -or $Kernel -notmatch '^[a-zA-Z0-9-]+$') {
            throw 'Supply -Username <Kaggle username>; Kernel must be a slug.'
        }
        $target = Join-Path $repo 'outputs/kaggle/kernel'
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'kaggle_gpu_check.py') -Destination $target
        $metadata = [ordered]@{
            id = "$Username/$Kernel"; title = $Kernel; code_file = 'kaggle_gpu_check.py'
            language = 'python'; kernel_type = 'script'; is_private = $true
            enable_gpu = $true; enable_internet = $false
            dataset_sources = @(); competition_sources = @(); kernel_sources = @()
        }
        $json = $metadata | ConvertTo-Json -Depth 5
        [IO.File]::WriteAllText((Join-Path $target 'kernel-metadata.json'), $json, (New-Object Text.UTF8Encoding($false)))
        Write-Output "Prepared private GPU check: $($metadata.id)"
    }
    'push' {
        $meta = Get-Content (Join-Path $repo 'outputs/kaggle/kernel/kernel-metadata.json') -Raw | ConvertFrom-Json
        if ($meta.id -like 'local-setup/*') { throw 'Run init with your real Kaggle username first.' }
        Invoke-Kaggle kernels push -p "$linuxRepo/outputs/kaggle/kernel"
    }
    default {
        $metadataPath = Join-Path $repo 'outputs/kaggle/kernel/kernel-metadata.json'
        $id = (Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json).id
        if ($Action -eq 'status') { Invoke-Kaggle kernels status $id }
        else { Invoke-Kaggle kernels output $id -p "$linuxRepo/outputs/kaggle/results" }
    }
}
