param(
    [ValidateSet('Verify','Full')]
    [string]$Mode = 'Verify',
    [string]$PythonPath
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:SOURCE_DATE_EPOCH = '1796169600'
$projectRoot = $PSScriptRoot
if (!$PythonPath) {
    $PythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
}
elseif (!(Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "Python executable was not found: $PythonPath"
}
$pythonPath = [System.IO.Path]::GetFullPath($PythonPath)
function Check-Exit {
    if ($LASTEXITCODE -ne 0) { throw "The preceding command exited with $LASTEXITCODE." }
}
if (!(Test-Path -LiteralPath $pythonPath)) {
    python -m venv (Join-Path $projectRoot '.venv')
    Check-Exit
    & $pythonPath -m pip install --no-deps 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
    Check-Exit
    & $pythonPath -m pip install -r (Join-Path $projectRoot 'requirements-win-py313.lock')
    Check-Exit
}
$workRoot = $projectRoot
if ($Mode -eq 'Full') {
    $workRoot = Join-Path $projectRoot ('reproductions\' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-ffff'))
    New-Item -ItemType Directory -Path $workRoot | Out-Null
    foreach ($folder in @('src','tests','configs','data','paper','logs','results','sources')) {
        New-Item -ItemType Directory -Path (Join-Path $workRoot $folder) | Out-Null
    }
    foreach ($folder in @('src','tests')) {
        Get-ChildItem -LiteralPath (Join-Path $projectRoot $folder) -File -Filter '*.py' | Copy-Item -Destination (Join-Path $workRoot $folder)
    }
    foreach ($file in @('design.json','layer_interventions.json')) {
        Copy-Item -LiteralPath (Join-Path $projectRoot "configs\$file") -Destination (Join-Path $workRoot 'configs')
    }
    foreach ($file in @('en.tex','zh.tex','exhibits.tex','references.bib','IEEEtran.cls','IEEEtran.bst')) {
        Copy-Item -LiteralPath (Join-Path $projectRoot "paper\$file") -Destination (Join-Path $workRoot 'paper')
    }
    $archive = Join-Path $projectRoot 'data\Python-3.13.2.tgz'
    if (Test-Path -LiteralPath $archive) {
        Copy-Item -LiteralPath $archive -Destination (Join-Path $workRoot 'data')
    }
}
Push-Location -LiteralPath $workRoot
try {
    if (!(Test-Path -LiteralPath 'data\manifest.json') -or @(Get-ChildItem -LiteralPath 'data' -Filter '*.bin').Count -lt 6) {
        & $pythonPath src\data.py
        Check-Exit
    }
    & $pythonPath tests\test_experiment.py 2>&1 | Tee-Object -FilePath 'logs\correctness.txt'
    Check-Exit
    if ($Mode -eq 'Full') {
        $hardware = [ordered]@{
            cpu = (Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
            machine = (Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,TotalPhysicalMemory)
            os = (Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber)
            graphics = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)
        }
        $hardware | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath 'logs\hardware.json' -Encoding utf8
        & $pythonPath src\interventions.py --register
        Check-Exit
        & $pythonPath -u src\experiment.py all
        Check-Exit
        foreach ($stage in @('replay','numerics','interventions','joint_followup','devfiles','measure_setup')) {
            & $pythonPath -u ("src\" + $stage + '.py')
            Check-Exit
        }
    }
    $reportStages = if ($Mode -eq 'Full') { @('results') } else { @('results','present','build_papers','verify','audit_evidence') }
    foreach ($stage in $reportStages) {
        & $pythonPath ("src\" + $stage + '.py')
        Check-Exit
    }
    if ($Mode -eq 'Full') {
        & $pythonPath src\verify.py --data-only
        Check-Exit
    }
    Write-Output ("Verified project: " + $workRoot)
}
finally {
    Pop-Location
}
