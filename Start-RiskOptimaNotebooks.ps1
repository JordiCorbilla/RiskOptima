# Install the latest public RiskOptima release and open this repo in JupyterLab.
param([switch]$Candidate)
$ErrorActionPreference = 'Stop'

$venv = Join-Path $PSScriptRoot '.venv'
if ($Candidate) { $venv = Join-Path $venv 'notebooks-rc1' }
$python = Join-Path $venv 'Scripts\python.exe'
$previousPythonPath = $env:PYTHONPATH
$previousSafePath = $env:PYTHONSAFEPATH

Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not (Test-Path -LiteralPath $python)) {
        & py -3.12 -m venv $venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.12 virtual environment.' }
    }

    # Keep the installed wheel ahead of the checkout while making local examples importable.
    $env:PYTHONSAFEPATH = '1'
    $sitePackages = Join-Path $venv 'Lib\site-packages'
    $env:PYTHONPATH = "$sitePackages$([IO.Path]::PathSeparator)$PSScriptRoot"

    if ($Candidate) {
        & $python -m pip install . jupyterlab
    } else {
        & $python -m pip install --upgrade riskoptima jupyterlab
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not install RiskOptima and JupyterLab.' }

    & $python -m ipykernel install --sys-prefix --name riskoptima-local --display-name 'Python (RiskOptima)'
    if ($LASTEXITCODE -ne 0) { throw 'Could not register the RiskOptima notebook kernel.' }

    & $python -c "import riskoptima; print('Launching JupyterLab with RiskOptima', riskoptima.__version__)"
    if ($LASTEXITCODE -ne 0) { throw 'Could not import the installed RiskOptima package.' }

    & $python -m jupyterlab
    if ($LASTEXITCODE -ne 0) { throw "JupyterLab exited with code $LASTEXITCODE." }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:PYTHONSAFEPATH = $previousSafePath
    Pop-Location
}
