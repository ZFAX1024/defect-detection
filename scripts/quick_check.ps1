param(
    [string]$Category = "bottle",
    [switch]$WithSmokeTrain
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

Write-Host "Project root: $ProjectRoot"

$PythonExe = "python"
if (Get-Command conda -ErrorAction SilentlyContinue) {
    Write-Host "Activating conda environment: cv_pytorch"
    conda activate cv_pytorch
} else {
    $Candidates = @(
        "D:\Anaconda\envs\cv_pytorch\python.exe",
        "$env:USERPROFILE\anaconda3\envs\cv_pytorch\python.exe",
        "$env:USERPROFILE\miniconda3\envs\cv_pytorch\python.exe",
        "C:\ProgramData\anaconda3\envs\cv_pytorch\python.exe",
        "C:\ProgramData\miniconda3\envs\cv_pytorch\python.exe"
    )
    $PythonExe = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $PythonExe) {
        throw "Cannot find conda command or cv_pytorch python.exe. Please run from Anaconda PowerShell or adjust scripts\quick_check.ps1."
    }
    Write-Host "conda command not found in this shell; using environment Python: $PythonExe"
}

Write-Host "`n[1/4] Python version"
& $PythonExe --version

Write-Host "`n[2/4] Import check"
& $PythonExe -c "import torch, cv2, streamlit, sklearn, yaml, numpy; print('imports ok'); print('torch', torch.__version__, 'cuda', torch.version.cuda)"

Write-Host "`n[3/4] Source compile check"
& $PythonExe -m compileall "app.py" "dataset" "models" "utils" "scripts" "train" "test" "experiments"

Write-Host "`n[4/4] CUDA check"
& $PythonExe "scripts\check_cuda.py"

$CategoryDir = Join-Path $ProjectRoot "data\mvtec\$Category"
if (Test-Path $CategoryDir) {
    Write-Host "`nDataset found, checking MVTec category: $Category"
    & $PythonExe "scripts\check_dataset.py" --category $Category

    if ($WithSmokeTrain) {
        Write-Host "`nRunning smoke train for AutoEncoder and EfficientAD"
        & $PythonExe "scripts\smoke_train.py" --model autoencoder --category $Category
        & $PythonExe "scripts\smoke_train.py" --model efficientad --category $Category
    }
} else {
    Write-Host "`nDataset category not found, skipped dataset/smoke checks: $CategoryDir"
}

Write-Host "`nQuick check passed."
