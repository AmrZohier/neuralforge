# Creates .venv and installs what the app needs.
# -TorchFrom points at an environment that already has PyTorch, to reuse it instead of downloading about 3 GB again.
param([string]$TorchFrom = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = if ($TorchFrom) { Join-Path $TorchFrom "Scripts\python.exe" } else { "python" }
if (-not (Test-Path ".venv")) { & $python -m venv .venv }
$venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if ($TorchFrom) {
    $shared = Join-Path (Resolve-Path $TorchFrom) "Lib\site-packages"
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot ".venv\Lib\site-packages\shared_ai_env.pth"), "$shared`n")
} else {
    & $venv -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE) { throw "Installing PyTorch failed" }
}
& $venv -m pip install numpy pandas pyarrow psutil PySide6-Essentials pyqtgraph matplotlib SciencePlots pytest
if ($LASTEXITCODE) { throw "Installing the app's packages failed" }
& $venv -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'none')"
Write-Host "Done. Double-click NeuralForge.cmd to open the app."
