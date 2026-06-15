# One-shot setup for the Indic Parler-TTS benchmark.
# Run from inside the IndicParlerTTS folder:
#   .\setup.ps1
#
# What this does:
#   1) creates a local .venv
#   2) installs torch with CUDA 12.1 wheels
#   3) installs the rest of requirements.txt (parler-tts from GitHub)
#
# After it finishes:
#   .\.venv\Scripts\Activate.ps1
#   python benchmark.py

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    Write-Host "==> Creating virtual environment (.venv)..."
    python -m venv .venv
}

Write-Host "==> Activating .venv..."
& ".\.venv\Scripts\Activate.ps1"

Write-Host "==> Upgrading pip..."
python -m pip install --upgrade pip wheel setuptools

Write-Host "==> Installing torch (CUDA 12.1)..."
pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

Write-Host "==> Installing remaining requirements..."
pip install -r requirements.txt

Write-Host ""
Write-Host "Done. Run the benchmark with:"
Write-Host "    .\.venv\Scripts\Activate.ps1"
Write-Host "    python benchmark.py"
