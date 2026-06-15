"""
One-time downloader for IndicWhisper weights — no HF token required.

Repo: parthiv11/indic_whisper_nodcil  (community mirror of AI4Bharat IndicWhisper,
publicly accessible without authentication. The original `ai4bharat/indicwhisper`
HF path is unavailable; AI4Bharat distributes officially via Vistaar GitHub.)

Run once before benchmark.py:
    python download_model.py

Downloads ~6 GB to ./model/ . Resumable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make sure HF client does NOT try to read a token from env / ~/.huggingface
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)

from huggingface_hub import snapshot_download

REPO_ID = "parthiv11/indic_whisper_nodcil"
LOCAL_DIR = Path(__file__).parent / "model"
LOCAL_DIR.mkdir(exist_ok=True)

print(f"[INFO] Downloading {REPO_ID} -> {LOCAL_DIR}")
path = snapshot_download(
    repo_id=REPO_ID,
    local_dir=str(LOCAL_DIR),
    local_dir_use_symlinks=False,
    token=False,          # disables auth; required for public-only mode
    resume_download=True,
    allow_patterns=[
        "*.json", "*.txt",
        "*.bin", "*.safetensors",
        "tokenizer*", "preprocessor*", "generation_config*",
    ],
)
print(f"[OK] Model downloaded to: {path}")
print(f"[NEXT] Run: python benchmark.py")
