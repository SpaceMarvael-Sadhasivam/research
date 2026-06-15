"""
Bhashini IndicWhisper STT Benchmark (ULCA API pipeline)
───────────────────────────────────────────────────────
Pipeline flow:
  1. POST /ulca/apis/v0/model/getModelsPipeline  -> retrieve pipeline config
     for "asr" task in the requested language.  Returns callbackUrl + auth headers.
  2. POST <callbackUrl>  with base64-encoded audio  -> transcript.

Auth (free PoC tier; sign up at https://bhashini.gov.in/):
  ULCA_USER_ID   = "<your user id>"
  ULCA_API_KEY   = "<your ulca api key>"
  Inference auth headers are returned by step (1).

Languages: 22 scheduled Indian languages (subset tested here).
Input:     ../Faster-Whisper/audio_samples/*.wav
Metrics:   per-file latency, P50 / P95 / P99, RTF (real-time factor)

NOTE on "GPU only": Bhashini runs on government-hosted GPUs. Client side has
no CUDA dependency.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path

import requests
import soundfile as sf
from dotenv import load_dotenv

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()
ULCA_USER_ID = os.getenv("ULCA_USER_ID")
ULCA_API_KEY = os.getenv("ULCA_API_KEY")
PIPELINE_CONFIG_URL = "https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline"
PIPELINE_ID = "64392f96daac500b55c543cd"  # Bhashini IndicWhisper / IIT-Madras ASR pipeline

AUDIO_DIR = Path(__file__).parent.parent / "Faster-Whisper" / "audio_samples"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Bhashini ASR supported language subset matching our test files.
SUPPORTED = {
    "bn": "bn",
    "hi": "hi",
    "kn": "kn",
    "ml": "ml",
    "ta": "ta",
    "te": "te",
}

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "run.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("bhashini")


if not ULCA_USER_ID or not ULCA_API_KEY:
    log.error("ULCA_USER_ID and ULCA_API_KEY must be set (.env or env vars).")
    log.error("Sign up at https://bhashini.gov.in/ulca/user/login")
    sys.exit(1)


# ── Step 1: fetch pipeline config for each language ───────────────────────────
def fetch_pipeline_config(src_lang: str) -> dict:
    body = {
        "pipelineTasks": [
            {"taskType": "asr", "config": {"language": {"sourceLanguage": src_lang}}}
        ],
        "pipelineRequestConfig": {"pipelineId": PIPELINE_ID},
    }
    headers = {
        "userID": ULCA_USER_ID,
        "ulcaApiKey": ULCA_API_KEY,
        "Content-Type": "application/json",
    }
    r = requests.post(PIPELINE_CONFIG_URL, headers=headers, json=body, timeout=30)
    r.raise_for_status()
    return r.json()


# ── Step 2: compute (transcribe) audio ────────────────────────────────────────
def transcribe(cfg: dict, audio_b64: str, src_lang: str) -> tuple[str, dict]:
    callback_url = cfg["pipelineInferenceAPIEndPoint"]["callbackUrl"]
    auth_name = cfg["pipelineInferenceAPIEndPoint"]["inferenceApiKey"]["name"]
    auth_value = cfg["pipelineInferenceAPIEndPoint"]["inferenceApiKey"]["value"]
    service_id = cfg["pipelineResponseConfig"][0]["config"][0]["serviceId"]

    body = {
        "pipelineTasks": [{
            "taskType": "asr",
            "config": {
                "language": {"sourceLanguage": src_lang},
                "serviceId": service_id,
                "audioFormat": "wav",
                "samplingRate": 16000,
            },
        }],
        "inputData": {"audio": [{"audioContent": audio_b64}]},
    }
    headers = {auth_name: auth_value, "Content-Type": "application/json"}

    r = requests.post(callback_url, headers=headers, json=body, timeout=120)
    r.raise_for_status()
    out = r.json()
    transcript = out["pipelineResponse"][0]["output"][0]["source"]
    return transcript, out


# ── Run ───────────────────────────────────────────────────────────────────────
per_file = []
for code, src_lang in SUPPORTED.items():
    matches = list(AUDIO_DIR.glob(f"{code}_*.wav"))
    if not matches:
        log.warning("No audio found for %s — skipping", code)
        continue
    wav_path = matches[0]

    audio, sr = sf.read(wav_path)
    audio_sec = len(audio) / sr

    with open(wav_path, "rb") as fh:
        audio_b64 = base64.b64encode(fh.read()).decode("ascii")

    try:
        cfg = fetch_pipeline_config(src_lang)
    except requests.RequestException as e:
        log.error("%s | pipeline config fetch failed: %s", code, e)
        continue

    t_start = time.perf_counter()
    try:
        transcript, raw = transcribe(cfg, audio_b64, src_lang)
    except requests.RequestException as e:
        log.error("%s | inference call failed: %s", code, e)
        continue
    latency = time.perf_counter() - t_start

    rtf = latency / audio_sec

    log.info(
        "%s | audio=%.2fs | latency=%.3fs | RTF=%.3f",
        code, audio_sec, latency, rtf,
    )
    log.info("  transcript: %s", transcript[:200])

    per_file.append({
        "language_code": code,
        "src_lang": src_lang,
        "file": wav_path.name,
        "audio_sec": round(audio_sec, 3),
        "latency_sec": round(latency, 4),
        "rtf": round(rtf, 4),
        "transcript": transcript,
    })


# ── Aggregate ─────────────────────────────────────────────────────────────────
if not per_file:
    log.error("No files processed.")
    sys.exit(1)

latencies = [r["latency_sec"] for r in per_file]
rtfs = [r["rtf"] for r in per_file]


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


summary = {
    "model": "bhashini/indicwhisper (ULCA pipeline)",
    "pipeline_id": PIPELINE_ID,
    "n_files": len(per_file),
    "languages": list(SUPPORTED.keys()),
    "latency_sec": {
        "mean": round(statistics.fmean(latencies), 4),
        "p50": round(pct(latencies, 50), 4),
        "p95": round(pct(latencies, 95), 4),
        "p99": round(pct(latencies, 99), 4),
        "min": round(min(latencies), 4),
        "max": round(max(latencies), 4),
    },
    "rtf": {
        "mean": round(statistics.fmean(rtfs), 4),
        "p50": round(pct(rtfs, 50), 4),
        "p95": round(pct(rtfs, 95), 4),
        "p99": round(pct(rtfs, 99), 4),
    },
}

(OUTPUT_DIR / "per_file_latency.json").write_text(json.dumps(per_file, indent=2, ensure_ascii=False))
(OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

log.info("=" * 60)
log.info("SUMMARY: %s", json.dumps(summary["latency_sec"], indent=2))
log.info("Results written to %s", OUTPUT_DIR)
