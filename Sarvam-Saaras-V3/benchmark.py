"""
Sarvam Saaras V3 STT Benchmark (API) — TTFB edition
───────────────────────────────────────────────────
Model:    saaras:v3 (Sarvam closed STT API, code-mix flagship).
Endpoint: POST https://api.sarvam.ai/speech-to-text
Auth:     header `api-subscription-key: <SARVAM_API_KEY>` (read from .env)

Required form fields for saaras:v3:
  file           : WAV (≤ 30 s for synchronous endpoint, 16 kHz mono recommended)
  model          : "saaras:v3"
  mode           : "transcribe" | "translate" | "verbatim" | "translit" | "codemix"
  language_code  : BCP-47 ("hi-IN", "ta-IN", …) or "unknown" for auto-detect

Input:   ../Faster-Whisper/audio_samples/*.wav (truncated to first 30s in memory)
Metric:  Latency = TTFB for API (request → full JSON response, no streaming).
         N iterations per language → P50 / P95.

NOTE on "GPU only": this is a hosted API — inference runs on Sarvam's GPUs,
not the local machine. There is no CUDA dependency to enforce client-side.

Outputs to ./outputs/
  ├── <code>_<lang>_stt_output.txt
  ├── benchmark_summary.txt
  ├── per_file_latency.json
  ├── summary.json
  └── run.log
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from dotenv import load_dotenv

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()
API_KEY = os.getenv("SARVAM_API_KEY")
ENDPOINT = "https://api.sarvam.ai/speech-to-text"
MODEL = "saaras:v3"
MODE = "transcribe"           # transcribe in source language; use "translate" -> English
AUDIO_DIR = Path(__file__).parent.parent / "Faster-Whisper" / "audio_samples"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

N_ITERS = 5                   # iterations per language for P50 / P95
MAX_AUDIO_SEC = 30            # Sarvam sync endpoint limit
TARGET_SR = 16000

# Sarvam Saaras V3 -> BCP-47 codes.
# Run only languages we have audio for; missing langs are skipped at run time.
SUPPORTED = {
    "en": ("English",   "en-IN"),
    "hi": ("Hindi",     "hi-IN"),
    "ta": ("Tamil",     "ta-IN"),
    "bn": ("Bengali",   "bn-IN"),
    "te": ("Telugu",    "te-IN"),
    "mr": ("Marathi",   "mr-IN"),
    "kn": ("Kannada",   "kn-IN"),
    "ml": ("Malayalam", "ml-IN"),
    "gu": ("Gujarati",  "gu-IN"),
    "pa": ("Punjabi",   "pa-IN"),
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
log = logging.getLogger("sarvam-saaras-v3")


if not API_KEY:
    log.error("SARVAM_API_KEY not set. Add it to .env or export it.")
    log.error("Get a key from https://dashboard.sarvam.ai/")
    sys.exit(1)


def prepare_audio(wav_path: Path) -> tuple[bytes, float, float]:
    """Read WAV, resample to 16 kHz mono, truncate to MAX_AUDIO_SEC.
    Returns (wav_bytes, used_sec, full_sec)."""
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    full_sec = len(audio) / sr
    if sr != TARGET_SR:
        import librosa
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    audio = audio[: TARGET_SR * MAX_AUDIO_SEC]
    used_sec = len(audio) / TARGET_SR
    buf = io.BytesIO()
    sf.write(buf, audio, TARGET_SR, subtype="PCM_16", format="WAV")
    return buf.getvalue(), used_sec, full_sec


def call_sarvam(wav_bytes: bytes, bcp: str) -> tuple[float, dict]:
    """One API call. Returns (latency_sec, response_json)."""
    files = {"file": ("audio.wav", io.BytesIO(wav_bytes), "audio/wav")}
    data = {"model": MODEL, "mode": MODE, "language_code": bcp}
    headers = {"api-subscription-key": API_KEY}

    t_start = time.perf_counter()
    resp = requests.post(ENDPOINT, headers=headers, files=files, data=data, timeout=120)
    latency = time.perf_counter() - t_start

    if not resp.ok:
        # Surface the actual server message so the user knows why
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text[:500]}
        raise RuntimeError(f"HTTP {resp.status_code}: {body}")

    return latency, resp.json()


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


# ── Run ───────────────────────────────────────────────────────────────────────
per_lang_results = []
all_raw_iters = []

for code, (lang_pretty, bcp) in SUPPORTED.items():
    matches = list(AUDIO_DIR.glob(f"{code}_*.wav"))
    if not matches:
        log.warning("No audio found for %s (%s) — skipping", code, lang_pretty)
        continue
    wav_path = matches[0]

    try:
        wav_bytes, used_sec, full_sec = prepare_audio(wav_path)
    except Exception as e:
        log.error("%s | audio prep failed: %s", code, e)
        continue

    latencies, transcripts = [], []
    for i in range(N_ITERS):
        try:
            latency, body = call_sarvam(wav_bytes, bcp)
        except Exception as e:
            log.error("%s | iter %d | API call failed: %s", code, i, e)
            break
        latencies.append(latency)
        transcripts.append(body.get("transcript", ""))
        all_raw_iters.append({
            "language_code": code, "iter": i,
            "latency_sec": round(latency, 4),
            "transcript": transcripts[-1],
        })

    if not latencies:
        continue

    p50, p95 = pct(latencies, 50), pct(latencies, 95)

    log.info(
        "%s  %-12s  TTFB p50=%.3f  p95=%.3f  (n=%d)",
        code, lang_pretty, p50, p95, len(latencies),
    )

    per_lang_results.append({
        "code": code,
        "name": lang_pretty,
        "bcp47": bcp,
        "file": wav_path.name,
        "audio_full_sec": round(full_sec, 3),
        "audio_used_sec": round(used_sec, 3),
        "n_iters": len(latencies),
        "ttfb_p50": round(p50, 4),
        "ttfb_p95": round(p95, 4),
        "transcript_sample": transcripts[0],
    })

    txt_path = OUTPUT_DIR / f"{code}_{lang_pretty.lower()}_stt_output.txt"
    txt_path.write_text(
        "=" * 65 + "\n"
        f"  SARVAM SAARAS V3 STT OUTPUT  —  {lang_pretty} [{code.upper()}]\n"
        f"  Model  : {MODEL}  (mode={MODE}, language_code={bcp})\n"
        f"  Audio  : {wav_path.name}  (used {used_sec:.2f}s of {full_sec:.2f}s)\n"
        + "=" * 65 + "\n\n"
        f"[ ASR Transcript (iter 1 of {len(latencies)}) ]\n"
        + "-" * 65 + "\n"
        f"{transcripts[0]}\n\n"
        f"[ Latency metrics across {len(latencies)} iterations ]\n"
        + "-" * 65 + "\n"
        f"  TTFB p50      : {p50:.4f} s\n"
        f"  TTFB p95      : {p95:.4f} s\n"
        f"  Latency raw   : {['%.4f' % v for v in latencies]}\n",
        encoding="utf-8",
    )


# ── Aggregate ─────────────────────────────────────────────────────────────────
if not per_lang_results:
    log.error("No files processed.")
    sys.exit(1)

header = f"  SUMMARY  (sarvam-saaras-v3 API, mode={MODE})"
lines = [
    "=" * 50,
    header,
    "=" * 50,
    "",
    f"  {'Lang':<6}{'Name':<14}{'TTFB p50':>10}{'TTFB p95':>10}",
    "  " + "-" * 40,
]
for r in per_lang_results:
    lines.append(
        f"  {r['code']:<6}{r['name']:<14}{r['ttfb_p50']:>10.3f}{r['ttfb_p95']:>10.3f}"
    )
lines += ["  " + "-" * 40, ""]
table = "\n".join(lines)

(OUTPUT_DIR / "benchmark_summary.txt").write_text(table, encoding="utf-8")
(OUTPUT_DIR / "per_file_latency.json").write_text(
    json.dumps(per_lang_results, indent=2, ensure_ascii=False), encoding="utf-8"
)
(OUTPUT_DIR / "summary.json").write_text(
    json.dumps({
        "model": MODEL,
        "endpoint": ENDPOINT,
        "mode": MODE,
        "n_iters_per_lang": N_ITERS,
        "max_audio_sec": MAX_AUDIO_SEC,
        "languages": per_lang_results,
        "raw_iterations": all_raw_iters,
    }, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

log.info("\n%s", table)
log.info("Results written to %s", OUTPUT_DIR)
