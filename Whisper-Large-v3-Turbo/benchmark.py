"""
Whisper-Large-v3-Turbo STT Benchmark (GPU-only) — TTFB edition
──────────────────────────────────────────────────────────────
Model:   openai/whisper-large-v3-turbo (HuggingFace)  — 809M params.
Input:   ../Faster-Whisper/audio_samples/*.wav  (truncated to first 30s)
Metric:  TTFB (time-to-first-token) per language — wall-clock from
         model.generate() entry to first decoder token emission via streamer.
         N iterations per language -> P50, P95.

Outputs to ./outputs/
  ├── <code>_<lang>_stt_output.txt   per-language transcript + TTFB stats
  ├── benchmark_summary.txt          table matching the requested layout
  ├── per_file_latency.json          raw per-iteration data
  ├── summary.json                   aggregate
  └── run.log
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path

# Run fully offline — never reach out to HF hub, never look for a token.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)

import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.generation.streamers import BaseStreamer

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR = Path(__file__).parent / "model"
if not MODEL_DIR.exists() or not any(MODEL_DIR.iterdir()):
    raise SystemExit(f"[FATAL] {MODEL_DIR} is empty. Run `python download_model.py` first.")
MODEL_ID = str(MODEL_DIR)
AUDIO_DIR = Path(__file__).parent.parent / "Faster-Whisper" / "audio_samples"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

N_ITERS = 5                  # iterations per language to compute P50 / P95
MAX_AUDIO_SEC = 30           # truncate to 30s so single-shot generate (no chunking)

# Whisper-turbo supports 99 languages. Our test set covers 12.
SUPPORTED = {
    "bn": ("bengali",  "Bengali"),
    "de": ("german",   "German"),
    "en": ("english",  "English"),
    "es": ("spanish",  "Spanish"),
    "fr": ("french",   "French"),
    "hi": ("hindi",    "Hindi"),
    "ja": ("japanese", "Japanese"),
    "kn": ("kannada",  "Kannada"),
    "ko": ("korean",   "Korean"),
    "ml": ("malayalam","Malayalam"),
    "ta": ("tamil",    "Tamil"),
    "te": ("telugu",   "Telugu"),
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
log = logging.getLogger("whisper-turbo")


# ── GPU guard ─────────────────────────────────────────────────────────────────
if not torch.cuda.is_available():
    raise SystemExit("[FATAL] CUDA GPU not detected. This benchmark is GPU-only.")
DEVICE = "cuda:0"
DTYPE = torch.float16
log.info("Using device: %s | dtype: %s", torch.cuda.get_device_name(0), DTYPE)


# ── Load model ────────────────────────────────────────────────────────────────
log.info("Loading %s ...", MODEL_ID)
t0 = time.time()
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, low_cpu_mem_usage=True, use_safetensors=True,
    local_files_only=True,
).to(DEVICE)
model.eval()
processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
log.info("Model loaded in %.1fs", time.time() - t0)


# ── TTFB streamer ─────────────────────────────────────────────────────────────
class TTFBStreamer(BaseStreamer):
    """Captures wall-clock from .reset() to the first .put() call."""
    def __init__(self):
        self.first_token_time: float | None = None
        self._start: float | None = None

    def reset(self) -> None:
        self.first_token_time = None
        torch.cuda.synchronize()
        self._start = time.perf_counter()

    def put(self, value) -> None:
        if self.first_token_time is None and self._start is not None:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter() - self._start

    def end(self) -> None:
        pass


ttfb_streamer = TTFBStreamer()


def run_once(input_features: torch.Tensor, lang_name: str) -> tuple[float, float, str]:
    """One inference call. Returns (ttfb_sec, total_sec, transcript)."""
    ttfb_streamer.reset()
    with torch.inference_mode():
        ids = model.generate(
            input_features,
            streamer=ttfb_streamer,
            language=lang_name,
            task="transcribe",
            max_new_tokens=440,
            return_timestamps=False,
        )
    torch.cuda.synchronize()
    total = time.perf_counter() - ttfb_streamer._start
    transcript = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return ttfb_streamer.first_token_time or total, total, transcript


# ── Warm-up (turbo is sensitive to first-run JIT/CUDA graphs) ────────────────
log.info("Warming up GPU...")
warm_audio, _ = sf.read(next(AUDIO_DIR.glob("en_*.wav")))
warm_audio = warm_audio[: 16000 * MAX_AUDIO_SEC]
warm_feats = processor(warm_audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE, dtype=DTYPE)
_ = run_once(warm_feats, "english")


# ── Run ───────────────────────────────────────────────────────────────────────
per_lang_results = []
all_raw_iters = []

for code, (lang_lower, lang_pretty) in SUPPORTED.items():
    matches = list(AUDIO_DIR.glob(f"{code}_*.wav"))
    if not matches:
        log.warning("No audio found for %s — skipping", code)
        continue
    wav_path = matches[0]

    audio, sr = sf.read(wav_path)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    full_sec = len(audio) / sr
    audio = audio[: sr * MAX_AUDIO_SEC]
    used_sec = len(audio) / sr

    feats = processor(audio, sampling_rate=sr, return_tensors="pt").input_features.to(DEVICE, dtype=DTYPE)

    ttfbs, totals, transcripts = [], [], []
    for i in range(N_ITERS):
        ttfb, total, transcript = run_once(feats, lang_lower)
        ttfbs.append(ttfb)
        totals.append(total)
        transcripts.append(transcript)
        all_raw_iters.append({
            "language_code": code, "iter": i,
            "ttfb_sec": round(ttfb, 4),
            "total_sec": round(total, 4),
        })

    def pct(values: list[float], p: float) -> float:
        s = sorted(values)
        k = (len(s) - 1) * (p / 100)
        f, c = int(k), min(int(k) + 1, len(s) - 1)
        return s[f] + (s[c] - s[f]) * (k - f)

    ttfb_p50, ttfb_p95 = pct(ttfbs, 50), pct(ttfbs, 95)
    total_p50, total_p95 = pct(totals, 50), pct(totals, 95)

    log.info(
        "%s  %-12s  TTFB p50=%.3f  p95=%.3f  |  total p50=%.3f",
        code, lang_pretty, ttfb_p50, ttfb_p95, total_p50,
    )

    per_lang_results.append({
        "code": code,
        "name": lang_pretty,
        "file": wav_path.name,
        "audio_full_sec": round(full_sec, 3),
        "audio_used_sec": round(used_sec, 3),
        "n_iters": N_ITERS,
        "ttfb_p50": round(ttfb_p50, 4),
        "ttfb_p95": round(ttfb_p95, 4),
        "total_p50": round(total_p50, 4),
        "total_p95": round(total_p95, 4),
        "transcript_sample": transcripts[0],
    })

    # Per-language .txt
    txt_path = OUTPUT_DIR / f"{code}_{lang_lower}_stt_output.txt"
    txt_path.write_text(
        "=" * 65 + "\n"
        f"  WHISPER-LARGE-V3-TURBO STT OUTPUT  —  {lang_pretty} [{code.upper()}]\n"
        f"  Model  : openai/whisper-large-v3-turbo (fp16 / GPU)\n"
        f"  Audio  : {wav_path.name}  (used {used_sec:.2f}s of {full_sec:.2f}s)\n"
        + "=" * 65 + "\n\n"
        f"[ ASR Transcript (iter 1 of {N_ITERS}) ]\n"
        + "-" * 65 + "\n"
        f"{transcripts[0]}\n\n"
        f"[ TTFB metrics across {N_ITERS} iterations ]\n"
        + "-" * 65 + "\n"
        f"  TTFB p50      : {ttfb_p50:.4f} s\n"
        f"  TTFB p95      : {ttfb_p95:.4f} s\n"
        f"  TTFB raw      : {['%.4f' % v for v in ttfbs]}\n"
        f"  Total p50     : {total_p50:.4f} s\n"
        f"  Total p95     : {total_p95:.4f} s\n",
        encoding="utf-8",
    )


# ── Aggregate ─────────────────────────────────────────────────────────────────
if not per_lang_results:
    log.error("No files processed.")
    sys.exit(1)

# benchmark_summary.txt — matches the requested table layout
header = f"  SUMMARY  ({DEVICE}, dtype=torch.float16)"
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
        "model": MODEL_ID,
        "device": torch.cuda.get_device_name(0),
        "n_iters_per_lang": N_ITERS,
        "max_audio_sec": MAX_AUDIO_SEC,
        "languages": per_lang_results,
        "raw_iterations": all_raw_iters,
    }, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

log.info("\n%s", table)
log.info("Results written to %s", OUTPUT_DIR)
