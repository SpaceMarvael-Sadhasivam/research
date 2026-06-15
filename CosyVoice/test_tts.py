"""
CosyVoice 2 — Multilingual TTS Inference + Benchmark
Supports: Tamil (ta), English (en), Hindi (hi), Spanish (es)
License: Apache 2.0
Repo   : https://github.com/FunAudioLLM/CosyVoice

Setup:
    git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
    cd CosyVoice
    pip install -r requirements.txt
    # Run this script from inside the CosyVoice repo directory

Run:
    python test_tts.py

FIX NOTES:
    inference_instruct2(text, spk, instruct_audio_path) — instruct arg is an
    AUDIO FILE PATH, not a text string. Using it with a text string caused:
        "Error opening 'Speak clearly...': System error."

    Correct approach:
        - inference_sft(text, spk)        → built-in speaker, no reference audio needed
        - inference_instruct2(text, spk, wav_path) → only if you have a ref WAV
    This script uses inference_sft by default (works out-of-the-box).
"""

import os
import sys
import time
import json
import wave
import argparse
import numpy as np
import soundfile as sf
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# DEFAULT PATHS
# ---------------------------------------------------------------------------
DEFAULT_INPUT_DIR  = r"D:\Intern\benchmarking for mulingual\input"
DEFAULT_OUTPUT_DIR = r"D:\Intern\benchmarking for mulingual\output\cosyvoice2"
DEFAULT_MODEL_DIR  = "iic/CosyVoice2-0.5B"

# ---------------------------------------------------------------------------
# Chunking config
# ---------------------------------------------------------------------------
CHUNK_MAX_LEN = 200   # characters per TTS call
SILENCE_MS    = 150   # ms of silence between chunks in merged WAV

# ---------------------------------------------------------------------------
# Language config
# CosyVoice2 built-in SFT speakers:
#   English  → "EN-Default" / "EN-Feminine" / "EN-Masculine"
#   Chinese  → "ZH-Default" / etc.
# For non-English (Hindi, Tamil, Spanish) CosyVoice2 uses its multilingual
# capability via the same SFT call — just pass the text in that language
# with any available speaker tag.
# ---------------------------------------------------------------------------
LANG_CONFIG = {
    "en": {"label": "English", "spk": "EN-Default"},
    "hi": {"label": "Hindi",   "spk": "ZH-Default"},   # multilingual fallback
    "es": {"label": "Spanish", "spk": "EN-Default"},
    "ta": {"label": "Tamil",   "spk": "ZH-Default"},
}

INPUT_FILES = {
    "en": "Communication_clarifiaction_Notes_optimized_en.txt",
    "es": "Communication_clarifiaction_Notes_optimized_es.txt",
    "hi": "Communication_clarifiaction_Notes_optimized_hi.txt",
    "ta": "Communication_clarifiaction_Notes_optimized_ta.txt",
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class SegmentResult:
    segment_id:         int
    text_preview:       str
    char_count:         int
    inference_sec:      float
    audio_duration_sec: float
    rtf:                float
    output_path:        str

@dataclass
class LangResult:
    lang:                str
    label:               str
    total_chars:         int
    total_segments:      int
    total_inference_sec: float
    total_audio_sec:     float
    mean_rtf:            float
    peak_inference_sec:  float
    merged_audio_path:   str
    segments:            list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def read_full_file(path: str) -> str:
    """Read ENTIRE file — no character cap."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def chunk_text(text: str, max_len: int = CHUNK_MAX_LEN) -> list:
    """
    Split on sentence boundaries (Tamil ், Hindi ।, Latin . ! ?).
    Falls back to word-boundary splits for long sentences.
    Guarantees every chunk is <= max_len characters.
    """
    import re

    sentences = re.split(r'(?<=[।.!?\n])\s+', text)

    def word_split(sentence: str) -> list:
        if len(sentence) <= max_len:
            return [sentence]
        parts, buf = [], ""
        for word in sentence.split():
            if len(buf) + len(word) + 1 <= max_len:
                buf = (buf + " " + word).strip()
            else:
                if buf:
                    parts.append(buf)
                if len(word) > max_len:
                    for i in range(0, len(word), max_len):
                        parts.append(word[i:i + max_len])
                    buf = ""
                else:
                    buf = word
        if buf:
            parts.append(buf)
        return parts

    chunks, buf = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        for sub in word_split(s):
            sub = sub.strip()
            if not sub:
                continue
            if len(buf) + len(sub) + 1 <= max_len:
                buf = (buf + " " + sub).strip()
            else:
                if buf:
                    chunks.append(buf)
                buf = sub
    if buf:
        chunks.append(buf)
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def tensor_to_numpy(t) -> np.ndarray:
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    if hasattr(t, "numpy"):
        t = t.numpy()
    return np.squeeze(t).astype(np.float32)


def save_wav(audio: np.ndarray, sample_rate: int, path: str):
    sf.write(path, audio, sample_rate)


def merge_chunks(chunks: list, sample_rate: int, silence_ms: int) -> np.ndarray:
    silence = np.zeros(int(sample_rate * silence_ms / 1000), dtype=np.float32)
    parts = []
    for i, c in enumerate(chunks):
        parts.append(c)
        if i < len(chunks) - 1:
            parts.append(silence)
    return np.concatenate(parts, axis=0)


def get_wav_duration(path: str) -> float:
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_dir: str):
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
    except ImportError as e:
        print(f"[ERROR] Cannot import CosyVoice2: {e}")
        print("  → Make sure you are running from inside the CosyVoice repo.")
        print("  → pip install -r requirements.txt")
        sys.exit(1)

    print(f"[CosyVoice2] Loading model: {model_dir}")
    model = CosyVoice2(model_dir, load_jit=False, load_trt=False)
    print("[CosyVoice2] Model loaded.\n")
    return model


# ---------------------------------------------------------------------------
# Single chunk inference  — uses inference_sft (correct API)
# ---------------------------------------------------------------------------
def synthesize_chunk(model, text: str, spk: str) -> np.ndarray:
    """
    Call inference_sft(tts_text, spk_id) — the correct zero-reference method.
    Returns a numpy float32 array.

    inference_sft API:
        model.inference_sft(tts_text: str, spk_id: str, stream: bool)
        → generator of dicts {"tts_speech": tensor}
    """
    audio_parts = []
    for result in model.inference_sft(text, spk, stream=False):
        audio_parts.append(tensor_to_numpy(result["tts_speech"]))
    if not audio_parts:
        raise RuntimeError("inference_sft returned no audio.")
    return np.concatenate(audio_parts, axis=0)


# ---------------------------------------------------------------------------
# Core inference — processes ENTIRE file, outputs per-segment + merged WAV
# ---------------------------------------------------------------------------
def run_inference_for_lang(
    model,
    lang: str,
    input_dir: str,
    output_dir: str,
) -> Optional[LangResult]:

    cfg        = LANG_CONFIG[lang]
    input_path = os.path.join(input_dir, INPUT_FILES[lang])

    if not os.path.exists(input_path):
        print(f"[SKIP] File not found: {input_path}")
        return None

    text   = read_full_file(input_path)
    chunks = chunk_text(text)
    total  = len(chunks)

    print(f"\n{'='*65}")
    print(f"  [{cfg['label']}]  {len(text)} chars  |  {total} chunks  |  spk={cfg['spk']}")
    print(f"{'='*65}")

    lang_out = os.path.join(output_dir, lang)
    os.makedirs(lang_out, exist_ok=True)

    merged_path  = os.path.join(lang_out, f"{lang}_full.wav")
    seg_results  = []
    audio_chunks = []
    total_inf    = 0.0
    total_audio  = 0.0
    failed       = 0

    for idx, chunk in enumerate(chunks):
        seg_path = os.path.join(lang_out, f"seg_{idx:03d}.wav")
        pct      = (idx + 1) / total * 100
        print(f"  [{idx+1:>3}/{total}  {pct:4.0f}%]  {len(chunk):>3} chars  "
              f"'{chunk[:50]}{'…' if len(chunk)>50 else ''}' ...",
              end="", flush=True)

        try:
            t0       = time.perf_counter()
            audio_np = synthesize_chunk(model, chunk, cfg["spk"])
            inf_sec  = time.perf_counter() - t0

            if audio_np.size == 0:
                print("  [empty — skipped]")
                failed += 1
                continue

            save_wav(audio_np, model.sample_rate, seg_path)
            audio_sec = len(audio_np) / model.sample_rate
            rtf       = inf_sec / audio_sec if audio_sec > 0 else 0.0

            total_inf   += inf_sec
            total_audio += audio_sec
            audio_chunks.append(audio_np)

            seg_results.append(SegmentResult(
                segment_id=idx,
                text_preview=chunk[:60] + ("…" if len(chunk) > 60 else ""),
                char_count=len(chunk),
                inference_sec=round(inf_sec, 4),
                audio_duration_sec=round(audio_sec, 4),
                rtf=round(rtf, 4),
                output_path=seg_path,
            ))
            print(f"  {inf_sec:.1f}s → {audio_sec:.1f}s  RTF {rtf:.3f}")

        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1

    if not audio_chunks:
        print(f"[ERROR] All {total} chunks failed for [{cfg['label']}].")
        return None

    # ── Merge all segments into one final WAV ───────────────────────────────
    print(f"\n  Merging {len(audio_chunks)} chunks → {merged_path} ...")
    merged = merge_chunks(audio_chunks, model.sample_rate, SILENCE_MS)
    save_wav(merged, model.sample_rate, merged_path)
    merged_dur = len(merged) / model.sample_rate

    mean_rtf = sum(s.rtf for s in seg_results) / len(seg_results)
    print(f"  Merged WAV: {merged_dur:.1f}s  |  "
          f"{len(seg_results)}/{total} OK  |  {failed} failed  |  mean RTF {mean_rtf:.3f}")

    return LangResult(
        lang=lang,
        label=cfg["label"],
        total_chars=len(text),
        total_segments=len(seg_results),
        total_inference_sec=round(total_inf, 4),
        total_audio_sec=round(merged_dur, 4),
        mean_rtf=round(mean_rtf, 4),
        peak_inference_sec=round(max(s.inference_sec for s in seg_results), 4),
        merged_audio_path=merged_path,
        segments=[asdict(s) for s in seg_results],
    )


# ---------------------------------------------------------------------------
# Summary + Report
# ---------------------------------------------------------------------------
def print_summary(results):
    print("\n" + "=" * 70)
    print("  CosyVoice 2 — Benchmark Summary  (full file per language)")
    print("=" * 70)
    print(f"{'Lang':<10} {'Chunks':>6} {'Chars':>7} {'Inf(s)':>8} {'Audio(s)':>9} {'RTF':>7}")
    print("-" * 70)
    for r in results:
        print(f"{r.label:<10} {r.total_segments:>6} {r.total_chars:>7} "
              f"{r.total_inference_sec:>8.2f} {r.total_audio_sec:>9.2f} {r.mean_rtf:>7.3f}")
    print("=" * 70)
    print("RTF < 1.0 = faster than real-time  |  lower is better\n")
    print("Output files:")
    for r in results:
        print(f"  [{r.label}]  {r.merged_audio_path}")


def save_report(results, output_dir):
    report = {
        "model":            "CosyVoice2-0.5B",
        "license":          "Apache 2.0",
        "inference_method": "inference_sft",
        "chunk_max_len":    CHUNK_MAX_LEN,
        "silence_ms":       SILENCE_MS,
        "languages_tested": [r.lang for r in results],
        "results":          [asdict(r) for r in results],
    }
    path = os.path.join(output_dir, "cosyvoice2_benchmark_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[Report] → {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="CosyVoice 2 multilingual TTS benchmark")
    p.add_argument("--langs",      nargs="+", default=["en", "hi", "es", "ta"])
    p.add_argument("--input_dir",  default=DEFAULT_INPUT_DIR)
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model_dir",  default=DEFAULT_MODEL_DIR)
    p.add_argument("--chunk_len",  type=int, default=CHUNK_MAX_LEN,
                   help=f"Max chars per TTS chunk (default: {CHUNK_MAX_LEN})")
    p.add_argument("--silence_ms", type=int, default=SILENCE_MS,
                   help=f"Silence between chunks in ms (default: {SILENCE_MS})")
    return p.parse_args()


def main():
    args = parse_args()
    global CHUNK_MAX_LEN, SILENCE_MS
    CHUNK_MAX_LEN = args.chunk_len
    SILENCE_MS    = args.silence_ms

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 65)
    print("  CosyVoice 2 — Full-File Multilingual TTS + Benchmark")
    print(f"  Input     : {args.input_dir}")
    print(f"  Output    : {args.output_dir}")
    print(f"  Languages : {args.langs}")
    print(f"  Chunk len : {CHUNK_MAX_LEN} chars")
    print(f"  Silence   : {SILENCE_MS} ms")
    print("=" * 65)

    model   = load_model(args.model_dir)
    results = []

    for lang in args.langs:
        if lang not in LANG_CONFIG:
            print(f"[WARN] Unknown lang '{lang}', skipping.")
            continue
        result = run_inference_for_lang(model, lang, args.input_dir, args.output_dir)
        if result:
            results.append(result)

    if results:
        print_summary(results)
        save_report(results, args.output_dir)
    else:
        print("[ERROR] No results. Check input files and model path.")


if __name__ == "__main__":
    main()