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
    python cosyvoice2_tts.py
    # Paths are pre-configured below. Override via CLI if needed.
"""

import os
import sys
import time
import json
import wave
import argparse
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# DEFAULT PATHS  — pre-configured for your machine
# ---------------------------------------------------------------------------
DEFAULT_INPUT_DIR  = r"D:\Intern\benchmarking for mulingual\input"
DEFAULT_OUTPUT_DIR = r"D:\Intern\benchmarking for mulingual\output\cosyvoice2"
DEFAULT_MODEL_DIR  = r"pretrained_models/CosyVoice2-0.5B"

# ---------------------------------------------------------------------------
# Language config
# ---------------------------------------------------------------------------
LANG_CONFIG = {
    "en": {
        "label":    "English",
        "spk":      "EN-Default",
        "instruct": "Speak clearly and naturally in English.",
    },
    "hi": {
        "label":    "Hindi",
        "spk":      "ZH-Default",
        "instruct": "हिंदी में स्पष्ट और स्वाभाविक रूप से बोलें।",
    },
    "es": {
        "label":    "Spanish",
        "spk":      "EN-Default",
        "instruct": "Habla con claridad y naturalidad en español.",
    },
    "ta": {
        "label":    "Tamil",
        "spk":      "ZH-Default",
        "instruct": "தமிழில் தெளிவாகவும் இயல்பாகவும் பேசுங்கள்.",
    },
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
    segment_id:           int
    text_preview:         str
    char_count:           int
    inference_sec:        float
    audio_duration_sec:   float
    rtf:                  float
    output_path:          str

@dataclass
class LangResult:
    lang:                 str
    label:                str
    total_chars:          int
    total_segments:       int
    total_inference_sec:  float
    total_audio_sec:      float
    mean_rtf:             float
    peak_inference_sec:   float
    segments:             list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_input_file(path: str, max_chars: int = 3000) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()[:max_chars]


def chunk_text(text: str, max_len: int = 200) -> list:
    import re
    sentences = re.split(r'(?<=[।.!?\n])\s+', text)
    chunks, buf = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(buf) + len(s) + 1 <= max_len:
            buf = (buf + " " + s).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return chunks


def get_wav_duration(path: str) -> float:
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def save_audio(audio_data, sample_rate: int, out_path: str):
    import numpy as np
    import soundfile as sf
    if hasattr(audio_data, "numpy"):
        audio_data = audio_data.numpy()
    audio_data = np.squeeze(audio_data)
    sf.write(out_path, audio_data, sample_rate)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_dir: str):
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
        print(f"[CosyVoice2] Loading model from: {model_dir}")
        model = CosyVoice2(model_dir, load_jit=False, load_trt=False)
        print("[CosyVoice2] Model loaded successfully.\n")
        return model
    except ImportError as e:
        print(f"[ERROR] Cannot import CosyVoice2: {e}")
        print("  → Run this script from inside the cloned CosyVoice repo.")
        print("  → pip install -r requirements.txt")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------
def run_inference_for_lang(model, lang, input_dir, output_dir) -> Optional[LangResult]:
    cfg = LANG_CONFIG[lang]
    input_path = os.path.join(input_dir, INPUT_FILES[lang])

    if not os.path.exists(input_path):
        print(f"[SKIP] File not found: {input_path}")
        return None

    text   = read_input_file(input_path)
    chunks = chunk_text(text)
    print(f"[{cfg['label']}] {len(chunks)} segments | {len(text)} chars")

    lang_out = os.path.join(output_dir, lang)
    os.makedirs(lang_out, exist_ok=True)

    seg_results, total_inf, total_audio = [], 0.0, 0.0

    for idx, chunk in enumerate(chunks):
        out_path = os.path.join(lang_out, f"seg_{idx:03d}.wav")
        print(f"  [{idx+1}/{len(chunks)}] {len(chunk)} chars ...", end="", flush=True)

        try:
            t0 = time.perf_counter()
            for audio_data in model.inference_instruct2(
                chunk, cfg["spk"], cfg["instruct"], stream=False
            ):
                save_audio(audio_data["tts_speech"], model.sample_rate, out_path)
                break
            inf_sec   = time.perf_counter() - t0
            audio_sec = get_wav_duration(out_path)
            rtf       = inf_sec / audio_sec if audio_sec > 0 else 0.0
            total_inf   += inf_sec
            total_audio += audio_sec

            seg_results.append(SegmentResult(
                segment_id=idx,
                text_preview=chunk[:60] + ("…" if len(chunk) > 60 else ""),
                char_count=len(chunk),
                inference_sec=round(inf_sec, 4),
                audio_duration_sec=round(audio_sec, 4),
                rtf=round(rtf, 4),
                output_path=out_path,
            ))
            print(f"  {inf_sec:.2f}s inf | {audio_sec:.2f}s audio | RTF {rtf:.3f}")
        except Exception as e:
            print(f"  FAILED: {e}")

    if not seg_results:
        return None

    mean_rtf = sum(s.rtf for s in seg_results) / len(seg_results)
    return LangResult(
        lang=lang, label=cfg["label"],
        total_chars=len(text), total_segments=len(seg_results),
        total_inference_sec=round(total_inf, 4),
        total_audio_sec=round(total_audio, 4),
        mean_rtf=round(mean_rtf, 4),
        peak_inference_sec=round(max(s.inference_sec for s in seg_results), 4),
        segments=[asdict(s) for s in seg_results],
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def print_summary(results):
    print("\n" + "=" * 65)
    print("  CosyVoice 2 — Benchmark Summary")
    print("=" * 65)
    print(f"{'Lang':<10} {'Segs':>5} {'Chars':>7} {'Inf(s)':>8} {'Audio(s)':>9} {'RTF':>7}")
    print("-" * 65)
    for r in results:
        print(f"{r.label:<10} {r.total_segments:>5} {r.total_chars:>7} "
              f"{r.total_inference_sec:>8.2f} {r.total_audio_sec:>9.2f} {r.mean_rtf:>7.3f}")
    print("=" * 65)
    print("RTF < 1.0 = faster than real-time  |  lower is better")


def save_report(results, output_dir):
    report = {
        "model": "CosyVoice2-0.5B",
        "license": "Apache 2.0",
        "languages_tested": [r.lang for r in results],
        "results": [asdict(r) for r in results],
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
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 65)
    print("  CosyVoice 2 — Multilingual TTS Inference + Benchmark")
    print(f"  Input  : {args.input_dir}")
    print(f"  Output : {args.output_dir}")
    print(f"  Langs  : {args.langs}")
    print("=" * 65 + "\n")

    model = load_model(args.model_dir)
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
