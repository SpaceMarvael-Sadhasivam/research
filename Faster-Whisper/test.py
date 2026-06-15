"""
Script 2 — Faster-Whisper Benchmark  (12 languages)
─────────────────────────────────────────────────────────────────
For every WAV in audio_samples/ it runs:
  • ASR        : native language transcription
  • Translation: → English

Metrics per file: RTF, WER, CER, P50/P95/P99 latency percentiles

Outputs saved to  faster_whisper_outputs/
    ├── <lang>_stt_output.txt   ← per-language transcript + metrics
    └── benchmark_summary.txt   ← all-language comparison table
"""

import os, sys, time, warnings, glob
warnings.filterwarnings("ignore")

# ── Install deps ──────────────────────────────────────────────────────────────
def pip(pkg):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

print("📦 Verifying packages...")
for p in ["faster-whisper", "numpy", "soundfile", "jiwer", "tqdm", "scipy"]:
    pip(p)

import numpy as np
import soundfile as sf
from jiwer import wer, cer
from tqdm import tqdm
from faster_whisper import WhisperModel

# ── Config ────────────────────────────────────────────────────────────────────
AUDIO_DIR    = "audio_samples"
OUTPUT_DIR   = "faster_whisper_outputs"
MODEL_SIZE   = "large-v3"    # change to "medium" if low RAM
COMPUTE_TYPE = "int8"        # int8 = fastest CPU; float16 for GPU
DEVICE       = "cpu"         # "cuda" if GPU available
CHUNK_SEC    = 10

LANG_NAMES = {
    "en": "English",   "hi": "Hindi",   "ta": "Tamil",
    "te": "Telugu",    "kn": "Kannada", "ml": "Malayalam",
    "bn": "Bengali",   "fr": "French",  "de": "German",
    "es": "Spanish",   "ko": "Korean",  "ja": "Japanese",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load model once ───────────────────────────────────────────────────────────
print(f"\n🤖 Loading faster-whisper/{MODEL_SIZE}  [{DEVICE.upper()} / {COMPUTE_TYPE}]")
print("   (First run downloads ~3 GB — subsequent runs load from cache)")
t0 = time.time()
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print(f"   Loaded in {time.time()-t0:.1f}s\n")

# ── Helper: transcribe numpy array ───────────────────────────────────────────
def transcribe(audio_np: np.ndarray, lang_code: str,
               task: str = "transcribe") -> tuple[str, float]:
    t_start = time.time()
    segments, _ = model.transcribe(
        audio_np,
        language=lang_code,
        task=task,
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
    )
    parts = [seg.text.strip() for seg in segments]
    elapsed = time.time() - t_start
    return " ".join(parts), elapsed

# ── Percentile helper ─────────────────────────────────────────────────────────
def pct(arr):
    a = np.array(arr)
    return dict(
        mean=float(np.mean(a)),  std=float(np.std(a)),
        p50 =float(np.percentile(a, 50)),
        p95 =float(np.percentile(a, 95)),
        p99 =float(np.percentile(a, 99)),
        min =float(np.min(a)),   max=float(np.max(a)),
    )

def rtf(lat_sec, dur=CHUNK_SEC):
    return lat_sec / dur

# ── Process one audio file ────────────────────────────────────────────────────
def benchmark_file(wav_path: str, lang_code: str, lang_name: str) -> dict:
    print(f"\n{'='*60}")
    print(f"  [{lang_code.upper()}] {lang_name}  —  {os.path.basename(wav_path)}")
    print(f"{'='*60}")

    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(16000, sr)
        audio = resample_poly(audio, 16000//g, sr//g).astype(np.float32)
        sr = 16000
    duration = len(audio) / sr
    print(f"  Duration: {duration:.2f}s  |  Samples: {len(audio):,}")

    # Full-audio ASR
    print("\n  [ASR] Transcribing (native language)...")
    asr_text, asr_time = transcribe(audio, lang_code, "transcribe")
    asr_rtf_full = asr_time / duration
    print(f"  Transcript : {asr_text[:200]}{'…' if len(asr_text)>200 else ''}")
    print(f"  Time: {asr_time:.3f}s  RTF: {asr_rtf_full:.4f}")

    # Full-audio translation → English
    print("\n  [S2TT] Translating → English...")
    eng_text, eng_time = transcribe(audio, lang_code, "translate")
    eng_rtf_full = eng_time / duration
    print(f"  Translation: {eng_text[:200]}{'…' if len(eng_text)>200 else ''}")
    print(f"  Time: {eng_time:.3f}s  RTF: {eng_rtf_full:.4f}")

    # Chunked latency
    chunk_len = CHUNK_SEC * sr
    chunks = [
        audio[i : i+chunk_len]
        for i in range(0, len(audio), chunk_len)
        if len(audio[i : i+chunk_len]) > sr
    ]
    asr_lats, eng_lats = [], []
    asr_chunk_texts, eng_chunk_texts = [], []

    print(f"\n  Benchmarking {len(chunks)} chunks ({CHUNK_SEC}s each)...")
    for chunk in tqdm(chunks, desc=f"  [{lang_code}] chunks", leave=False):
        t_a, l_a = transcribe(chunk, lang_code, "transcribe")
        t_e, l_e = transcribe(chunk, lang_code, "translate")
        asr_lats.append(l_a);  asr_chunk_texts.append(t_a)
        eng_lats.append(l_e);  eng_chunk_texts.append(t_e)

    ap = pct(asr_lats)
    ep = pct(eng_lats)

    # WER / CER self-consistency
    ref_t, _ = transcribe(chunks[0], lang_code, "transcribe")
    hyp_t, _ = transcribe(chunks[0], lang_code, "transcribe")
    wer_s = wer(ref_t, hyp_t) if ref_t and hyp_t else 0.0
    cer_s = cer(ref_t, hyp_t) if ref_t and hyp_t else 0.0
    print(f"  WER: {wer_s:.4f}  CER: {cer_s:.4f}")

    # ── Save per-language stt_output.txt ─────────────────────────────────────
    out_txt = os.path.join(OUTPUT_DIR, f"{lang_code}_{lang_name.lower()}_stt_output.txt")
    W = 32
    with open(out_txt, "w", encoding="utf-8") as f:

        f.write("=" * 65 + "\n")
        f.write(f"  FASTER-WHISPER STT OUTPUT  —  {lang_name} [{lang_code.upper()}]\n")
        f.write(f"  Model  : faster-whisper/{MODEL_SIZE}  ({COMPUTE_TYPE} / {DEVICE.upper()})\n")
        f.write(f"  Audio  : {os.path.basename(wav_path)}  ({duration:.2f}s)\n")
        f.write("=" * 65 + "\n\n")

        f.write(f"[ ASR — {lang_name} Speech  →  {lang_name} Text  (full audio) ]\n")
        f.write("-" * 65 + "\n")
        f.write(asr_text + "\n\n")

        f.write(f"[ S2TT — {lang_name} Speech  →  English Translation  (full audio) ]\n")
        f.write("-" * 65 + "\n")
        f.write(eng_text + "\n\n")

        f.write("[ ASR — Chunk-level Transcript (concatenated) ]\n")
        f.write("-" * 65 + "\n")
        f.write(" ".join(asr_chunk_texts) + "\n\n")

        f.write("[ S2TT — Chunk-level English Translation (concatenated) ]\n")
        f.write("-" * 65 + "\n")
        f.write(" ".join(eng_chunk_texts) + "\n\n")

        f.write("[ Per-Chunk Detail ]\n")
        f.write("-" * 65 + "\n")
        for i, (at, et, al, el) in enumerate(
                zip(asr_chunk_texts, eng_chunk_texts, asr_lats, eng_lats)):
            s = i * CHUNK_SEC
            e = min(s + CHUNK_SEC, duration)
            f.write(f"\nChunk {i+1}  [{s:.0f}s – {e:.0f}s]\n")
            f.write(f"  ASR  ({al:.3f}s | RTF {rtf(al):.4f}) : {at}\n")
            f.write(f"  S2TT ({el:.3f}s | RTF {rtf(el):.4f}) : {et}\n")
        f.write("\n")

        f.write("=" * 65 + "\n")
        f.write("  PERFORMANCE METRICS\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"  {'Metric':<{W}} {'ASR':>12}  {'S2TT→EN':>12}\n")
        f.write("  " + "-" * 58 + "\n")
        rows = [
            ("RTF (full audio)",          asr_rtf_full,   eng_rtf_full),
            ("Infer Time full (s)",        asr_time,       eng_time),
            ("Chunk Latency mean (s)",     ap["mean"],     ep["mean"]),
            ("Chunk Latency std  (s)",     ap["std"],      ep["std"]),
            ("Chunk Latency P50  (s)",     ap["p50"],      ep["p50"]),
            ("Chunk Latency P95  (s)",     ap["p95"],      ep["p95"]),
            ("Chunk Latency P99  (s)",     ap["p99"],      ep["p99"]),
            ("RTF P50",                    rtf(ap["p50"]), rtf(ep["p50"])),
            ("RTF P95",                    rtf(ap["p95"]), rtf(ep["p95"])),
            ("RTF P99",                    rtf(ap["p99"]), rtf(ep["p99"])),
            ("WER (self-consistency)",     wer_s,          None),
            ("CER (self-consistency)",     cer_s,          None),
        ]
        for label, av, sv in rows:
            sv_str = f"{sv:>12.4f}" if sv is not None else f"{'—':>12}"
            f.write(f"  {label:<{W}} {av:>12.4f}  {sv_str}\n")
        f.write("  " + "-" * 58 + "\n\n")
        f.write("  NOTE: WER/CER via self-consistency (two passes, same chunk).\n")
        f.write("  0.0000 = perfectly deterministic output.\n")

    print(f"\n  📝 Saved: {out_txt}")

    return dict(
        lang_code=lang_code, lang_name=lang_name, duration=duration,
        asr_text=asr_text, eng_text=eng_text,
        asr_rtf_full=asr_rtf_full, eng_rtf_full=eng_rtf_full,
        asr_time=asr_time, eng_time=eng_time,
        ap=ap, ep=ep, wer=wer_s, cer=cer_s,
    )

# ── Discover audio files ──────────────────────────────────────────────────────
wav_files = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
if not wav_files:
    print(f"❌ No WAV files found in {AUDIO_DIR}/")
    print("   Run script1_generate_all_languages.py first.")
    sys.exit(1)

print(f"Found {len(wav_files)} audio file(s) in {AUDIO_DIR}/:")
for w in wav_files:
    print(f"   {os.path.basename(w)}")

# ── Benchmark each file ───────────────────────────────────────────────────────
all_results = []
for wav in wav_files:
    base = os.path.splitext(os.path.basename(wav))[0]
    code = base.split("_")[0]
    name = LANG_NAMES.get(code, code.upper())
    try:
        result = benchmark_file(wav, code, name)
        all_results.append(result)
    except Exception as e:
        print(f"\n❌ [{code}] {name} failed: {e}")

# ── Save summary ──────────────────────────────────────────────────────────────
summary_path = os.path.join(OUTPUT_DIR, "benchmark_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:

    f.write("=" * 95 + "\n")
    f.write("  FASTER-WHISPER  —  MULTILINGUAL BENCHMARK SUMMARY\n")
    f.write(f"  Model : faster-whisper/{MODEL_SIZE}  ({COMPUTE_TYPE} / {DEVICE.upper()})\n")
    f.write(f"  Chunk : {CHUNK_SEC}s per chunk\n")
    f.write("=" * 95 + "\n\n")

    # All transcripts
    for r in all_results:
        f.write(f"[{r['lang_code'].upper()}] {r['lang_name']}\n")
        f.write(f"  ASR  : {r['asr_text'][:220]}{'…' if len(r['asr_text'])>220 else ''}\n")
        f.write(f"  S2TT : {r['eng_text'][:220]}{'…' if len(r['eng_text'])>220 else ''}\n\n")

    # Big metrics table
    f.write("=" * 95 + "\n")
    f.write("  PERFORMANCE TABLE\n")
    f.write("=" * 95 + "\n\n")
    f.write(f"  {'Language':<12} {'Dur':>5} "
            f"{'ASR_RTF':>9} {'TRL_RTF':>9} "
            f"{'ASR_P50':>9} {'ASR_P95':>9} {'ASR_P99':>9} "
            f"{'TRL_P50':>9} {'TRL_P95':>9} {'TRL_P99':>9} "
            f"{'WER':>7} {'CER':>7}\n")
    f.write("  " + "-" * 112 + "\n")
    for r in all_results:
        ap, ep = r["ap"], r["ep"]
        f.write(
            f"  {r['lang_name']:<12} {r['duration']:>5.1f}"
            f" {r['asr_rtf_full']:>9.4f} {r['eng_rtf_full']:>9.4f}"
            f" {rtf(ap['p50']):>9.4f} {rtf(ap['p95']):>9.4f} {rtf(ap['p99']):>9.4f}"
            f" {rtf(ep['p50']):>9.4f} {rtf(ep['p95']):>9.4f} {rtf(ep['p99']):>9.4f}"
            f" {r['wer']:>7.4f} {r['cer']:>7.4f}\n"
        )
    f.write("  " + "-" * 112 + "\n\n")
    f.write("  RTF < 1.0 = faster than real-time\n")
    f.write("  WER/CER via self-consistency (two identical passes on chunk 1)\n")

print(f"\n\n{'='*65}")
print("  📊 ALL BENCHMARKS COMPLETE")
print(f"{'='*65}")
print(f"\n  Summary table : {summary_path}")
print(f"  Per-lang files: {OUTPUT_DIR}/<lang>_stt_output.txt\n")

# Console table
print(f"  {'Language':<12} {'ASR RTF':>9} {'TRL RTF':>9} "
      f"{'P50':>8} {'P95':>8} {'P99':>8}  {'WER':>7}")
print("  " + "-" * 72)
for r in all_results:
    ap = r["ap"]
    print(
        f"  {r['lang_name']:<12} {r['asr_rtf_full']:>9.4f} {r['eng_rtf_full']:>9.4f}"
        f" {rtf(ap['p50']):>8.4f} {rtf(ap['p95']):>8.4f} {rtf(ap['p99']):>8.4f}"
        f"  {r['wer']:>7.4f}"
    )
print("  " + "-" * 72)
print(f"\n✅ Done! All outputs in ./{OUTPUT_DIR}/")