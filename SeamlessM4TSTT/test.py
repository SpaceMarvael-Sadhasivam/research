"""
Script 2: SeamlessM4T (seamless-m4t-v2-large) Benchmark
─────────────────────────────────────────────────────────
• ASR  : Tamil speech → Tamil text  (src_lang = tam)
• S2TT : Tamil speech → English text (tgt_lang = eng)
• Metrics: RTF, WER, CER, P50/P95/P99 latency percentiles
• Saves output WAV (speech synthesis if model supports it)
• Works on CPU (slow but functional) or CUDA GPU (fast)
"""

import os, sys, time, json, warnings
warnings.filterwarnings("ignore")

# ─── Install deps ─────────────────────────────────────────────────────────────
def pip(pkg):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

print("📦 Installing / verifying packages...")
for p in [
    "torch", "torchaudio",
    "transformers>=4.40.0",
    "sentencepiece", "soundfile",
    "numpy", "jiwer", "tqdm",
    "scipy"
]:
    pip(p)

import torch
import torchaudio
import numpy as np
import soundfile as sf
from jiwer import wer, cer
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    SeamlessM4Tv2Model,
    SeamlessM4Tv2ForSpeechToText,
)

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_ID      = "facebook/seamless-m4t-v2-large"
AUDIO_FILE    = "test_audio_tanglish.wav"
OUTPUT_DIR    = "seamless_outputs"
CHUNK_SEC     = 10          # chunk size for per-chunk latency measurement
TARGET_SR     = 16_000      # SeamlessM4T expects 16 kHz mono
SRC_LANG      = "tam"       # Tamil (source)
TGT_LANG_ASR  = "tam"       # ASR: transcribe to Tamil
TGT_LANG_S2TT = "eng"       # S2TT: translate to English
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"\n{'='*60}")
print(f"  SeamlessM4T-v2-large Benchmark")
print(f"  Device : {DEVICE.upper()}")
print(f"  Audio  : {AUDIO_FILE}")
print(f"{'='*60}\n")

# ─── 1. Load audio ────────────────────────────────────────────────────────────
print("🎵 Loading audio...")
if not os.path.exists(AUDIO_FILE):
    print(f"❌ Audio file not found: {AUDIO_FILE}")
    print("   Run script1_get_audio.py first.")
    sys.exit(1)

waveform, sr = torchaudio.load(AUDIO_FILE)
# Resample to 16kHz mono
if sr != TARGET_SR:
    waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

audio_array = waveform.squeeze(0).numpy()  # shape: (T,)
duration_sec = len(audio_array) / TARGET_SR
print(f"   Duration   : {duration_sec:.2f} s")
print(f"   Sample rate: {TARGET_SR} Hz")
print(f"   Samples    : {len(audio_array):,}")

# ─── 2. Load model ────────────────────────────────────────────────────────────
print(f"\n🤖 Loading {MODEL_ID}  (first run downloads ~10 GB)...")
t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model     = SeamlessM4Tv2ForSpeechToText.from_pretrained(
    MODEL_ID, dtype=torch.float16 if DEVICE == "cuda" else torch.float32
).to(DEVICE)
model.eval()
load_time = time.time() - t0
print(f"   Model loaded in {load_time:.1f} s")

# ─── Helper: run one inference pass ──────────────────────────────────────────
def run_inference(audio_np: np.ndarray, tgt_lang: str) -> tuple[str, float]:
    """Returns (transcript, inference_time_sec)."""
    inputs = processor(
        audios=audio_np,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        src_lang=SRC_LANG,
    ).to(DEVICE)

    t_start = time.time()
    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,
            tgt_lang=tgt_lang,
            max_new_tokens=1024,        # increase from default ~256
            num_beams=4,                # beam search for better quality
            length_penalty=1.0,         # balanced length
            no_repeat_ngram_size=3,     # avoid repetition
        )
    elapsed = time.time() - t_start

    # output_tokens may be a tuple (sequences, ...) or raw tensor
    if isinstance(output_tokens, tuple):
        output_tokens = output_tokens[0]
    transcript = processor.decode(output_tokens[0], skip_special_tokens=True)
    return transcript.strip(), elapsed


# ─── 3. Full-audio inference (ASR + S2TT) ────────────────────────────────────
print("\n━━━ FULL AUDIO INFERENCE ━━━")

print(f"\n[ASR]  Tamil → Tamil  (transcription) …")
asr_text, asr_time = run_inference(audio_array, TGT_LANG_ASR)
asr_rtf = asr_time / duration_sec
print(f"  Transcript : {asr_text[:200]}{'…' if len(asr_text)>200 else ''}")
print(f"  Infer time : {asr_time:.3f} s  |  RTF = {asr_rtf:.4f}")

print(f"\n[S2TT] Tamil → English (translation) …")
s2tt_text, s2tt_time = run_inference(audio_array, TGT_LANG_S2TT)
s2tt_rtf = s2tt_time / duration_sec
print(f"  Translation: {s2tt_text[:200]}{'…' if len(s2tt_text)>200 else ''}")
print(f"  Infer time : {s2tt_time:.3f} s  |  RTF = {s2tt_rtf:.4f}")

# ─── 4. Chunked latency measurement → percentiles ────────────────────────────
print(f"\n━━━ CHUNKED LATENCY ANALYSIS (chunk = {CHUNK_SEC}s) ━━━")
chunk_len = CHUNK_SEC * TARGET_SR
chunks    = [
    audio_array[i : i + chunk_len]
    for i in range(0, len(audio_array), chunk_len)
    if len(audio_array[i : i + chunk_len]) > TARGET_SR  # skip < 1s tail
]

asr_latencies  = []
s2tt_latencies = []

for idx, chunk in enumerate(tqdm(chunks, desc="Benchmarking chunks")):
    _, lat_asr  = run_inference(chunk, TGT_LANG_ASR)
    _, lat_s2tt = run_inference(chunk, TGT_LANG_S2TT)
    asr_latencies.append(lat_asr)
    s2tt_latencies.append(lat_s2tt)

def percentiles(arr):
    a = np.array(arr)
    return {
        "mean"  : float(np.mean(a)),
        "std"   : float(np.std(a)),
        "min"   : float(np.min(a)),
        "p50"   : float(np.percentile(a, 50)),
        "p95"   : float(np.percentile(a, 95)),
        "p99"   : float(np.percentile(a, 99)),
        "max"   : float(np.max(a)),
    }

asr_perc  = percentiles(asr_latencies)
s2tt_perc = percentiles(s2tt_latencies)
chunk_dur_sec = CHUNK_SEC

def rtf_from_lat(lat_sec):
    return lat_sec / chunk_dur_sec

# ─── 5. WER / CER (self-consistency proxy) ───────────────────────────────────
# Since we have no ground-truth transcript, we measure self-consistency:
# run ASR twice on the first chunk and compare → lower = more deterministic.
print("\n━━━ WER / CER (self-consistency on first chunk) ━━━")
c0 = chunks[0] if chunks else audio_array[:TARGET_SR * CHUNK_SEC]
ref_text, _ = run_inference(c0, TGT_LANG_ASR)
hyp_text, _ = run_inference(c0, TGT_LANG_ASR)  # second pass

wer_score = wer(ref_text, hyp_text) if ref_text and hyp_text else 0.0
cer_score = cer(ref_text, hyp_text) if ref_text and hyp_text else 0.0
print(f"  Reference  : {ref_text[:150]}")
print(f"  Hypothesis : {hyp_text[:150]}")
print(f"  WER        : {wer_score:.4f}")
print(f"  CER        : {cer_score:.4f}")

# ─── 6. Audio output (T2ST: text → speech) ───────────────────────────────────
print("\n━━━ AUDIO OUTPUT (Speech Synthesis) ━━━")
try:
    full_model = SeamlessM4Tv2Model.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
    ).to(DEVICE)
    full_model.eval()

    # Text-to-speech: translate back to English speech
    tts_text = s2tt_text if s2tt_text else "Hello, this is a SeamlessM4T synthesis test."
    tts_inputs = processor(text=tts_text, src_lang=TGT_LANG_S2TT, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        tts_out = full_model.generate(**tts_inputs, tgt_lang=TGT_LANG_S2TT)

    # tts_out is (waveform_tensor, sample_rate)
    if isinstance(tts_out, tuple):
        synth_wave, synth_sr = tts_out
    else:
        synth_wave = tts_out
        synth_sr   = 16000

    synth_np = synth_wave.squeeze().cpu().float().numpy()
    out_wav  = os.path.join(OUTPUT_DIR, "seamless_synthesis_output.wav")
    sf.write(out_wav, synth_np, synth_sr)
    synth_dur = len(synth_np) / synth_sr
    print(f"  ✅ Synthesised speech saved: {out_wav}")
    print(f"     Duration : {synth_dur:.2f} s")
    synth_success = True
except Exception as e:
    print(f"  ⚠️  Speech synthesis skipped: {e}")
    synth_success = False

# ─── 7. Full report ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  📊 SEAMLESSM4T PERFORMANCE REPORT")
print("=" * 60)

report = {
    "model"          : MODEL_ID,
    "device"         : DEVICE,
    "audio_file"     : AUDIO_FILE,
    "audio_duration_sec" : round(duration_sec, 3),
    "chunk_size_sec" : CHUNK_SEC,
    "num_chunks"     : len(chunks),

    "full_audio": {
        "ASR_Tamil": {
            "transcript"       : asr_text,
            "inference_time_s" : round(asr_time, 4),
            "RTF"              : round(asr_rtf, 6),
        },
        "S2TT_English": {
            "translation"      : s2tt_text,
            "inference_time_s" : round(s2tt_time, 4),
            "RTF"              : round(s2tt_rtf, 6),
        },
    },

    "chunked_latency_ASR": {
        k: round(v, 4) for k, v in asr_perc.items()
    } | {"RTF_P50": round(rtf_from_lat(asr_perc["p50"]), 6),
         "RTF_P95": round(rtf_from_lat(asr_perc["p95"]), 6),
         "RTF_P99": round(rtf_from_lat(asr_perc["p99"]), 6)},

    "chunked_latency_S2TT": {
        k: round(v, 4) for k, v in s2tt_perc.items()
    } | {"RTF_P50": round(rtf_from_lat(s2tt_perc["p50"]), 6),
         "RTF_P95": round(rtf_from_lat(s2tt_perc["p95"]), 6),
         "RTF_P99": round(rtf_from_lat(s2tt_perc["p99"]), 6)},

    "WER_CER_self_consistency": {
        "WER": round(wer_score, 4),
        "CER": round(cer_score, 4),
        "note": "Self-consistency (two passes on same chunk, no ground truth)"
    },

    "audio_output": {
        "synthesised": synth_success,
        "file": os.path.join(OUTPUT_DIR, "seamless_synthesis_output.wav") if synth_success else None,
    }
}

# Pretty print
print(json.dumps(report, indent=2, ensure_ascii=False))

# Save report
report_path = os.path.join(OUTPUT_DIR, "benchmark_report.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"\n📁 Report saved: {report_path}")

# ─── 8. Console summary table ────────────────────────────────────────────────
print("\n" + "─" * 60)
print(f"  {'Metric':<30} {'ASR (tam)':>12}  {'S2TT (eng)':>12}")
print("─" * 60)
print(f"  {'RTF (full audio)':<30} {asr_rtf:>12.4f}  {s2tt_rtf:>12.4f}")
print(f"  {'Chunk Latency P50 (s)':<30} {asr_perc['p50']:>12.4f}  {s2tt_perc['p50']:>12.4f}")
print(f"  {'Chunk Latency P95 (s)':<30} {asr_perc['p95']:>12.4f}  {s2tt_perc['p95']:>12.4f}")
print(f"  {'Chunk Latency P99 (s)':<30} {asr_perc['p99']:>12.4f}  {s2tt_perc['p99']:>12.4f}")
print(f"  {'RTF P50':<30} {rtf_from_lat(asr_perc['p50']):>12.6f}  {rtf_from_lat(s2tt_perc['p50']):>12.6f}")
print(f"  {'RTF P95':<30} {rtf_from_lat(asr_perc['p95']):>12.6f}  {rtf_from_lat(s2tt_perc['p95']):>12.6f}")
print(f"  {'RTF P99':<30} {rtf_from_lat(asr_perc['p99']):>12.6f}  {rtf_from_lat(s2tt_perc['p99']):>12.6f}")
print(f"  {'WER (self-consistency)':<30} {wer_score:>12.4f}  {'—':>12}")
print(f"  {'CER (self-consistency)':<30} {cer_score:>12.4f}  {'—':>12}")
print("─" * 60)


# ─── Save STT text outputs ────────────────────────────────────────────────────
stt_report_path = os.path.join(OUTPUT_DIR, "stt_output.txt")
with open(stt_report_path, "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("  SeamlessM4T STT OUTPUT REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write("[ ASR — Tamil Speech → Tamil Text ]\n")
    f.write("-" * 40 + "\n")
    f.write(asr_text + "\n\n")

    f.write("[ S2TT — Tamil Speech → English Translation ]\n")
    f.write("-" * 40 + "\n")
    f.write(s2tt_text + "\n\n")

    f.write("=" * 60 + "\n")
    f.write("  PERFORMANCE METRICS\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Audio File        : {AUDIO_FILE}\n")
    f.write(f"Audio Duration    : {duration_sec:.2f} s\n")
    f.write(f"Device            : {DEVICE.upper()}\n\n")

    f.write(f"{'Metric':<30} {'ASR (tam)':>12}  {'S2TT (eng)':>12}\n")
    f.write("-" * 58 + "\n")
    f.write(f"{'RTF (full audio)':<30} {asr_rtf:>12.4f}  {s2tt_rtf:>12.4f}\n")
    f.write(f"{'Infer Time (full audio, s)':<30} {asr_time:>12.4f}  {s2tt_time:>12.4f}\n")
    f.write(f"{'Chunk Latency P50 (s)':<30} {asr_perc['p50']:>12.4f}  {s2tt_perc['p50']:>12.4f}\n")
    f.write(f"{'Chunk Latency P95 (s)':<30} {asr_perc['p95']:>12.4f}  {s2tt_perc['p95']:>12.4f}\n")
    f.write(f"{'Chunk Latency P99 (s)':<30} {asr_perc['p99']:>12.4f}  {s2tt_perc['p99']:>12.4f}\n")
    f.write(f"{'RTF P50':<30} {rtf_from_lat(asr_perc['p50']):>12.6f}  {rtf_from_lat(s2tt_perc['p50']):>12.6f}\n")
    f.write(f"{'RTF P95':<30} {rtf_from_lat(asr_perc['p95']):>12.6f}  {rtf_from_lat(s2tt_perc['p95']):>12.6f}\n")
    f.write(f"{'RTF P99':<30} {rtf_from_lat(asr_perc['p99']):>12.6f}  {rtf_from_lat(s2tt_perc['p99']):>12.6f}\n")
    f.write(f"{'WER (self-consistency)':<30} {wer_score:>12.4f}  {'—':>12}\n")
    f.write(f"{'CER (self-consistency)':<30} {cer_score:>12.4f}  {'—':>12}\n")
    f.write("-" * 58 + "\n")

print(f"   • stt_output.txt")

print(f"\n✅ Done! All outputs in ./{OUTPUT_DIR}/")
print(f"   • benchmark_report.json")
if synth_success:
    print(f"   • seamless_synthesis_output.wav")