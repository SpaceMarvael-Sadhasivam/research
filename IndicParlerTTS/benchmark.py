"""
Indic Parler-TTS Multilingual Latency Benchmark
───────────────────────────────────────────────
Model : ai4bharat/indic-parler-tts  (Parler-TTS architecture, ~880 M params)
Description-conditioned TTS: the model takes a natural-language voice
description + a prompt text and produces 44.1 kHz mono audio.

Coverage (per request): English + 9 Indic languages.
The model card lists 21 supported languages; English is included.

For each language we measure:
  • cold first-token / warm generate latency
  • total generation wall-time
  • output audio duration  → RTF (real-time factor)
  • peak GPU VRAM
The first language run absorbs CUDA kernel autotune cost, so a dedicated
warmup pass is performed before the timed loop.
"""

import os, sys, gc, json, time, threading, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import psutil
import soundfile as sf
import torch
from tqdm import tqdm

from parler_tts import ParlerTTSForConditionalGeneration, ParlerTTSStreamer
from transformers import AutoTokenizer


# ─── Paths & Config ───────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parent
OUT_DIR      = ROOT / "outputs"
AUDIO_DIR    = OUT_DIR / "audio"
REPORT_FILE  = OUT_DIR / "benchmark_report.json"
SUMMARY_FILE = OUT_DIR / "summary.txt"

OUT_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)

MODEL_ID = "ai4bharat/indic-parler-tts"

# A neutral, model-agnostic description that works across the supported
# speakers. Parler-TTS conditions on the description text, so keeping it
# constant isolates per-language differences from voice-style differences.
DESCRIPTION = (
    "A female speaker delivers a clear, neutral and expressive speech with a "
    "moderate speed and pitch. The recording is of very high quality, with the "
    "speaker's voice sounding clear and very close up."
)

# Prompts per language: one short, semantically equivalent sentence each.
# English text first so the model card's English support claim is exercised.
# Sentences for low-resource languages (Bodo, Dogri, Kashmiri, Manipuri,
# Santali, Sindhi) are best-effort — quality is judged by the model card's
# own MOS scores, latency numbers remain valid regardless.
PROMPTS = {
    "en":  ("English",    "Hello, this is a test of the Indic Parler T T S model. It generates natural speech."),
    "hi":  ("Hindi",      "नमस्ते, यह इंडिक पार्लर टीटीएस मॉडल का एक परीक्षण है। यह प्राकृतिक भाषण उत्पन्न करता है।"),
    "ta":  ("Tamil",      "வணக்கம், இது இண்டிக் பார்லர் டிடிஎஸ் மாதிரியின் சோதனை. இது இயற்கையான பேச்சை உருவாக்குகிறது."),
    "bn":  ("Bengali",    "নমস্কার, এটি ইন্ডিক পার্লার টিটিএস মডেলের একটি পরীক্ষা। এটি প্রাকৃতিক বক্তৃতা তৈরি করে।"),
    "te":  ("Telugu",     "నమస్కారం, ఇది ఇండిక్ పార్లర్ టీటీఎస్ మోడల్ యొక్క పరీక్ష. ఇది సహజమైన ప్రసంగాన్ని ఉత్పత్తి చేస్తుంది."),
    "mr":  ("Marathi",    "नमस्कार, ही इंडिक पार्लर टीटीएस मॉडेलची चाचणी आहे. ती नैसर्गिक भाषण निर्माण करते."),
    "kn":  ("Kannada",    "ನಮಸ್ಕಾರ, ಇದು ಇಂಡಿಕ್ ಪಾರ್ಲರ್ ಟಿಟಿಎಸ್ ಮಾದರಿಯ ಪರೀಕ್ಷೆ. ಇದು ನೈಸರ್ಗಿಕ ಭಾಷಣವನ್ನು ಉತ್ಪಾದಿಸುತ್ತದೆ."),
    "ml":  ("Malayalam",  "നമസ്കാരം, ഇത് ഇൻഡിക് പാർലർ ടിടിഎസ് മോഡലിന്റെ പരീക്ഷണമാണ്. ഇത് സ്വാഭാവിക സംസാരം സൃഷ്ടിക്കുന്നു."),
    "gu":  ("Gujarati",   "નમસ્તે, આ ઇન્ડિક પાર્લર ટીટીએસ મોડેલનું પરીક્ષણ છે. તે કુદરતી ભાષણ ઉત્પન્ન કરે છે."),
    "pa":  ("Punjabi",    "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਇਹ ਇੰਡਿਕ ਪਾਰਲਰ ਟੀਟੀਐਸ ਮਾਡਲ ਦਾ ਇੱਕ ਟੈਸਟ ਹੈ। ਇਹ ਕੁਦਰਤੀ ਬੋਲੀ ਪੈਦਾ ਕਰਦੀ ਹੈ।"),
    "as":  ("Assamese",   "নমস্কাৰ, এইটো ইণ্ডিক পাৰ্লাৰ টিটিএছ মডেলৰ এটা পৰীক্ষা। ই প্ৰাকৃতিক কথা সৃষ্টি কৰে।"),
    "ur":  ("Urdu",       "السلام علیکم، یہ انڈک پارلر ٹی ٹی ایس ماڈل کا ایک امتحان ہے۔ یہ قدرتی تقریر تیار کرتا ہے۔"),
    "ne":  ("Nepali",     "नमस्ते, यो इन्डिक पार्लर टीटीएस मोडलको एक परीक्षण हो। यसले प्राकृतिक बोली उत्पादन गर्छ।"),
    "sa":  ("Sanskrit",   "नमस्ते, अयम् इण्डिक पार्लर टीटीएस् प्रतिरूपस्य परीक्षणम् अस्ति। एतत् स्वाभाविकं भाषणं जनयति।"),
    "mai": ("Maithili",   "नमस्कार, ई इंडिक पार्लर टीटीएस मॉडल केर परीक्षण थिक। ई प्राकृतिक भाषण उत्पन्न करैत अछि।"),
    "doi": ("Dogri",      "नमस्कार, इह इंडिक पार्लर टीटीएस मॉडल दी जांच ऐ। इह कुदरती बोली पैदा करदा ऐ।"),
    "brx": ("Bodo",       "खौसे, बेयो इंडिक पार्लर टीटीएस मडेलनि सायाव नाजायदों। बेयो आरोनायारि रावखौ दिहुनो हायो।"),
    "ks":  ("Kashmiri",   "اَسلام عَلیکُم، یہٕ چھُ اِنڈِک پارلر ٹی ٹی ایس ماڈلَس ہُنٛد اِمتحان۔"),
    "sd":  ("Sindhi",     "سلام، هي انڊڪ پارلر ٽي ٽي ايس ماڊل جو هڪ امتحان آهي۔ اهو قدرتي ڳالهائڻ پيدا ڪري ٿو۔"),
    "mni": ("Manipuri",   "ꯈꯨꯔꯨꯝꯖꯔꯤ, ꯃꯁꯤ ꯏꯟꯗꯤꯛ ꯄꯥꯔꯂꯔ ꯇꯤꯇꯤꯑꯦꯁ ꯃꯣꯗꯦꯜꯒꯤ ꯇꯦꯁ꯭ꯇ ꯑꯣꯏ꯫"),
    "sat": ("Santali",    "ᱡᱚᱦᱟᱨ, ᱱᱚᱶᱟ ᱫᱚ ᱤᱱᱰᱤᱠ ᱯᱟᱨᱞᱚᱨ ᱴᱤᱴᱤᱮᱥ ᱢᱚᱰᱚᱞ ᱨᱮᱭᱟᱜ ᱢᱟᱦᱤᱫ ᱠᱟᱱᱟ᱾"),
}

# How many timed generations per language. >1 lets us report p50/p95
# without paying the warmup penalty for every language.
RUNS_PER_LANG = 3

# Streaming chunk size in seconds. Smaller → tighter TTFB but more thread
# wakeups. 0.5s is a reasonable proxy for real-time playback chunks.
PLAY_STEPS_S = 0.5


# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_ram_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def get_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def percentiles(arr):
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "p50":  float(np.percentile(a, 50)),
        "p95":  float(np.percentile(a, 95)),
        "min":  float(a.min()),
        "max":  float(a.max()),
    }


def model_size_mb(model) -> float:
    n_params = sum(p.numel() for p in model.parameters())
    # Parler-TTS publishes fp32 weights; size on disk ≈ 4 bytes/param.
    return n_params * 4 / (1024 * 1024)


# ─── Core benchmark ───────────────────────────────────────────────────────────
def run():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device.startswith("cuda") else torch.float32

    print("=" * 72)
    print("  Indic Parler-TTS Latency Benchmark")
    print("=" * 72)
    print(f"  Model  : {MODEL_ID}")
    print(f"  Device : {device}")
    print(f"  Dtype  : {dtype}")
    if device.startswith("cuda"):
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print("=" * 72)

    # ── Load ──────────────────────────────────────────────────────────────
    print("\n📦 Loading model + tokenizers...")
    ram_before = get_ram_mb()
    t0 = time.time()

    model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID).to(device, dtype=dtype)
    model.eval()
    prompt_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Description encoder uses a separate (T5-style) tokenizer.
    desc_tokenizer   = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

    load_time = time.time() - t0
    size_mb   = model_size_mb(model)
    sr        = model.config.sampling_rate
    print(f"   Loaded in {load_time:.2f}s | params ≈ {size_mb:.0f} MB (fp32) | sample rate = {sr} Hz")
    print(f"   RAM delta: {get_ram_mb() - ram_before:.1f} MB")

    # ── Warmup (untimed) ──────────────────────────────────────────────────
    print("\n🔥 Warmup pass (untimed)...")
    with torch.no_grad():
        di = desc_tokenizer(DESCRIPTION, return_tensors="pt").to(device)
        pi = prompt_tokenizer("This is a short warmup sentence.", return_tensors="pt").to(device)
        _ = model.generate(
            input_ids=di.input_ids,
            attention_mask=di.attention_mask,
            prompt_input_ids=pi.input_ids,
            prompt_attention_mask=pi.attention_mask,
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    print("   Warmup complete.")

    # ── Per-language runs ─────────────────────────────────────────────────
    # Each run uses ParlerTTSStreamer so we can timestamp the first audio
    # chunk emitted by the model (TTFB) alongside total generation time.
    frame_rate = model.audio_encoder.config.frame_rate
    play_steps = max(1, int(frame_rate * PLAY_STEPS_S))
    print(f"\n🎚  Streamer: frame_rate={frame_rate} Hz, play_steps={play_steps} (~{PLAY_STEPS_S}s/chunk)")

    results = []
    bench_t0 = time.time()

    desc_ids = desc_tokenizer(DESCRIPTION, return_tensors="pt").to(device)

    for code, (name, prompt) in PROMPTS.items():
        print(f"\n━━━ {code.upper()} ({name}) ━━━")
        print(f"   prompt: {prompt[:60]}{'…' if len(prompt) > 60 else ''}")

        prompt_ids = prompt_tokenizer(prompt, return_tensors="pt").to(device)

        ttfbs, latencies, audio_durations, rtfs, n_chunks_list = [], [], [], [], []
        last_audio = None
        try:
            for i in range(RUNS_PER_LANG):
                streamer = ParlerTTSStreamer(model, device=device, play_steps=play_steps)
                gen_kwargs = dict(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_ids.attention_mask,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_ids.attention_mask,
                    streamer=streamer,
                )

                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.time()

                thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
                thread.start()

                ttfb = None
                chunks = []
                for chunk in streamer:
                    arr = chunk if isinstance(chunk, np.ndarray) else chunk.cpu().to(torch.float32).numpy()
                    if arr.size == 0:
                        continue
                    if ttfb is None:
                        ttfb = time.time() - t0
                    chunks.append(arr.squeeze())
                thread.join()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                gen_time = time.time() - t0

                if not chunks:
                    raise RuntimeError("streamer yielded no audio chunks")
                audio = np.concatenate(chunks, axis=-1)
                dur   = len(audio) / sr
                rtf   = gen_time / dur if dur > 0 else float("inf")

                ttfbs.append(ttfb if ttfb is not None else gen_time)
                latencies.append(gen_time)
                audio_durations.append(dur)
                rtfs.append(rtf)
                n_chunks_list.append(len(chunks))
                last_audio = audio
                print(f"   run {i+1}/{RUNS_PER_LANG}: TTFB={ttfbs[-1]:.3f}s | "
                      f"gen={gen_time:.2f}s | audio={dur:.2f}s | RTF={rtf:.3f} | chunks={len(chunks)}")
        except Exception as e:
            import traceback
            print(f"   ❌ generation failed: {e}")
            traceback.print_exc()
            results.append({"language": code, "language_name": name, "error": str(e)})
            continue

        out_wav = AUDIO_DIR / f"sample_{code}.wav"
        sf.write(out_wav, last_audio, sr)
        print(f"   ✓ saved → {out_wav.relative_to(ROOT)}")

        results.append({
            "language":      code,
            "language_name": name,
            "prompt_chars":  len(prompt),
            "n_runs":        RUNS_PER_LANG,
            "ttfb_s":        {k: round(v, 4) for k, v in percentiles(ttfbs).items()},
            "latency_s":     {k: round(v, 4) for k, v in percentiles(latencies).items()},
            "audio_dur_s":   {k: round(v, 4) for k, v in percentiles(audio_durations).items()},
            "rtf":           {k: round(v, 4) for k, v in percentiles(rtfs).items()},
            "chunks_per_run": n_chunks_list,
            "audio_path":    str(out_wav.relative_to(ROOT)),
        })
        gc.collect()

    bench_total = time.time() - bench_t0

    # ── Report ────────────────────────────────────────────────────────────
    report = {
        "system":     "Indic Parler-TTS",
        "model_id":   MODEL_ID,
        "device":     device,
        "gpu":        torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "dtype":      str(dtype),
        "sample_rate_hz":          sr,
        "model_params_size_MB":    round(size_mb, 1),
        "load_time_s":             round(load_time, 3),
        "peak_VRAM_MB":            round(get_vram_mb(), 1),
        "runs_per_language":       RUNS_PER_LANG,
        "stream_play_steps_s":     PLAY_STEPS_S,
        "total_benchmark_time_s":  round(bench_total, 2),
        "description_prompt":      DESCRIPTION,
        "results":                 results,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📁 Report → {REPORT_FILE.relative_to(ROOT)}")

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n" + "=" * 96)
    print(f"  📊 SUMMARY  ({device}, dtype={dtype}, {RUNS_PER_LANG} runs/lang)")
    print("=" * 96)
    hdr = (f"  {'Lang':<5}{'Name':<12}{'TTFB p50':>10}{'TTFB p95':>10}"
           f"{'Gen p50':>10}{'Gen p95':>10}{'Audio(s)':>10}{'RTF p50':>10}")
    print(hdr); print("-" * 96)
    rows = [hdr, "-" * 96]
    for r in results:
        if "error" in r:
            row = f"  {r['language']:<5}{r['language_name']:<12}    ERROR  {r['error'][:60]}"
        else:
            row = (f"  {r['language']:<5}{r['language_name']:<12}"
                   f"{r['ttfb_s']['p50']:>10.3f}{r['ttfb_s']['p95']:>10.3f}"
                   f"{r['latency_s']['p50']:>10.3f}{r['latency_s']['p95']:>10.3f}"
                   f"{r['audio_dur_s']['p50']:>10.2f}{r['rtf']['p50']:>10.3f}")
        print(row); rows.append(row)
    print("-" * 96)
    tail = (f"  Load time: {load_time:.2f}s | Peak VRAM: {get_vram_mb():.0f} MB | "
            f"Wall-clock: {bench_total:.1f}s")
    print(tail)
    rows += ["-" * 96, tail]
    SUMMARY_FILE.write_text("\n".join(rows), encoding="utf-8")
    print(f"  Summary → {SUMMARY_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
