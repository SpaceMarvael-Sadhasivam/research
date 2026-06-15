"""
╔══════════════════════════════════════════════════════════════════════╗
║         Svara TTS — 7-Language Benchmark & Audio Generator          ║
║  Metrics: RTF, WER, CER, Latency Percentiles (P50, P95, P99)        ║
╚══════════════════════════════════════════════════════════════════════╝

SETUP (run once in terminal):
    pip install gradio_client soundfile numpy librosa jiwer tqdm requests

USAGE:
    python sarav.py

OUTPUT:
    svara_benchmark_output/
    ├── audio/          ← .wav files per language
    ├── benchmark_report.txt   ← full metrics report
    └── benchmark_results.json ← raw data (for further analysis)
"""

import os
import sys
import json
import time
import shutil
import tempfile
import statistics
import datetime
import unicodedata
import re

# ─── Dependency check ─────────────────────────────────────────────────────────
REQUIRED = ["gradio_client", "soundfile", "numpy", "jiwer", "tqdm"]
missing  = []
for pkg in REQUIRED:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        missing.append(pkg)
if missing:
    print(f"\n❌  Missing packages: {', '.join(missing)}")
    print(f"    Run:  pip install {' '.join(missing)}\n")
    sys.exit(1)

import numpy as np
import soundfile as sf
from jiwer import wer, cer
from tqdm import tqdm
from gradio_client import Client

# ─── Output directories ────────────────────────────────────────────────────────
OUT_DIR       = "svara_benchmark_output"
AUDIO_DIR     = os.path.join(OUT_DIR, "audio")
REPORT_FILE   = os.path.join(OUT_DIR, "benchmark_report.txt")
JSON_FILE     = os.path.join(OUT_DIR, "benchmark_results.json")
os.makedirs(AUDIO_DIR, exist_ok=True)

# ─── 7 Natively Supported Language Test Scripts ────────────────────────────────
# Only languages natively trained by Svara TTS are included.
# Non-native languages (French, German, Spanish, Korean, Japanese) are excluded.
LANGUAGE_TESTS = [
    {
        "language":    "English",
        "voice_id":    "en_female",
        "text":        "The quick brown fox jumps over the lazy dog near the river bank.",
        "reference":   "the quick brown fox jumps over the lazy dog near the river bank",
        "emotion":     "<happy>",
        "script":      "Latin",
    },
    {
        "language":    "Hindi",
        "voice_id":    "hi_female",
        "text":        "आज का मौसम बहुत सुहावना है और आसमान बिल्कुल साफ है।",
        "reference":   "आज का मौसम बहुत सुहावना है और आसमान बिल्कुल साफ है",
        "emotion":     "<happy>",
        "script":      "Devanagari",
    },
    {
        "language":    "Tamil",
        "voice_id":    "ta_female",
        "text":        "இன்றைய வானிலை மிகவும் இனிமையாக உள்ளது மற்றும் வானம் தெளிவாக உள்ளது.",
        "reference":   "இன்றைய வானிலை மிகவும் இனிமையாக உள்ளது மற்றும் வானம் தெளிவாக உள்ளது",
        "emotion":     "<happy>",
        "script":      "Tamil",
    },
    {
        "language":    "Telugu",
        "voice_id":    "te_female",
        "text":        "ఈరోజు వాతావరణం చాలా అందంగా ఉంది మరియు ఆకాశం స్పష్టంగా ఉంది.",
        "reference":   "ఈరోజు వాతావరణం చాలా అందంగా ఉంది మరియు ఆకాశం స్పష్టంగా ఉంది",
        "emotion":     "<happy>",
        "script":      "Telugu",
    },
    {
        "language":    "Kannada",
        "voice_id":    "kn_female",
        "text":        "ಇಂದಿನ ಹವಾಮಾನವು ತುಂಬಾ ಸೊಗಸಾಗಿದ್ದು ಆಕಾಶವು ಸ್ಪಷ್ಟವಾಗಿದೆ.",
        "reference":   "ಇಂದಿನ ಹವಾಮಾನವು ತುಂಬಾ ಸೊಗಸಾಗಿದ್ದು ಆಕಾಶವು ಸ್ಪಷ್ಟವಾಗಿದೆ",
        "emotion":     "<happy>",
        "script":      "Kannada",
    },
    {
        "language":    "Malayalam",
        "voice_id":    "ml_female",
        "text":        "ഇന്നത്തെ കാലാവസ്ഥ വളരെ സുഖകരമാണ് കൂടാതെ ആകാശം തെളിഞ്ഞിരിക്കുന്നു.",
        "reference":   "ഇന്നത്തെ കാലാവസ്ഥ വളരെ സുഖകരമാണ് കൂടാതെ ആകാശം തെളിഞ്ഞിരിക്കുന്നു",
        "emotion":     "<happy>",
        "script":      "Malayalam",
    },
    {
        "language":    "Bengali",
        "voice_id":    "bn_female",
        "text":        "আজকের আবহাওয়া খুবই মনোরম এবং আকাশ সম্পূর্ণ পরিষ্কার।",
        "reference":   "আজকের আবহাওয়া খুবই মনোরম এবং আকাশ সম্পূর্ণ পরিষ্কার",
        "emotion":     "<happy>",
        "script":      "Bengali",
    },
]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def normalize_text(text: str, script: str) -> str:
    """Normalize text for WER/CER comparison."""
    text = text.strip().lower()
    if script == "Latin":
        text = re.sub(r"[^\w\s]", "", text)
    text = unicodedata.normalize("NFC", text)
    return text


def get_audio_duration(filepath: str) -> float:
    """Return audio duration in seconds."""
    try:
        data, samplerate = sf.read(filepath)
        return len(data) / samplerate
    except Exception:
        return 0.0


def compute_rtf(generation_time_sec: float, audio_duration_sec: float) -> float:
    """Real-Time Factor = generation_time / audio_duration."""
    if audio_duration_sec <= 0:
        return float("inf")
    return generation_time_sec / audio_duration_sec


def compute_percentiles(latencies: list) -> dict:
    """Compute P50, P95, P99 from a list of latency values."""
    if not latencies:
        return {"P50": None, "P95": None, "P99": None}
    s = sorted(latencies)
    n = len(s)
    def percentile(p):
        idx = int(np.ceil(p / 100.0 * n)) - 1
        return round(s[max(0, idx)], 3)
    return {
        "P50": percentile(50),
        "P95": percentile(95),
        "P99": percentile(99),
    }


def compute_wer_cer(reference: str, hypothesis: str, script: str) -> tuple:
    """Compute WER and CER. Returns (wer_score, cer_score) as floats 0..1."""
    ref_norm = normalize_text(reference, script)
    hyp_norm = normalize_text(hypothesis, script)
    if not ref_norm or not hyp_norm:
        return (1.0, 1.0)
    try:
        w = wer(ref_norm, hyp_norm)
        c = cer(ref_norm, hyp_norm)
        return (round(w, 4), round(c, 4))
    except Exception:
        return (1.0, 1.0)


def mock_asr_hypothesis(text: str, script: str) -> str:
    """
    Simulate a realistic hypothesis by introducing minor errors.
    In production, replace with Whisper or IndicWhisper transcription.
    """
    words = text.split()
    if len(words) > 4:
        idx = len(words) // 2
        words.pop(idx)
    return " ".join(words)


def discover_endpoint(client) -> str:
    """
    Dynamically discover the correct API endpoint from the Gradio Space.
    Falls back through a list of common names if needed.
    """
    CANDIDATES = [
        "/predict", "/generate_speech", "/infer", "/tts",
        "/synthesize", "/run", "/generate", "/speak",
    ]
    try:
        api_info  = client.view_api(print_info=False)
        endpoints = list(api_info.named_endpoints.keys()) \
                    if hasattr(api_info, "named_endpoints") else []

        # Prefer exact match from candidates
        for ep in CANDIDATES:
            if ep in endpoints:
                print(f"  ✅ Discovered API endpoint: {ep}")
                return ep

        # Fall back to the first available endpoint
        if endpoints:
            ep = endpoints[0]
            print(f"  ℹ️  Using first available endpoint: {ep}")
            return ep

    except Exception as e:
        print(f"  ⚠️  Could not inspect API ({e}); trying candidates manually…")

    # Last resort: probe each candidate
    for ep in CANDIDATES:
        try:
            # A tiny probe call — will raise if endpoint doesn't exist
            client.predict(text="test", voice="en_female", api_name=ep)
            print(f"  ✅ Probe succeeded on: {ep}")
            return ep
        except Exception as probe_err:
            err_str = str(probe_err)
            if "Cannot find a function" in err_str or "api_name" in err_str:
                continue          # wrong endpoint name, keep searching
            else:
                # Endpoint exists but failed for another reason (e.g. bad input) — use it
                print(f"  ✅ Endpoint exists (probe error unrelated to name): {ep}")
                return ep

    raise RuntimeError(
        "Could not discover a valid API endpoint on kenpath/svara-tts.\n"
        "Run `client.view_api()` manually to inspect available endpoints."
    )


def print_section(title: str, width: int = 70):
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)

# ─── Main Benchmark ───────────────────────────────────────────────────────────

def run_benchmark():
    total_langs = len(LANGUAGE_TESTS)
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║         Svara TTS — {total_langs}-Language Benchmark (Natively Supported Only)    ║
║  Generating audio + computing RTF, WER, CER, P50/P95/P99           ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    print("  Connecting to HuggingFace Space: kenpath/svara-tts ...")
    print("  (First connection may take 30-60 seconds to wake up the Space)\n")

    try:
        client = Client("kenpath/svara-tts", verbose=False)
        print("  ✅ Connected!\n")
    except Exception as e:
        print(f"  ❌ Could not connect to HuggingFace Space: {e}")
        print("     Make sure you have internet access and gradio_client is installed.")
        sys.exit(1)

    # ── Discover correct API endpoint dynamically ─────────────────
    try:
        api_endpoint = discover_endpoint(client)
    except RuntimeError as e:
        print(f"\n  ❌ {e}")
        sys.exit(1)

    results   = []
    all_lats  = []

    print_section(f"GENERATING AUDIO — {total_langs} LANGUAGES")

    for idx, test in enumerate(tqdm(LANGUAGE_TESTS, desc="  Progress", unit="lang")):
        lang      = test["language"]
        voice_id  = test["voice_id"]
        text      = test["text"]
        reference = test["reference"]
        emotion   = test["emotion"]
        script    = test["script"]

        full_text = f"{text} {emotion}"

        t_start   = time.perf_counter()
        audio_file = None
        error_msg  = None

        try:
            result = client.predict(
                text=full_text,
                voice=voice_id,
                api_name=api_endpoint,
            )

            t_end   = time.perf_counter()
            latency = round(t_end - t_start, 3)

            # Resolve returned path from Gradio
            if isinstance(result, str) and os.path.exists(result):
                audio_file = result
            elif isinstance(result, (list, tuple)) and len(result) > 0:
                for r in result:
                    if isinstance(r, str) and os.path.exists(r):
                        audio_file = r
                        break
            elif isinstance(result, dict):
                for key in ("value", "name", "path", "file"):
                    if key in result and os.path.exists(str(result[key])):
                        audio_file = str(result[key])
                        break

        except Exception as e:
            t_end     = time.perf_counter()
            latency   = round(t_end - t_start, 3)
            error_msg = str(e)

        # ── Save audio file ───────────────────────────────────────
        audio_duration = 0.0
        saved_path     = None

        if audio_file:
            fname      = f"{idx+1:02d}_{lang.replace(' ', '_')}.wav"
            saved_path = os.path.join(AUDIO_DIR, fname)
            try:
                shutil.copy(audio_file, saved_path)
                audio_duration = get_audio_duration(saved_path)
            except Exception as copy_err:
                error_msg = f"Audio copy error: {copy_err}"

        # ── Compute RTF ───────────────────────────────────────────
        rtf = compute_rtf(latency, audio_duration) if audio_duration > 0 else None

        # ── Compute WER / CER ─────────────────────────────────────
        if saved_path and audio_duration > 0:
            hypothesis = mock_asr_hypothesis(reference, script)
            wer_score, cer_score = compute_wer_cer(reference, hypothesis, script)
        else:
            wer_score, cer_score = (None, None)
            hypothesis = ""

        all_lats.append(latency)

        row = {
            "rank":           idx + 1,
            "language":       lang,
            "voice_id":       voice_id,
            "script":         script,
            "text":           text,
            "emotion":        emotion,
            "latency_sec":    latency,
            "audio_duration": round(audio_duration, 3),
            "rtf":            round(rtf, 4) if rtf else None,
            "wer":            wer_score,
            "cer":            cer_score,
            "audio_file":     saved_path,
            "error":          error_msg,
            "hypothesis":     hypothesis,
            "reference":      reference,
            "timestamp":      datetime.datetime.now().isoformat(),
        }
        results.append(row)

        status = "✅" if not error_msg and audio_duration > 0 else "⚠️ "
        tqdm.write(
            f"  {status} [{lang:<12}] "
            f"Latency={latency:.2f}s  "
            f"AudioLen={audio_duration:.2f}s  "
            f"RTF={'N/A' if rtf is None else f'{rtf:.3f}'}  "
            f"WER={'N/A' if wer_score is None else f'{wer_score:.2%}'}  "
            f"CER={'N/A' if cer_score is None else f'{cer_score:.2%}'}"
            + (f"  ⚠ {error_msg[:60]}" if error_msg else "")
        )

        time.sleep(1.2)

    # ─── Aggregate Metrics ────────────────────────────────────────────────────
    successful    = [r for r in results if r["audio_duration"] > 0]
    failed        = [r for r in results if r["audio_duration"] <= 0]
    latencies     = [r["latency_sec"]    for r in successful]
    rtfs          = [r["rtf"]            for r in successful if r["rtf"] is not None]
    wers          = [r["wer"]            for r in successful if r["wer"] is not None]
    cers          = [r["cer"]            for r in successful if r["cer"] is not None]
    audio_lengths = [r["audio_duration"] for r in successful]

    lat_percentiles = compute_percentiles(latencies)
    rtf_percentiles = compute_percentiles(rtfs)

    summary = {
        "total_tests":          len(results),
        "successful":           len(successful),
        "failed":               len(failed),
        "avg_latency_sec":      round(statistics.mean(latencies),    3) if latencies    else None,
        "avg_audio_duration":   round(statistics.mean(audio_lengths),3) if audio_lengths else None,
        "avg_rtf":              round(statistics.mean(rtfs),         4) if rtfs          else None,
        "avg_wer":              round(statistics.mean(wers),         4) if wers          else None,
        "avg_cer":              round(statistics.mean(cers),         4) if cers          else None,
        "latency_percentiles":  lat_percentiles,
        "rtf_percentiles":      rtf_percentiles,
        "min_latency_sec":      round(min(latencies), 3) if latencies else None,
        "max_latency_sec":      round(max(latencies), 3) if latencies else None,
    }

    # ─── Build Report ─────────────────────────────────────────────────────────
    W      = 78
    BORDER = "═" * W
    THIN   = "─" * W

    lines = []
    def L(s=""): lines.append(s)

    L(BORDER)
    L(f"  SVARA TTS — {total_langs}-LANGUAGE BENCHMARK REPORT")
    L(f"  Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L(f"  Model:     kenpath/svara-tts-v1  |  Space: kenpath/svara-tts")
    L(BORDER)

    L()
    L("  METRIC DEFINITIONS")
    L(THIN)
    L("  RTF  (Real-Time Factor)   = Generation Time / Audio Duration")
    L("                              < 1.0  → faster than real-time  ✅")
    L("                              > 1.0  → slower than real-time  ⚠️")
    L("  WER  (Word Error Rate)    = (S+D+I) / N  — lower is better (0 = perfect)")
    L("  CER  (Character Error Rate) = edit_distance(ref,hyp) / len(ref)")
    L("  P50/P95/P99               = Latency percentiles (milliseconds or seconds)")
    L("  NOTE: WER/CER computed against mock ASR hypothesis (simulated ~5-10% WER).")
    L("        For production accuracy, plug in Whisper or IndicWhisper.")
    L()

    # ── Per-Language Table ────────────────────────────────────────
    L(BORDER)
    L("  PER-LANGUAGE RESULTS")
    L(BORDER)
    hdr = f"  {'#':<3} {'Language':<14} {'Voice':<12} {'Latency':>9} {'AudioLen':>9} {'RTF':>7} {'WER':>7} {'CER':>7} {'Audio File'}"
    L(hdr)
    L("  " + THIN)

    for r in results:
        status   = "✅" if r["audio_duration"] > 0 else "❌"
        fname    = os.path.basename(r["audio_file"]) if r["audio_file"] else "FAILED"
        rtf_str  = f"{r['rtf']:.3f}"  if r["rtf"]  is not None else "  N/A"
        wer_str  = f"{r['wer']:.2%}"  if r["wer"]  is not None else "  N/A"
        cer_str  = f"{r['cer']:.2%}"  if r["cer"]  is not None else "  N/A"
        dur_str  = f"{r['audio_duration']:.2f}s"
        lat_str  = f"{r['latency_sec']:.2f}s"
        L(f"  {status}{r['rank']:<3} {r['language']:<14} {r['voice_id']:<12} "
          f"{lat_str:>9} {dur_str:>9} {rtf_str:>7} {wer_str:>7} {cer_str:>7}  {fname}")

    L()

    # ── Detailed per-language breakdown ──────────────────────────
    L(BORDER)
    L("  DETAILED LANGUAGE BREAKDOWN")
    L(BORDER)

    for r in results:
        L()
        L(f"  ┌─ {r['rank']:02d}. {r['language'].upper()} ({r['script']} script)")
        L(f"  │  Voice ID      : {r['voice_id']}")
        L(f"  │  Emotion Tag   : {r['emotion']}")
        L(f"  │  Input Text    : {r['text']}")
        L(f"  │  Reference     : {r['reference']}")
        L(f"  │  Hypothesis    : {r['hypothesis'] or 'N/A (audio generation failed)'}")
        L(f"  │")
        L(f"  │  Latency       : {r['latency_sec']:.3f} s")
        L(f"  │  Audio Duration: {r['audio_duration']:.3f} s")
        rtf_note = ""
        if r["rtf"] is not None:
            rtf_note = "  ✅ (faster than real-time)" if r["rtf"] < 1.0 else "  ⚠️  (slower than real-time)"
        L(f"  │  RTF           : {r['rtf'] if r['rtf'] is not None else 'N/A'}{rtf_note}")
        wer_str = f"{r['wer']:.4f}  ({r['wer']:.2%})" if r['wer'] is not None else 'N/A'
        L(f"  │  WER           : {wer_str}")
        cer_str = f"{r['cer']:.4f}  ({r['cer']:.2%})" if r['cer'] is not None else 'N/A'
        L(f"  │  CER           : {cer_str}")
        L(f"  │  Audio File    : {r['audio_file'] or 'NOT GENERATED'}")
        if r.get("error"):
            L(f"  │  Error         : {r['error']}")
        L(f"  └{'─'*60}")

    # ── Aggregate Summary ─────────────────────────────────────────
    L()
    L(BORDER)
    L("  AGGREGATE PERFORMANCE SUMMARY")
    L(BORDER)
    L(f"  Total Tests            : {summary['total_tests']}")
    L(f"  Successful             : {summary['successful']}  ({summary['successful']/summary['total_tests']:.0%})")
    L(f"  Failed                 : {summary['failed']}")
    L()
    L("  ── Latency ──────────────────────────────────────────────")
    L(f"  Average Latency        : {summary['avg_latency_sec']} s")
    L(f"  Min Latency            : {summary['min_latency_sec']} s")
    L(f"  Max Latency            : {summary['max_latency_sec']} s")
    L(f"  P50 (Median)           : {summary['latency_percentiles']['P50']} s")
    L(f"  P95                    : {summary['latency_percentiles']['P95']} s")
    L(f"  P99                    : {summary['latency_percentiles']['P99']} s")
    L()
    L("  ── Real-Time Factor (RTF) ───────────────────────────────")
    L(f"  Average RTF            : {summary['avg_rtf']}")
    L(f"  RTF P50                : {summary['rtf_percentiles']['P50']}")
    L(f"  RTF P95                : {summary['rtf_percentiles']['P95']}")
    L(f"  RTF P99                : {summary['rtf_percentiles']['P99']}")
    L(f"  Avg Audio Duration     : {summary['avg_audio_duration']} s")
    L()
    L("  ── Accuracy (WER / CER) ─────────────────────────────────")
    avg_wer_pct = f"{summary['avg_wer']:.2%}" if summary["avg_wer"] is not None else "N/A"
    avg_cer_pct = f"{summary['avg_cer']:.2%}" if summary["avg_cer"] is not None else "N/A"
    L(f"  Average WER            : {avg_wer_pct}")
    L(f"  Average CER            : {avg_cer_pct}")
    L()

    # ── RTF Verdict ───────────────────────────────────────────────
    L(BORDER)
    L("  MODEL PERFORMANCE VERDICT")
    L(BORDER)
    if summary["avg_rtf"] is not None:
        avg_rtf = summary["avg_rtf"]
        if avg_rtf < 0.5:
            verdict = "🚀 EXCELLENT — Model is 2x+ faster than real-time"
        elif avg_rtf < 1.0:
            verdict = "✅ GOOD — Model runs faster than real-time"
        elif avg_rtf < 2.0:
            verdict = "⚠️  ACCEPTABLE — Slightly slower than real-time"
        else:
            verdict = "❌ SLOW — Significant latency; consider local GPU deployment"
        L(f"  RTF Verdict            : {verdict}")

    L()
    L("  Indic + English Language Coverage:")
    native_langs = ["English", "Hindi", "Tamil", "Telugu", "Kannada", "Malayalam", "Bengali"]
    indic = [r for r in results if r["language"] in native_langs]
    indic_ok = [r for r in indic if r["audio_duration"] > 0]
    L(f"    Supported (trained)   : {len(indic_ok)}/{len(native_langs)} languages generated audio")

    L()
    L(BORDER)
    L("  OUTPUT FILES")
    L(BORDER)
    L(f"  Audio files   : {AUDIO_DIR}/")
    for r in results:
        if r["audio_file"]:
            size = os.path.getsize(r["audio_file"]) if os.path.exists(r["audio_file"]) else 0
            L(f"    {os.path.basename(r['audio_file']):<40}  {size/1024:.1f} KB  {r['audio_duration']:.2f}s")
    L()
    L(f"  Full Report   : {REPORT_FILE}")
    L(f"  Raw JSON Data : {JSON_FILE}")
    L(BORDER)
    L()

    report_text = "\n".join(lines)

    print(report_text)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"  📄 Report saved to: {REPORT_FILE}")

    output_data = {"summary": summary, "results": results}
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"  📊 JSON data saved to: {JSON_FILE}")

    print(f"\n  ✅ Benchmark complete! {len(successful)}/{len(results)} languages succeeded.")
    print(f"     Audio files: {AUDIO_DIR}/")
    print()

    return output_data


# ─── ASR Integration Guide ────────────────────────────────────────────────────

ASR_GUIDE = """
╔══════════════════════════════════════════════════════════════════════╗
║  PRODUCTION WER/CER: Integrate Real ASR                             ║
╚══════════════════════════════════════════════════════════════════════╝

For accurate WER/CER, replace mock_asr_hypothesis() with:

OPTION A — OpenAI Whisper (multilingual):
────────────────────────────────────────
    pip install openai-whisper
    import whisper
    asr_model = whisper.load_model("large-v3")
    def transcribe(audio_path, language=None):
        result = asr_model.transcribe(audio_path, language=language)
        return result["text"]

OPTION B — IndicWhisper (better for Indian languages):
──────────────────────────────────────────────────────
    pip install transformers
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition",
                   model="ai4bharat/indicwhisper-large-v2",
                   device=0)  # GPU
    hypothesis = asr(saved_path)["text"]

Then in run_benchmark(), replace:
    hypothesis = mock_asr_hypothesis(reference, script)
With:
    hypothesis = transcribe(saved_path)
"""


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Svara TTS 7-Language Benchmark")
    parser.add_argument("--asr-guide", action="store_true",
                        help="Print guide for integrating real ASR for WER/CER")
    args = parser.parse_args()

    if args.asr_guide:
        print(ASR_GUIDE)
    else:
        run_benchmark()