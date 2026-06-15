import torch
import time
import numpy as np
import os
import soundfile as sf

from transformers import VitsModel, AutoTokenizer
from faster_whisper import WhisperModel
import jiwer

# =========================
# CONFIG
# =========================
OUTPUT_DIR = "output_tts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

RUNS = 5
WARMUP = 2

# =========================
# LOAD WHISPER (ASR)
# =========================
asr_model = WhisperModel("small", device=device)

# =========================
# MODELS
# =========================
models = {
    "en": "facebook/mms-tts-eng",
    "hi": "facebook/mms-tts-hin",
    "ta": "facebook/mms-tts-tam",
    "es": "facebook/mms-tts-spa"
}

# =========================
# DATASET (expand this later)
# =========================
samples = {
    "en": [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is changing the world."
    ],
    "hi": [
        "आज का मौसम बहुत अच्छा है।",
        "मुझे तकनीक में रुचि है।"
    ],
    "ta": [
        "இன்று வானிலை நல்லதாக உள்ளது.",
        "எனக்கு தொழில்நுட்பத்தில் ஆர்வம் உள்ளது."
    ],
    "es": [
        "La inteligencia artificial está cambiando el mundo.",
        "Por favor llámame mañana."
    ]
}

# =========================
# CER FUNCTION
# =========================
def compute_cer(ref, hyp):
    # remove spaces (standard CER practice)
    ref = ref.replace(" ", "")
    hyp = hyp.replace(" ", "")

    # convert to char-level strings
    ref_chars = " ".join(list(ref))
    hyp_chars = " ".join(list(hyp))

    return jiwer.wer(ref_chars, hyp_chars)

# =========================
# BENCHMARK FUNCTION
# =========================
def benchmark_model(lang, texts):
    print(f"\n🚀 Benchmarking: {lang}")

    tokenizer = AutoTokenizer.from_pretrained(models[lang])
    model = VitsModel.from_pretrained(models[lang]).to(device)

    latencies = []
    audio_durations = []
    wers = []
    cers = []

    # Warmup
    for _ in range(WARMUP):
        inputs = tokenizer(texts[0], return_tensors="pt").to(device)
        with torch.no_grad():
            _ = model(**inputs).waveform

    # Run
    for idx, text in enumerate(texts):
        inputs = tokenizer(text, return_tensors="pt").to(device)

        for i in range(RUNS):
            start = time.time()

            with torch.no_grad():
                output = model(**inputs).waveform

            if device == "cuda":
                torch.cuda.synchronize()

            end = time.time()
            latency = end - start
            latencies.append(latency)

        # Save audio
        audio = output.squeeze().cpu().numpy()
        path = os.path.join(OUTPUT_DIR, f"{lang}_{idx}.wav")
        sf.write(path, audio, samplerate=model.config.sampling_rate)

        duration = len(audio) / model.config.sampling_rate
        audio_durations.append(duration)

        # =========================
        # ASR TRANSCRIPTION
        # =========================
        segments, _ = asr_model.transcribe(path)
        predicted = " ".join([seg.text for seg in segments]).strip()

        # =========================
        # WER / CER
        # =========================
        wer = jiwer.wer(text.lower(), predicted.lower())
        cer = compute_cer(text.lower(), predicted.lower())

        wers.append(wer)
        cers.append(cer)

        print(f"[{lang}] REF: {text}")
        print(f"[{lang}] HYP: {predicted}")
        print(f"WER: {wer:.3f}, CER: {cer:.3f}\n")

    latencies = np.array(latencies)
    audio_durations = np.array(audio_durations)

    # =========================
    # METRICS
    # =========================
    rtf = (latencies[:len(audio_durations)] / audio_durations).mean()

    results = {
        "mean_latency": latencies.mean(),
        "p50": np.percentile(latencies, 50),
        "p95": np.percentile(latencies, 95),
        "p99": np.percentile(latencies, 99),
        "rtf": rtf,
        "wer": np.mean(wers),
        "cer": np.mean(cers),
    }

    return results


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    all_results = {}

    for lang, texts in samples.items():
        results = benchmark_model(lang, texts)
        all_results[lang] = results

    print("\n==============================")
    print("FINAL RESULTS")
    print("==============================")

    for lang, r in all_results.items():
        print(f"\nLanguage: {lang}")
        print(f"Latency Mean : {r['mean_latency']:.3f}s")
        print(f"P50          : {r['p50']:.3f}s")
        print(f"P95          : {r['p95']:.3f}s")
        print(f"P99          : {r['p99']:.3f}s")
        print(f"RTF          : {r['rtf']:.3f}")
        print(f"WER          : {r['wer']:.3f}")
        print(f"CER          : {r['cer']:.3f}")