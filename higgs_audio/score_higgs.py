import torch
import time
import numpy as np
import os
import soundfile as sf

from transformers import VitsModel, AutoTokenizer

# =========================
# CONFIG
# =========================
OUTPUT_DIR = "output_tts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

RUNS = 20
WARMUP = 3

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
# MULTI PROMPT DATASET
# =========================
samples = {
    "en": [
        "The quick brown fox jumps over the lazy dog.",
        "AI is transforming the world rapidly.",
        "Call me at 9:30 tomorrow.",
    ],
    "hi": [
        "आज का मौसम बहुत अच्छा है।",
        "मुझे तकनीक में बहुत रुचि है।",
    ],
    "ta": [
        "இன்று வானிலை மிகவும் நல்லது.",
        "எனக்கு தொழில்நுட்பத்தில் ஆர்வம் உள்ளது.",
    ],
    "es": [
        "La inteligencia artificial está cambiando el mundo.",
        "Por favor llámame mañana.",
    ]
}

# =========================
# BENCHMARK FUNCTION
# =========================
def benchmark_model(lang, texts):
    print(f"\n🚀 Benchmarking: {lang}")

    tokenizer = AutoTokenizer.from_pretrained(models[lang])
    model = VitsModel.from_pretrained(models[lang]).to(device)

    latencies = []
    audio_durations = []

    # Warmup
    for _ in range(WARMUP):
        inputs = tokenizer(texts[0], return_tensors="pt").to(device)
        with torch.no_grad():
            _ = model(**inputs).waveform

    # Actual runs
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(device)

        for _ in range(RUNS):
            start = time.time()

            with torch.no_grad():
                output = model(**inputs).waveform

            if device == "cuda":
                torch.cuda.synchronize()

            end = time.time()
            latency = end - start
            latencies.append(latency)

            # audio duration
            audio = output.squeeze().cpu().numpy()
            duration = len(audio) / model.config.sampling_rate
            audio_durations.append(duration)

    latencies = np.array(latencies)
    audio_durations = np.array(audio_durations)

    # =========================
    # METRICS
    # =========================
    rtf = (latencies / audio_durations).mean()
    throughput = len(latencies) / latencies.sum()

    results = {
        "mean": latencies.mean(),
        "p50": np.percentile(latencies, 50),
        "p95": np.percentile(latencies, 95),
        "p99": np.percentile(latencies, 99),
        "p999": np.percentile(latencies, 99.9),
        "rtf": rtf,
        "throughput": throughput,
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

    # =========================
    # FINAL OUTPUT
    # =========================
    print("\n==============================")
    print("FINAL RESULTS")
    print("==============================")

    for lang, r in all_results.items():
        print(f"\nLanguage: {lang}")
        print(f"Mean Latency : {r['mean']:.3f}s")
        print(f"P50          : {r['p50']:.3f}s")
        print(f"P95          : {r['p95']:.3f}s")
        print(f"P99          : {r['p99']:.3f}s")
        print(f"P999         : {r['p999']:.3f}s")
        print(f"RTF          : {r['rtf']:.3f}")
        print(f"Throughput   : {r['throughput']:.2f} req/sec")