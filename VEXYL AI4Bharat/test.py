import os
import time
import json
import numpy as np
import soundfile as sf
import torch
from jiwer import wer, cer

from fairseq.checkpoint_utils import load_model_ensemble_and_task
from fairseq.data.data_utils import post_process


# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "model.pt"  # downloaded checkpoint
DATA_DIR = "test_audio"
GROUND_TRUTH = "ground_truth.json"


# -----------------------------
# LOAD MODEL
# -----------------------------
print("[INFO] Loading AI4Bharat model...")

models, cfg, task = load_model_ensemble_and_task([MODEL_PATH])
model = models[0]
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


# -----------------------------
# LOAD GROUND TRUTH
# -----------------------------
if os.path.exists(GROUND_TRUTH):
    with open(GROUND_TRUTH, "r", encoding="utf-8") as f:
        gt = json.load(f)
else:
    gt = {}


# -----------------------------
# PROCESS AUDIO
# -----------------------------
latencies = []
results = []

for lang in os.listdir(DATA_DIR):
    lang_path = os.path.join(DATA_DIR, lang)

    if not os.path.isdir(lang_path):
        continue

    for file in os.listdir(lang_path):
        if not file.endswith(".wav"):
            continue

        path = os.path.join(lang_path, file)
        key = f"{lang}/{file}"

        audio, sr = sf.read(path)

        if sr != 16000:
            print(f"[SKIP] {key} not 16kHz")
            continue

        wav = torch.tensor(audio).float().to(device)

        start = time.time()

        with torch.no_grad():
            sample = {"net_input": {"source": wav.unsqueeze(0)}}
            hypo = task.inference_step(None, [model], sample)
            pred = task.target_dictionary.string(hypo[0][0]["tokens"])

        end = time.time()

        latency = end - start
        duration = len(audio) / 16000
        rtf = latency / duration

        latencies.append(latency)

        ref = gt.get(key, None)

        if ref:
            w = wer(ref, pred)
            c = cer(ref, pred)
        else:
            w, c = None, None

        print(f"{key}")
        print(f"  Pred: {pred}")
        print(f"  Latency: {latency:.3f}s | RTF: {rtf:.3f}")

        results.append({
            "file": key,
            "prediction": pred,
            "latency": latency,
            "rtf": rtf,
            "wer": w,
            "cer": c
        })


# -----------------------------
# METRICS
# -----------------------------
latencies = np.array(latencies)

print("\n==== FINAL ====")
print(f"P50: {np.percentile(latencies,50):.3f}")
print(f"P95: {np.percentile(latencies,95):.3f}")
print(f"P99: {np.percentile(latencies,99):.3f}")