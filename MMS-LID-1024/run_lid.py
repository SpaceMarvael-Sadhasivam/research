"""Run facebook/mms-lid-1024 on ../audio/*.mp3.

Writes outputs/results.json with top-1 language + softmax confidence + latency per file.
"""
import json
import time
from pathlib import Path

import librosa
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

MODEL_ID = "facebook/mms-lid-1024"

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AUDIO_DIR = REPO / "audio"
OUT_DIR = HERE / "outputs"
OUT_DIR.mkdir(exist_ok=True)
CACHE_DIR = HERE / "model_cache"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model: {MODEL_ID} on {device}")
    t_load = time.perf_counter()
    feat = AutoFeatureExtractor.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
    model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR)).to(device)
    model.eval()
    load_seconds = time.perf_counter() - t_load
    print(f"  loaded in {load_seconds:.2f}s")

    audio_files = sorted((AUDIO_DIR / "labeled").glob("*.mp3"))
    if not audio_files:
        raise SystemExit(f"No mp3s found in {AUDIO_DIR / 'labeled'}")

    results = []
    for f in audio_files:
        y, _ = librosa.load(str(f), sr=16000, mono=True)
        inputs = feat(y, sampling_rate=16000, return_tensors="pt").to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        top_idx = int(probs.argmax().item())
        conf = float(probs[top_idx].item())
        label = model.config.id2label[top_idx]
        dt = time.perf_counter() - t0
        rel = f.relative_to(AUDIO_DIR).as_posix()
        results.append({
            "file": rel,
            "model": MODEL_ID,
            "top1_label": label,
            "confidence": conf,
            "inference_seconds": dt,
            "device": device,
        })
        print(f"  {rel}: {label}  p={conf:.4f}  ({dt:.2f}s)")

    out_path = OUT_DIR / "results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"model": MODEL_ID, "device": device, "results": results}, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path}")

    times = [r["inference_seconds"] for r in results]
    if times:
        print()
        print(f"=== Latency summary ({MODEL_ID}, {device}) ===")
        print(f"  model load:  {load_seconds:.3f} s")
        print(f"  min:         {min(times):.3f} s")
        print(f"  mean:        {sum(times) / len(times):.3f} s")
        print(f"  max:         {max(times):.3f} s")


if __name__ == "__main__":
    main()
