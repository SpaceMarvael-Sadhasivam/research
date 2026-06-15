"""Run speechbrain/lang-id-voxlingua107-ecapa on ../audio/*.mp3.

Writes outputs/results.json with top-1 language + softmax confidence + latency per file.
"""
import json
import shutil
import time
from pathlib import Path

# Windows symlink workaround for speechbrain 0.5.x: SB unconditionally calls
# Path.symlink_to in pretrained/fetching.py, which raises WinError 1314 without
# admin / dev mode. Replace with a copy fallback before importing SB.
def _symlink_to_copy(self, target, _target_is_directory=False):
    target_p = Path(target).absolute()
    if self.absolute() == target_p:
        return
    if self.exists() or self.is_symlink():
        self.unlink()
    if target_p.is_dir():
        shutil.copytree(target_p, self)
    else:
        shutil.copy2(target_p, self)


Path.symlink_to = _symlink_to_copy

import librosa  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from speechbrain.pretrained import EncoderClassifier  # noqa: E402

MODEL_ID = "speechbrain/lang-id-voxlingua107-ecapa"

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AUDIO_DIR = REPO / "audio"
OUT_DIR = HERE / "outputs"
OUT_DIR.mkdir(exist_ok=True)
TMP_DIR = HERE / "_tmp_wav"
TMP_DIR.mkdir(exist_ok=True)
SAVE_DIR = HERE / "model_cache"


def to_wav_16k(src: Path) -> Path:
    dst = TMP_DIR / (src.stem + ".wav")
    if not dst.exists():
        y, _ = librosa.load(str(src), sr=16000, mono=True)
        sf.write(str(dst), y, 16000)
    return dst


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model: {MODEL_ID} on {device}")
    t_load = time.perf_counter()
    classifier = EncoderClassifier.from_hparams(
        source=MODEL_ID,
        savedir=str(SAVE_DIR),
        run_opts={"device": device},
    )
    load_seconds = time.perf_counter() - t_load
    print(f"  loaded in {load_seconds:.2f}s")

    audio_files = sorted((AUDIO_DIR / "labeled").glob("*.mp3"))
    if not audio_files:
        raise SystemExit(f"No mp3s found in {AUDIO_DIR / 'labeled'}")

    results = []
    for f in audio_files:
        wav = to_wav_16k(f)
        t0 = time.perf_counter()
        out_prob, score, index, text_lab = classifier.classify_file(str(wav))
        dt = time.perf_counter() - t0
        label = text_lab[0] if isinstance(text_lab, list) else str(text_lab)
        # score is log-prob in SpeechBrain LID
        conf = float(torch.exp(score).item()) if hasattr(score, "item") else float(score)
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
