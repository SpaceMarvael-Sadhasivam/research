"""
LID -> STT routing pipeline.

Flow per audio file:
  1. Convert mp3 -> wav 16k mono
  2. Run ECAPA VoxLingua107 LID
  3. If Tamil  -> IndicConformer (ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large)
     If English -> Deepgram (DEEPGRAM_API_KEY env var)
  4. Print result to terminal.

Reference audio:
  audio/Communication_clarifiaction_Notes_part_0.mp3
  audio/Communication_clarifiaction_Notes_part_3.mp3
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

# Force UTF-8 on Windows console so unicode (arrows, bars, non-ASCII transcripts) print
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# Windows symlink workaround for speechbrain 0.5.x: SB calls Path.symlink_to in
# pretrained/fetching.py, which raises WinError 1314 without admin / dev mode.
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


HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE / "audio"
TMP_DIR = HERE / "_tmp_wav"
TMP_DIR.mkdir(exist_ok=True)
SAVE_DIR = HERE / "model_cache"

LID_MODEL_ID = "speechbrain/lang-id-voxlingua107-ecapa"
# Multilingual IndicConformer covers Tamil and avoids the per-language gated repos.
# Override with INDIC_MODEL_ID env var to force a different IndicConformer checkpoint.
INDIC_MODEL_ID = os.environ.get(
    "INDIC_MODEL_ID",
    "ai4bharat/indic-conformer-600m-multilingual",
)
INDIC_DECODER = "rnnt"  # or "ctc"

# Files to process
TARGET_FILES = [
    AUDIO_DIR / "en_1.mp3",
    AUDIO_DIR / "ta_1.mp3",
]


# Terminal colors
RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
PURPLE = "\033[35m"
DIM = "\033[2m"


def to_wav_16k(src: Path) -> Path:
    dst = TMP_DIR / (src.stem + ".wav")
    if not dst.exists():
        y, _ = librosa.load(str(src), sr=16000, mono=True)
        sf.write(str(dst), y, 16000)
    return dst


def load_lid(device: str) -> EncoderClassifier:
    print(f"{YELLOW}[LID ] Loading {LID_MODEL_ID} on {device}...{RESET}", flush=True)
    t0 = time.perf_counter()
    classifier = EncoderClassifier.from_hparams(
        source=LID_MODEL_ID,
        savedir=str(SAVE_DIR),
        run_opts={"device": device},
    )
    print(f"{GREEN}[LID ] Loaded in {time.perf_counter() - t0:.2f}s{RESET}", flush=True)
    return classifier


def detect_language(classifier: EncoderClassifier, wav_path: Path):
    t0 = time.perf_counter()
    out_prob, score, index, text_lab = classifier.classify_file(str(wav_path))
    dt = time.perf_counter() - t0
    label = text_lab[0] if isinstance(text_lab, list) else str(text_lab)
    iso2 = label.split(":")[0].strip().lower()
    conf = float(torch.exp(score).item()) if hasattr(score, "item") else float(score)
    return iso2, label, conf, dt


# IndicConformer (Tamil) ------------------------------------------------------
# AI4Bharat ships indic-conformer-600m-multilingual as ONNX/TorchScript with a custom
# loader (model_onnx.py / model_ts.py) — load via transformers AutoModel(trust_remote_code=True),
# not via NeMo. Inference signature is: model(wav_tensor, lang_iso2, "rnnt"|"ctc") -> str.
_indic_model = None


def _hf_login_if_token():
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
    )
    if hf_token:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
        try:
            from huggingface_hub import login as _hf_login
            _hf_login(token=hf_token, add_to_git_credential=False)
        except Exception:
            pass


def load_indic(device: str):
    global _indic_model
    if _indic_model is not None:
        return _indic_model
    print(f"{YELLOW}[STT ] Loading IndicConformer ({INDIC_MODEL_ID})...{RESET}", flush=True)
    _hf_login_if_token()
    from transformers import AutoModel
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(INDIC_MODEL_ID, trust_remote_code=True)
    _indic_model = model
    print(f"{GREEN}[STT ] IndicConformer ready in {time.perf_counter() - t0:.2f}s{RESET}", flush=True)
    return _indic_model


def transcribe_indic(wav_path: Path, lang_iso2: str = "ta") -> tuple[str, float]:
    model = load_indic("cpu")
    import torchaudio
    wav, sr = torchaudio.load(str(wav_path))
    wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(wav)

    t0 = time.perf_counter()
    out = model(wav, lang_iso2, INDIC_DECODER)
    dt = time.perf_counter() - t0

    # Output may be str or list[str]
    if isinstance(out, list):
        out = out[0] if out else ""
    if hasattr(out, "text"):
        out = out.text
    return str(out).strip(), dt


# Deepgram (English) ----------------------------------------------------------
def transcribe_deepgram(wav_path: Path) -> tuple[str, float]:
    api_key = os.environ.get("DEEPGRAM_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPGRAM_API_KEY environment variable is not set.")

    # deepgram-sdk 7.x uses a generated client. transcribe_file takes raw bytes
    # via the `request` kwarg and option fields directly as kwargs (no Options class).
    # Default httpx timeout (60s) is too short for multi-MB uploads on slow links —
    # bump it via request_options.
    from deepgram import DeepgramClient
    from deepgram.core.request_options import RequestOptions

    dg = DeepgramClient(api_key=api_key)
    with open(wav_path, "rb") as fh:
        audio_bytes = fh.read()

    t0 = time.perf_counter()
    response = dg.listen.v1.media.transcribe_file(
        request=audio_bytes,
        model="nova-3",
        language="en",
        smart_format=True,
        punctuate=True,
        request_options=RequestOptions(timeout_in_seconds=300),
    )
    dt = time.perf_counter() - t0

    transcript = ""
    try:
        transcript = response.results.channels[0].alternatives[0].transcript or ""
    except Exception:
        pass
    return transcript.strip(), dt


# Pipeline --------------------------------------------------------------------
def process_file(classifier: EncoderClassifier, mp3_path: Path, device: str) -> dict:
    print(f"\n{BOLD}{CYAN}━━━ {mp3_path.name} ━━━{RESET}")
    if not mp3_path.exists():
        print(f"{RED}[ERR ] File not found: {mp3_path}{RESET}")
        return {"file": mp3_path.name, "error": "missing"}

    wav = to_wav_16k(mp3_path)
    print(f"{DIM}[PREP] wav: {wav.name}{RESET}")

    iso2, raw_label, conf, lid_dt = detect_language(classifier, wav)
    bar_filled = int(conf * 20)
    bar = "█" * bar_filled + "░" * (20 - bar_filled)
    print(f"{PURPLE}[LID ] {raw_label:<22} {bar} {conf:.2%}  ({lid_dt:.2f}s){RESET}")

    result = {
        "file": mp3_path.name,
        "lid_label": raw_label,
        "lid_iso2": iso2,
        "lid_confidence": conf,
        "lid_seconds": lid_dt,
    }

    if iso2 == "ta":
        print(f"{CYAN}[ROUT] Tamil → IndicConformer{RESET}")
        try:
            text, stt_dt = transcribe_indic(wav, "ta")
            result["stt_engine"] = "IndicConformer"
            result["transcript"] = text
            result["stt_seconds"] = stt_dt
            print(f"{GREEN}[STT ] {text}{RESET}")
            print(f"{DIM}[STT ] inference: {stt_dt:.2f}s{RESET}")
        except Exception as e:
            print(f"{RED}[STT ] IndicConformer failed: {e}{RESET}")
            result["stt_engine"] = "IndicConformer"
            result["error"] = str(e)
    elif iso2 == "en":
        print(f"{CYAN}[ROUT] English → Deepgram{RESET}")
        try:
            text, stt_dt = transcribe_deepgram(wav)
            result["stt_engine"] = "Deepgram"
            result["transcript"] = text
            result["stt_seconds"] = stt_dt
            print(f"{GREEN}[STT ] {text}{RESET}")
            print(f"{DIM}[STT ] inference: {stt_dt:.2f}s{RESET}")
        except Exception as e:
            print(f"{RED}[STT ] Deepgram failed: {e}{RESET}")
            result["stt_engine"] = "Deepgram"
            result["error"] = str(e)
    else:
        print(f"{YELLOW}[ROUT] Detected '{iso2}' — no STT mapped (only ta/en in this pipeline){RESET}")
        result["stt_engine"] = None

    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{BOLD}LID → STT pipeline  |  device={device}{RESET}")

    classifier = load_lid(device)

    results = []
    for mp3 in TARGET_FILES:
        results.append(process_file(classifier, mp3, device))

    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{BOLD}  SUMMARY{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}")
    for r in results:
        line = f"  {r.get('file', '?'):<55}"
        if r.get("error") and "transcript" not in r:
            line += f" {RED}ERROR: {r['error']}{RESET}"
        else:
            engine = r.get("stt_engine") or "-"
            label = r.get("lid_label", "?")
            line += f" [{label}] via {engine}"
        print(line)
        if r.get("transcript"):
            print(f"    {DIM}{r['transcript'][:200]}{'…' if len(r['transcript']) > 200 else ''}{RESET}")

    out_path = HERE / "outputs" / "lid_stt_pipeline.json"
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"device": device, "results": results}, fh, indent=2, ensure_ascii=False)
    print(f"\n{DIM}Saved: {out_path}{RESET}")


if __name__ == "__main__":
    sys.exit(main())
