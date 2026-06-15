"""
Voice Pipeline: LangID-VoxLingua107-ECAPA  →  IndicConformer STT
=================================================================
Flow:
  Mic (live audio)
    → VAD (skip silence)
    → Buffer 2s of speech
    → ECAPA LID  →  detect language (ta / hi / en / te / kn ...)
    → Lock language once confidence >= threshold
    → IndicConformer RNNT  →  transcribe chunk
    → Print partial + running transcript

Requirements:
    pip install speechbrain transformers torch torchaudio
    pip install pyaudio soundfile numpy
    pip install nemo_toolkit[asr]          # for IndicConformer
    pip install webrtcvad                  # lightweight VAD

Run:
    python voice_lid_stt.py
    python voice_lid_stt.py --lang ta      # skip LID, force Tamil
    python voice_lid_stt.py --chunk 2.0    # change chunk size (seconds)
    python voice_lid_stt.py --threshold 0.75
"""

import argparse
import os
import queue
import sys
import tempfile
import threading
import time
import wave

import numpy as np
import soundfile as sf
import torch

# ──────────────────────────────────────────────
# CLI args
# ──────────────────────────────────────────────
parser = argparse.ArgumentParser(description="ECAPA LID + IndicConformer STT")
parser.add_argument("--lang",      type=str,   default=None,  help="Force language (skip LID). e.g. ta, hi, te, kn, ml, mr, en")
parser.add_argument("--chunk",     type=float, default=2.0,   help="Audio chunk size in seconds (default 2.0)")
parser.add_argument("--threshold", type=float, default=0.80,  help="LID confidence threshold to lock language (default 0.80)")
parser.add_argument("--decoder",   type=str,   default="rnnt", choices=["rnnt", "ctc"], help="IndicConformer decoder (default rnnt)")
args = parser.parse_args()

SAMPLE_RATE    = 16000
CHUNK_SECONDS  = args.chunk
CONFIDENCE_THR = args.threshold
FORCED_LANG    = args.lang
DECODER        = args.decoder
OVERLAP_SEC    = 0.3           # overlap between chunks for context

# ──────────────────────────────────────────────
# Language map: ECAPA ISO-639-2 → IndicConformer language_id
# (also covers Whisper-style 2-letter codes as fallback)
# ──────────────────────────────────────────────
ECAPA_TO_INDIC = {
    # Dravidian
    "tam": "ta",   # Tamil
    "tel": "te",   # Telugu
    "kan": "kn",   # Kannada
    "mal": "ml",   # Malayalam
    # Indo-Aryan
    "hin": "hi",   # Hindi
    "ben": "bn",   # Bengali
    "mar": "mr",   # Marathi
    "guj": "gu",   # Gujarati
    "pan": "pa",   # Punjabi
    "urd": "ur",   # Urdu
    "ory": "or",   # Odia
    "asm": "as",   # Assamese
    "mai": "mai",  # Maithili
    "kon": "kok",  # Konkani
    "san": "sa",   # Sanskrit
    "nep": "ne",   # Nepali
    "sin": "si",   # Sinhala (not in IndicConformer but keep for LID display)
    # Other
    "eng": "en",   # English (falls back to Whisper below)
}

# Languages NOT in IndicConformer → use Whisper as fallback STT
WHISPER_FALLBACK_LANGS = {"en", "fr", "de", "es", "zh", "ja", "ko", "ar"}

# IndicConformer model IDs per language
# Uses the multilingual 600M model if language-specific not found
INDIC_MODEL_MAP = {
    "ta":  "ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large",
    "hi":  "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
    "te":  "ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large",
    "kn":  "ai4bharat/indicconformer_stt_kn_hybrid_ctc_rnnt_large",
    "ml":  "ai4bharat/indicconformer_stt_ml_hybrid_ctc_rnnt_large",
    "mr":  "ai4bharat/indicconformer_stt_mr_hybrid_ctc_rnnt_large",
    "bn":  "ai4bharat/indicconformer_stt_bn_hybrid_ctc_rnnt_large",
    "gu":  "ai4bharat/indicconformer_stt_gu_hybrid_ctc_rnnt_large",
    "pa":  "ai4bharat/indicconformer_stt_pa_hybrid_ctc_rnnt_large",
    "ur":  "ai4bharat/indicconformer_stt_ur_hybrid_ctc_rnnt_large",
    "or":  "ai4bharat/indicconformer_stt_or_hybrid_ctc_rnnt_large",
    "as":  "ai4bharat/indicconformer_stt_as_hybrid_ctc_rnnt_large",
    # Multilingual fallback for other Indian languages
    "_multi": "ai4bharat/indic-conformer-600m-multilingual",
}

# ──────────────────────────────────────────────
# Colour helpers (terminal)
# ──────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[36m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
PURPLE = "\033[35m"
DIM    = "\033[2m"

def print_banner():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════════╗
║   ECAPA LID  +  IndicConformer STT  │  Voice Pipeline  ║
╚══════════════════════════════════════════════════════╝{RESET}
  Chunk size  : {CHUNK_SECONDS}s
  LID threshold: {CONFIDENCE_THR}
  Decoder     : {DECODER.upper()}
  Forced lang : {FORCED_LANG or "auto-detect via ECAPA"}
""")

# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────
lid_classifier = None
stt_model      = None
stt_lang_loaded = None   # which language the STT model is currently for
whisper_model  = None

def load_lid_model():
    global lid_classifier
    if lid_classifier is not None:
        return
    print(f"{YELLOW}[LID ] Loading ECAPA VoxLingua107...{RESET}", flush=True)
    from speechbrain.pretrained import EncoderClassifier
    lid_classifier = EncoderClassifier.from_hparams(
        source="speechbrain/lang-id-voxlingua107-ecapa",
        savedir=os.path.join(tempfile.gettempdir(), "ecapa_lid")
    )
    print(f"{GREEN}[LID ] Ready ✓{RESET}", flush=True)


def load_stt_model(lang: str):
    """Load IndicConformer for the given 2-letter language code."""
    global stt_model, stt_lang_loaded

    if stt_lang_loaded == lang and stt_model is not None:
        return  # already loaded

    # Whisper fallback for non-Indic
    if lang in WHISPER_FALLBACK_LANGS:
        load_whisper()
        return

    model_id = INDIC_MODEL_MAP.get(lang, INDIC_MODEL_MAP["_multi"])
    print(f"{YELLOW}[STT ] Loading IndicConformer for '{lang}' ({model_id})...{RESET}", flush=True)

    try:
        import nemo.collections.asr as nemo_asr
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        stt_model = nemo_asr.models.ASRModel.from_pretrained(model_id)
        stt_model.freeze()
        stt_model = stt_model.to(device)
        stt_model.cur_decoder = DECODER
        stt_lang_loaded = lang
        print(f"{GREEN}[STT ] IndicConformer ready ✓  (device: {device}){RESET}", flush=True)
    except Exception as e:
        print(f"{RED}[STT ] IndicConformer load failed: {e}{RESET}")
        print(f"{YELLOW}[STT ] Falling back to Whisper...{RESET}")
        load_whisper()


def load_whisper():
    global whisper_model
    if whisper_model is not None:
        return
    print(f"{YELLOW}[STT ] Loading Whisper large-v3 (fallback)...{RESET}", flush=True)
    import whisper as _whisper
    whisper_model = _whisper.load_model("large-v3")
    print(f"{GREEN}[STT ] Whisper ready ✓{RESET}", flush=True)


# ──────────────────────────────────────────────
# LID inference
# ──────────────────────────────────────────────
def detect_language(audio_np: np.ndarray):
    """
    Returns (indic_lang_code, ecapa_raw_label, confidence_score)
    e.g. ("ta", "tam: Tamil", 0.93)
    """
    audio_tensor = torch.tensor(audio_np).unsqueeze(0).float()
    with torch.no_grad():
        out_probs, score, index, label = lid_classifier.classify_batch(audio_tensor)

    raw_label  = label[0]                          # e.g. "tam: Tamil"
    iso3       = raw_label.split(":")[0].strip()   # e.g. "tam"
    confidence = score[0].exp().item()
    lang_2     = ECAPA_TO_INDIC.get(iso3, iso3[:2].lower())  # best-effort 2-letter

    return lang_2, raw_label, confidence


# ──────────────────────────────────────────────
# STT inference
# ──────────────────────────────────────────────
def transcribe_chunk(audio_np: np.ndarray, lang: str) -> str:
    """Transcribe audio chunk. Returns text string."""
    tmp_path = os.path.join(tempfile.gettempdir(), "lid_stt_chunk.wav")
    sf.write(tmp_path, audio_np, SAMPLE_RATE)

    # IndicConformer path
    if stt_model is not None and stt_lang_loaded == lang:
        try:
            text = stt_model.transcribe(
                [tmp_path],
                batch_size=1,
                language_id=lang
            )[0]
            return text.strip()
        except Exception as e:
            print(f"{RED}[STT ] Inference error: {e}{RESET}")
            return ""

    # Whisper fallback
    if whisper_model is not None:
        try:
            result = whisper_model.transcribe(tmp_path, language=lang)
            return result["text"].strip()
        except Exception as e:
            print(f"{RED}[STT ] Whisper error: {e}{RESET}")
            return ""

    return ""


# ──────────────────────────────────────────────
# Simple energy-based VAD (no extra deps)
# Falls back to webrtcvad if available
# ──────────────────────────────────────────────
def is_speech(audio_np: np.ndarray, energy_threshold: float = 0.002) -> bool:
    """Returns True if chunk contains speech (energy above threshold)."""
    try:
        import webrtcvad
        vad = webrtcvad.Vad(2)
        # webrtcvad needs 16-bit PCM, 10/20/30ms frames
        pcm = (audio_np * 32767).astype(np.int16).tobytes()
        frame_len = int(SAMPLE_RATE * 0.02) * 2  # 20ms frame in bytes
        speech_frames = 0
        total_frames  = 0
        for i in range(0, len(pcm) - frame_len, frame_len):
            frame = pcm[i:i + frame_len]
            if len(frame) == frame_len:
                total_frames += 1
                if vad.is_speech(frame, SAMPLE_RATE):
                    speech_frames += 1
        return (speech_frames / max(total_frames, 1)) > 0.3
    except ImportError:
        # Fallback: simple RMS energy
        rms = np.sqrt(np.mean(audio_np ** 2))
        return rms > energy_threshold


# ──────────────────────────────────────────────
# Mic capture thread
# ──────────────────────────────────────────────
audio_queue   = queue.Queue()
stop_event    = threading.Event()

def mic_capture_thread():
    """Capture mic audio, buffer into chunks, push to queue."""
    import pyaudio
    p = pyaudio.PyAudio()

    # Print available input devices
    print(f"{DIM}[MIC ] Available input devices:{RESET}")
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            print(f"{DIM}         [{i}] {info['name']}{RESET}")

    stream = p.open(
        format=pyaudio.paFloat32,
        channels=1,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=1024
    )
    print(f"{GREEN}[MIC ] Mic stream open ✓{RESET}\n")

    buffer   = []
    overlap  = []  # last OVERLAP_SEC of previous chunk for context

    while not stop_event.is_set():
        try:
            raw = stream.read(1024, exception_on_overflow=False)
            chunk = np.frombuffer(raw, dtype=np.float32)
            buffer.append(chunk)

            total_samples = sum(len(c) for c in buffer)

            if total_samples >= SAMPLE_RATE * CHUNK_SECONDS:
                audio_np = np.concatenate(buffer)

                # Prepend overlap from last chunk for better boundary context
                if len(overlap) > 0:
                    audio_np = np.concatenate([overlap, audio_np])

                audio_queue.put(audio_np.copy())

                # Keep overlap for next chunk
                overlap_len = int(SAMPLE_RATE * OVERLAP_SEC)
                overlap = audio_np[-overlap_len:]
                buffer  = []

        except Exception as e:
            print(f"{RED}[MIC ] Error: {e}{RESET}")
            break

    stream.stop_stream()
    stream.close()
    p.terminate()
    print(f"{DIM}[MIC ] Stream closed.{RESET}")


# ──────────────────────────────────────────────
# Main pipeline thread
# ──────────────────────────────────────────────
def pipeline_thread():
    """Consume audio chunks: run LID → STT → print."""
    locked_lang      = FORCED_LANG      # None = auto-detect
    full_transcript  = []
    lid_attempts     = 0
    max_lid_attempts = 5  # after this many low-confidence chunks, pick best anyway

    # If language forced, load STT immediately
    if locked_lang:
        print(f"{CYAN}[LID ] Language forced: {locked_lang}{RESET}\n")
        load_stt_model(locked_lang)
    else:
        load_lid_model()

    print(f"{BOLD}{'─'*56}{RESET}")
    print(f"{BOLD}  Speak now... (Ctrl+C to stop){RESET}")
    print(f"{BOLD}{'─'*56}{RESET}\n")

    best_lang       = None
    best_confidence = 0.0

    while not stop_event.is_set():
        try:
            audio_np = audio_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        # ── VAD check ──────────────────────────────────
        if not is_speech(audio_np):
            print(f"{DIM}[VAD ] Silence detected, skipping chunk{RESET}")
            continue

        # ── LID phase (skip if language locked) ────────
        if locked_lang is None:
            lang_2, raw_label, confidence = detect_language(audio_np)
            lid_attempts += 1

            bar_filled = int(confidence * 20)
            bar = "█" * bar_filled + "░" * (20 - bar_filled)
            print(f"{PURPLE}[LID ] {raw_label:<30} conf: {bar} {confidence:.1%}{RESET}")

            if confidence > best_confidence:
                best_confidence = confidence
                best_lang       = lang_2

            if confidence >= CONFIDENCE_THR:
                locked_lang = lang_2
                print(f"\n{GREEN}{BOLD}[LID ] ✅ Language LOCKED → {raw_label} ({locked_lang}) @ {confidence:.1%}{RESET}\n")
                load_stt_model(locked_lang)

            elif lid_attempts >= max_lid_attempts:
                # Ran out of attempts, use best seen so far
                locked_lang = best_lang
                print(f"\n{YELLOW}[LID ] ⚠️  Max attempts reached. Using best guess → {locked_lang} ({best_confidence:.1%}){RESET}\n")
                load_stt_model(locked_lang)

            else:
                # Not confident yet — accumulate more audio
                print(f"{DIM}[LID ] Confidence too low, accumulating more audio... ({lid_attempts}/{max_lid_attempts}){RESET}")
                continue

        # ── STT phase ──────────────────────────────────
        if stt_model is None and whisper_model is None:
            print(f"{YELLOW}[STT ] Model still loading, please wait...{RESET}")
            continue

        t0   = time.time()
        text = transcribe_chunk(audio_np, locked_lang)
        elapsed = time.time() - t0

        if text:
            full_transcript.append(text)
            print(f"{GREEN}[STT ] {text}{RESET}  {DIM}({elapsed:.2f}s){RESET}")
            print(f"{DIM}[ALL ] {''.join(full_transcript)}{RESET}\n")
        else:
            print(f"{DIM}[STT ] (empty output for this chunk){RESET}")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
def main():
    print_banner()

    # Check pyaudio
    try:
        import pyaudio
    except ImportError:
        print(f"{RED}pyaudio not installed. Run: pip install pyaudio{RESET}")
        sys.exit(1)

    # Check speechbrain (for LID)
    if FORCED_LANG is None:
        try:
            import speechbrain
        except ImportError:
            print(f"{RED}speechbrain not installed. Run: pip install speechbrain{RESET}")
            sys.exit(1)

    # Check NeMo
    try:
        import nemo
    except ImportError:
        print(f"{YELLOW}[WARN] nemo_toolkit not installed. IndicConformer unavailable.")
        print(f"       Will fall back to Whisper if available.")
        print(f"       To install: pip install nemo_toolkit[asr]{RESET}\n")

    # Start threads
    t_mic      = threading.Thread(target=mic_capture_thread, daemon=True)
    t_pipeline = threading.Thread(target=pipeline_thread,    daemon=True)

    t_mic.start()
    t_pipeline.start()

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print(f"\n{YELLOW}[MAIN] Stopping...{RESET}")
        stop_event.set()
        t_mic.join(timeout=3)
        t_pipeline.join(timeout=3)
        print(f"{GREEN}[MAIN] Done. Goodbye!{RESET}")


if __name__ == "__main__":
    main()