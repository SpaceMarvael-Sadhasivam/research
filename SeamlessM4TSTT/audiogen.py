"""
Script 1: Download a long Tamil-English hybrid (Tanglish) audio file for testing.
Uses Mozilla Common Voice Tamil dataset via Hugging Face (open, no login needed).
Falls back to TTS synthesis if download fails.
"""

import os
import sys
import random
import time
import urllib.request

# ─── Install dependencies ────────────────────────────────────────────────────
def install(pkg):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

print("📦 Installing dependencies...")
for pkg in ["datasets", "soundfile", "numpy", "pydub", "tqdm"]:
    install(pkg)

import numpy as np
import soundfile as sf
from tqdm import tqdm

OUTPUT_AUDIO = "test_audio_tanglish.wav"
TARGET_DURATION_SEC = 35  # ~35 seconds of audio

# ─── Option A: Build from Mozilla Common Voice (Tamil) ───────────────────────
def try_huggingface_common_voice():
    """
    Download Tamil audio clips from Mozilla Common Voice (Tamil) via HF datasets.
    Concatenates multiple clips to reach ~35 seconds.
    """
    try:
        from datasets import load_dataset
        print("\n🌐 Attempting to load Mozilla Common Voice Tamil from HuggingFace...")
        print("   (This will stream — no large download needed)")

        ds = load_dataset(
            "mozilla-foundation/common_voice_17_0",
            "ta",
            split="test",
            streaming=True,
            trust_remote_code=True,
        )

        clips = []
        total_dur = 0.0
        sample_rate = 16000

        for sample in tqdm(ds, desc="Collecting Tamil clips", unit="clip"):
            audio = sample["audio"]
            arr = np.array(audio["array"], dtype=np.float32)
            sr = audio["sampling_rate"]

            # Resample to 16kHz if needed
            if sr != sample_rate:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(sample_rate, sr)
                arr = resample_poly(arr, sample_rate // g, sr // g).astype(np.float32)

            clips.append(arr)
            total_dur += len(arr) / sample_rate

            if total_dur >= TARGET_DURATION_SEC:
                break

        if total_dur < 5:
            raise ValueError("Not enough audio collected.")

        combined = np.concatenate(clips, axis=0)

        # Normalize
        combined = combined / (np.max(np.abs(combined)) + 1e-9)

        sf.write(OUTPUT_AUDIO, combined, sample_rate)
        print(f"\n✅ Saved: {OUTPUT_AUDIO}")
        print(f"   Duration  : {len(combined)/sample_rate:.2f} seconds")
        print(f"   Sample rate: {sample_rate} Hz")
        print(f"   Clips used : {len(clips)}")
        return True

    except Exception as e:
        print(f"⚠️  HuggingFace method failed: {e}")
        return False


# ─── Option B: TTS-based Tanglish synthesis ──────────────────────────────────
def build_tts_tanglish_audio():
    """
    Synthesise a Tamil-English (Tanglish) audio using gTTS.
    Repeats several Tanglish sentences to reach ~35 sec.
    """
    print("\n🔊 Building Tanglish TTS audio (fallback)...")
    install("gtts")
    install("pydub")

    from gtts import gTTS
    from pydub import AudioSegment
    import io

    # Tanglish sentences (mix of Tamil words + English words)
    tanglish_sentences = [
        "என்னோட phone la battery problem இருக்கு, charge ஆகவே மாட்டேங்குது.",
        "Today meeting cancel ஆச்சு, boss சொன்னார் tomorrow பார்க்கலாம்னு.",
        "அந்த movie super ah இருந்துச்சு, climax scene மட்டும் கொஞ்சம் boring.",
        "நான் office போறதுக்கு முன்னாடி coffee குடிக்காம போகவே மாட்டேன்.",
        "Project deadline next week, ஆனா work இன்னும் fifty percent தான் ஆச்சு.",
        "அவங்க last week resign பண்ணிட்டாங்க, new job Bangalore la join பண்றாங்க.",
        "Traffic romba bad ah இருந்துச்சு, one hour late ah வீட்டுக்கு வந்தேன்.",
        "Weekend plan என்னன்னு கேட்டா, friends கூட beach போகலாம்னு நினைக்கிறேன்.",
        "இந்த laptop slow ah போச்சு, RAM upgrade பண்ணனும்னு நெனைக்கிறேன்.",
        "Exam result இன்னைக்கு வந்துச்சு, நான் எதிர்பார்த்ததை விட better ah வந்துச்சு.",
    ]

    combined = AudioSegment.empty()
    silence = AudioSegment.silent(duration=400)  # 400ms gap between sentences

    for i, sentence in enumerate(tanglish_sentences):
        print(f"   Synthesising sentence {i+1}/{len(tanglish_sentences)}...", end="\r")
        tts = gTTS(text=sentence, lang="ta", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        seg = AudioSegment.from_file(buf, format="mp3")
        combined += seg + silence
        if len(combined) / 1000 >= TARGET_DURATION_SEC:
            break

    # If still short, repeat
    while len(combined) / 1000 < TARGET_DURATION_SEC:
        combined += combined

    combined = combined[:int(TARGET_DURATION_SEC * 1000)]
    combined = combined.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    combined.export(OUTPUT_AUDIO, format="wav")

    dur = len(combined) / 1000
    print(f"\n✅ Saved: {OUTPUT_AUDIO}")
    print(f"   Duration  : {dur:.2f} seconds")
    print(f"   Sample rate: 16000 Hz")
    return True


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  TANGLISH AUDIO DOWNLOADER / GENERATOR")
    print("  Target: ~35 seconds of Tamil-English hybrid audio")
    print("=" * 60)

    success = try_huggingface_common_voice()
    if not success:
        success = build_tts_tanglish_audio()

    if success and os.path.exists(OUTPUT_AUDIO):
        size_kb = os.path.getsize(OUTPUT_AUDIO) / 1024
        print(f"\n📁 File size  : {size_kb:.1f} KB")
        print(f"📍 Saved at   : {os.path.abspath(OUTPUT_AUDIO)}")
        print("\n✅ Audio ready! Run script2_seamless_benchmark.py next.")
    else:
        print("\n❌ Failed to generate audio. Check your internet connection.")
        sys.exit(1)