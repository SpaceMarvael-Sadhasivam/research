"""
generate_test_audio.py
======================
Generates test audio samples for Kannada, Tamil, and Hindi
using gTTS (Google Text-to-Speech) — no mic or existing audio needed.

Requirements:
    pip install gTTS pydub
    # Optional for playback: pip install playsound

Usage:
    python generate_test_audio.py
    
Output:
    ./test_audio/<lang>_sample_<n>.wav   (WAV, 16kHz mono — ready for STT)
    ./test_audio/ground_truth.json       (reference transcripts for WER/CER)
"""

import os
import json
from pathlib import Path

# ── pip install gTTS pydub ──────────────────────────────────────────────────
try:
    from gtts import gTTS
except ImportError:
    raise SystemExit("Install gTTS first:  pip install gTTS")

try:
    from pydub import AudioSegment
except ImportError:
    raise SystemExit("Install pydub first:  pip install pydub")

# ---------------------------------------------------------------------------
# Reference sentences (ground truth)
# ---------------------------------------------------------------------------
SAMPLES = {
    "kn": {  # Kannada
        "lang_code": "kn",
        "sentences": [
            "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?",                      # Hello, how are you?
            "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ.",                       # Bengaluru is the capital of Karnataka.
            "ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚಳಿಯಾಗಿದೆ.",                    # The weather is very cold today.
            "ಕನ್ನಡ ಒಂದು ಸುಂದರ ಭಾಷೆ.",                           # Kannada is a beautiful language.
            "ನಾನು ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ವ್ಯಾಯಾಮ ಮಾಡುತ್ತೇನೆ.",       # I exercise every morning.
        ],
    },
    "ta": {  # Tamil
        "lang_code": "ta",
        "sentences": [
            "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",           # Hello, how are you?
            "சென்னை தமிழ்நாட்டின் தலைநகரம்.",                    # Chennai is the capital of Tamil Nadu.
            "இன்று வானிலை மிகவும் சூடாக உள்ளது.",                # The weather is very hot today.
            "தமிழ் மொழி மிகவும் பழமையான மொழி.",                  # Tamil is a very ancient language.
            "நான் தினமும் காலையில் உடற்பயிற்சி செய்கிறேன்.",    # I exercise every morning.
        ],
    },
    "hi": {  # Hindi
        "lang_code": "hi",
        "sentences": [
            "नमस्ते, आप कैसे हैं?",                               # Hello, how are you?
            "दिल्ली भारत की राजधानी है।",                         # Delhi is the capital of India.
            "आज मौसम बहुत ठंडा है।",                              # The weather is very cold today.
            "हिंदी एक राष्ट्रीय भाषा है।",                       # Hindi is a national language.
            "मैं हर सुबह व्यायाम करता हूँ।",                     # I exercise every morning.
        ],
    },
}

OUTPUT_DIR = Path("test_audio")
OUTPUT_DIR.mkdir(exist_ok=True)

ground_truth = {}

print("🎙️  Generating test audio samples...\n")

for lang, data in SAMPLES.items():
    lang_dir = OUTPUT_DIR / lang
    lang_dir.mkdir(exist_ok=True)
    ground_truth[lang] = {}

    for i, sentence in enumerate(data["sentences"], start=1):
        mp3_path = lang_dir / f"sample_{i}.mp3"
        wav_path = lang_dir / f"sample_{i}.wav"

        # 1. Generate MP3 via gTTS
        tts = gTTS(text=sentence, lang=data["lang_code"], slow=False)
        tts.save(str(mp3_path))

        # 2. Convert to 16 kHz mono WAV (required by Whisper-based models)
        audio = AudioSegment.from_mp3(str(mp3_path))
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(str(wav_path), format="wav")
        mp3_path.unlink()  # remove intermediate MP3

        ground_truth[lang][str(wav_path)] = sentence
        duration_s = len(audio) / 1000
        print(f"  [{lang.upper()}] sample_{i}.wav  ({duration_s:.1f}s)  ✓")

# Save ground-truth transcripts
gt_path = OUTPUT_DIR / "ground_truth.json"
with open(gt_path, "w", encoding="utf-8") as f:
    json.dump(ground_truth, f, ensure_ascii=False, indent=2)

print(f"\n✅  Audio saved to: {OUTPUT_DIR}/")
print(f"✅  Ground truth saved to: {gt_path}")
print("\nNext step → run:  python stt_benchmark.py")