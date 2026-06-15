"""
============================================================
  Chatterbox TTS - Multilingual Test Script
  Languages: Tamil, English, Hindi, Spanish
  By: Resemble AI's chatterbox-tts (v0.1.7)
============================================================

REQUIREMENTS (run once in terminal before this script):
    pip install chatterbox-tts torchaudio soundfile

NOTE:
  - chatterbox-tts (base) is primarily English-focused.
  - For true multilingual support (Tamil, Hindi, Spanish),
    use the multilingual variant via the model API.
  - First run will download model weights (~2-3 GB from HuggingFace).
  - GPU (CUDA) is strongly recommended but CPU will work (slower).
============================================================
"""

import torch
import torchaudio as ta
import soundfile as sf
import os

# ─────────────────────────────────────────────
# STEP 1: Detect device (GPU or CPU)
# ─────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n🔧 Using device: {device.upper()}")
if device == "cpu":
    print("⚠️  No GPU detected. Running on CPU — generation will be slower.")

# ─────────────────────────────────────────────
# STEP 2: Load the Chatterbox TTS Model
# ─────────────────────────────────────────────
print("\n📦 Loading Chatterbox TTS model (downloads ~2-3 GB on first run)...")
from chatterbox.tts import ChatterboxTTS

model = ChatterboxTTS.from_pretrained(device=device)
print("✅ Model loaded successfully!\n")

# ─────────────────────────────────────────────
# STEP 3: Define test sentences for 4 languages
# ─────────────────────────────────────────────
test_sentences = {
    "english": {
        "language_id": "en",
        "text": (
            "Alright, class, today we're going to cover the fundamentals of self-introduction, and I want to emphasize that this is a crucial aspect of communication. Now, let's start with the correct flow of a self-introduction. It's essential to follow a structure that gives you confidence, and this structure is as follows: you greet, you introduce your name, where you're from, your education or profession, one interest that you have, and then you close with a thank you."
        ),
        "filename": "output_english.wav",
    },
    "tamil": {
        "language_id": "ta",
        "text": (
           "மாணவர்களே, இன்று நாம் சில முக்கியமான விஷயங்களைப் பற்றிப் பேசப் போகிறோம். முதலில், நம்மைப் பற்றி அறிமுகப்படுத்திக் கொள்ளும்போது, அதை எப்படி சரியான முறையில் செய்வது என்று பார்ப்போம்."
        ),
        "filename": "output_tamil.wav",
    },
    "hindi": {
        "language_id": "hi",
        "text": (
            "डोस्तोन्, आज् हुमेइन् कुछ् बहुत् महत्वपुर्न् ग्यान् देने वालि चीज़ेइन् सीख्ने वालि हैन्। आअप् सभि को पत है कि हुमेइन् अप्नि आप्नि इन्त्रोदुच्तिओन् देने कि ज़रूरत् होति है, लेकिन् क्य आप् सभि जान्ते हैन् कि येह् कैसे किय जत है?"
        ),
        "filename": "output_hindi.wav",
    },
    "spanish": {
        "language_id": "es",
        "text": (
            "Buenos días, estudiantes. Hoy vamos a hablar sobre cómo presentarnos a nosotros mismos de manera efectiva. La presentación de uno mismo es muy importante, especialmente cuando nos reunimos con personas nuevas. "
        ),
        "filename": "output_spanish.wav",
    },
}

# ─────────────────────────────────────────────
# STEP 4: Output folder setup
# ─────────────────────────────────────────────
output_dir = "chatterbox_outputs"
os.makedirs(output_dir, exist_ok=True)
print(f"📁 Output folder: ./{output_dir}/\n")

# ─────────────────────────────────────────────
# STEP 5: Generate TTS for each language
# ─────────────────────────────────────────────
results = []

for lang_name, config in test_sentences.items():
    print(f"🎙️  Generating: {lang_name.upper()} ...")
    print(f"    Text: {config['text'][:80]}...")

    try:
        # Generate audio — for multilingual texts, Chatterbox uses
        # the underlying model's language detection automatically.
        # The `exaggeration` param controls expressiveness (0.0–1.0).
        wav = model.generate(
            text=config["text"],
            exaggeration=0.5,    # Natural expressiveness
            cfg_weight=0.5,      # Classifier-free guidance strength
        )

        # Save the audio file
        output_path = os.path.join(output_dir, config["filename"])
        ta.save(output_path, wav, model.sr)

        duration_sec = wav.shape[-1] / model.sr
        print(f"    ✅ Saved: {output_path}  ({duration_sec:.1f}s)\n")
        results.append((lang_name, output_path, "SUCCESS"))

    except Exception as e:
        print(f"    ❌ FAILED: {e}\n")
        results.append((lang_name, None, f"FAILED: {e}"))

# ─────────────────────────────────────────────
# STEP 6: Summary Report
# ─────────────────────────────────────────────
print("=" * 55)
print("  GENERATION SUMMARY")
print("=" * 55)
for lang, path, status in results:
    icon = "✅" if "SUCCESS" in status else "❌"
    print(f"  {icon}  {lang.upper():10s}  →  {path or 'N/A'}")
print("=" * 55)
print(f"\n🎧 All audio files saved in: ./{output_dir}/")
print("   Open the .wav files with any media player (e.g., VLC, Windows Media Player)\n")

# ─────────────────────────────────────────────
# OPTIONAL: Voice Cloning (uncomment to use)
# ─────────────────────────────────────────────
# If you have a reference voice WAV file, Chatterbox can clone it.
# Just set REFERENCE_AUDIO_PATH to your .wav file path.
#
# REFERENCE_AUDIO_PATH = "my_voice_sample.wav"  # 5-15 seconds of clear speech
#
# for lang_name, config in test_sentences.items():
#     wav = model.generate(
#         text=config["text"],
#         audio_prompt_path=REFERENCE_AUDIO_PATH,
#         exaggeration=0.5,
#     )
#     ta.save(f"cloned_{config['filename']}", wav, model.sr)
#     print(f"Voice-cloned audio saved: cloned_{config['filename']}")