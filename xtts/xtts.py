import os
import torch
from TTS.api import TTS
import soundfile as sf

# -----------------------------
# CONFIG
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

speaker_wav = r"D:\Intern\benchmarking for mulingual\speaker.wav"

output_dir = "xtts_output"
os.makedirs(output_dir, exist_ok=True)

if not os.path.exists(speaker_wav):
    raise FileNotFoundError(f"Speaker file not found: {speaker_wav}")

# -----------------------------
# TEXT INPUTS
# -----------------------------
texts = {
    "en": ("Hello, this is a test of XTTS version two.", "en"),
    "hi": ("नमस्ते, यह XTTS संस्करण दो का परीक्षण है।", "hi"),
    "es": ("Hola, esta es una prueba de XTTS versión dos.", "es"),

    # Tanglish Tamil (hack)
    "ta_tanglish": ("vanakkam idhu oru nalla test. neenga epdi irukeenga?", "hi")
}

# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading XTTS model...")
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2").to(device)

# -----------------------------
# GENERATE
# -----------------------------
for key, (text, lang) in texts.items():
    print(f"\nGenerating for {key} (lang={lang})...")

    wav = tts.tts(
        text=text,
        speaker_wav=speaker_wav,
        language=lang
    )

    output_path = os.path.join(output_dir, f"{key}.wav")
    sf.write(output_path, wav, 24000)

    print(f"Saved: {output_path}")

print("\nDone.")