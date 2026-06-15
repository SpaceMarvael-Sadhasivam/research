import os
import torch
import soundfile as sf

from f5_tts.api import F5TTS

# ===== CONFIG =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "./outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== INIT MODEL =====
print("Loading model...")
tts = F5TTS(device=DEVICE)

# ===== INPUTS =====
ref_audio = r"D:\Intern\benchmarking for mulingual\speaker.wav"
ref_text = "Hello, this is a reference voice."

texts = {
    "english": "Hello, this is a multilingual text to speech test.",
    "tamil": "வணக்கம் இது ஒரு சோதனை",
    "spanish": "Hola, esto es una prueba.",
    "hindi": "यह एक परीक्षण है"
}

# ===== GENERATE =====
for lang, gen_text in texts.items():
    print(f"Generating {lang}...")

    wav, sr, _ = tts.infer(
        ref_file=ref_audio,
        ref_text=ref_text,
        gen_text=gen_text
    )

    output_path = os.path.join(OUTPUT_DIR, f"{lang}.wav")
    sf.write(output_path, wav, sr)

    print(f"Saved: {output_path}")

print("Done.")