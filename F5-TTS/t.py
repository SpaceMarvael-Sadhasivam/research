import os
import torch
import soundfile as sf
import numpy as np

from f5_tts.api import F5TTS

# ===== CONFIG =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== CHECK PYTORCH =====
print("Torch version:", torch.__version__)
if tuple(map(int, torch.__version__.split("+")[0].split("."))) < (2, 4):
    raise RuntimeError("PyTorch >= 2.4 is required. Upgrade it.")

# ===== FILE PATH =====
ref_audio = r"D:\Intern\benchmarking for mulingual\F5-TTS\ref_tamil.wav"

if not os.path.exists(ref_audio):
    raise FileNotFoundError(f"Reference audio not found: {ref_audio}")

# ===== INIT MODEL =====
print("Loading model...")
tts = F5TTS(device=DEVICE)

# ===== INPUTS (STRICT: SAME LANGUAGE) =====
ref_text = "வணக்கம் இது ஒரு சோதனை"

texts = {
    "tamil_1": "இது ஒரு புதிய சோதனை",
    "tamil_2": "நாம் இப்போது குரல் உருவாக்கத்தை சோதிக்கிறோம்"
}

# ===== GENERATE =====
for name, gen_text in texts.items():
    print(f"\nGenerating: {name}")

    try:
        wav, sr, _ = tts.infer(
            ref_file=ref_audio,
            ref_text=ref_text,
            gen_text=gen_text
        )

        # ===== VALIDATION =====
        if wav is None or len(wav) == 0:
            raise ValueError("Empty waveform returned")

        # ===== NORMALIZATION =====
        max_val = np.max(np.abs(wav))
        if max_val > 0:
            wav = wav / max_val

        print(f"Sample rate: {sr}, Length: {len(wav)}")

        # ===== SAVE =====
        output_path = os.path.join(OUTPUT_DIR, f"{name}.wav")
        sf.write(output_path, wav, sr)

        print(f"Saved: {output_path}")

    except Exception as e:
        print(f"[ERROR] {name}: {e}")

print("\nDone.")