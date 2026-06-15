import os
import sys
import torch
import soundfile as sf
import numpy as np
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
sys.path = [p for p in sys.path if p != ""]

# Confirm vibevoice package resolves correctly before anything else
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    print("Run: pip install transformers torch torchaudio soundfile")
    sys.exit(1)

MODEL_ID   = "microsoft/VibeVoice-Realtime-0.5B"
OUTPUT_DIR = Path("vibevoice_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

TEST_TEXTS = {
    "english": "Hello! This is a test of the VibeVoice text-to-speech model. How does it sound?",
    "tamil":   "வணக்கம்! இது விபவாய்ஸ் மொழிபெயர்ப்பு மாதிரியின் சோதனை ஆகும்.",
    "hindi":   "नमस्ते! यह विबवॉयस टेक्स्ट-टू-स्पीच मॉडल का परीक्षण है।",
    "spanish": "¡Hola! Esta es una prueba del modelo de texto a voz VibeVoice. ¿Cómo suena?",
}

def load_model(device):
    print(f"Loading model: {MODEL_ID}")
    print("(Uses cache if already downloaded)\n")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        device_map="auto",
        model = model.to(device),
        attn_implementation="sdpa",
    )
    model.eval()
    model.set_ddpm_inference_steps(5)

    print("Model loaded!\n")
    return model, tokenizer

def generate_audio(model, tokenizer, text, output_path, device):
    print(f"  Text: {text[:65]}{'...' if len(text)>65 else ''}")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        return_attention_mask=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            tokenizer=tokenizer,
            cfg_scale=3.0,
            return_speech=True,
            show_progress_bar=True,
        )

    audio = output.speech_outputs[0]
    if isinstance(audio, torch.Tensor):
        audio = audio.cpu().numpy()
    audio = np.squeeze(audio)

    sf.write(str(output_path), audio, samplerate=24000)
    duration = len(audio) / 24000
    print(f"  Saved: {output_path} ({duration:.1f}s)\n")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 55)
    print("  VibeVoice Multilingual Test")
    print("=" * 55)
    print(f"  Device : {device.upper()}")
    print(f"  Outputs: {OUTPUT_DIR.resolve()}\n")

    if device == "cpu":
        print("  WARNING: CPU mode is slow (5-15 min per clip)\n")

    model, tokenizer = load_model(device)

    results = {}
    for lang, text in TEST_TEXTS.items():
        print(f"[{lang.upper()}]")
        out_file = OUTPUT_DIR / f"test_{lang}.wav"
        try:
            generate_audio(model, tokenizer, text, out_file, device)
            results[lang] = "SUCCESS"
        except Exception as e:
            results[lang] = f"FAILED: {e}"
            print(f"  Error: {e}\n")

    print("=" * 55)
    print("  SUMMARY")
    print("=" * 55)
    for lang, status in results.items():
        print(f"  {lang.upper():<10} {status}")
    print(f"\n  Files in: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()