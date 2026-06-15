import torch
import soundfile as sf
import os

from transformers import VitsModel, AutoTokenizer

# =========================
# CONFIG
# =========================
MODEL_NAME = "facebook/mms-tts-eng"   # base model (we switch per language)
OUTPUT_DIR = "output_tts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# LANGUAGE MODELS
# =========================
# MMS uses separate checkpoints per language
models = {
    "en": "facebook/mms-tts-eng",
    "hi": "facebook/mms-tts-hin",
    "ta": "facebook/mms-tts-tam",
    "es": "facebook/mms-tts-spa"
}

samples = {
    "en": "Alright, class, today we're going to cover the fundamentals of self-introduction, and I want to emphasize that this is a crucial aspect of communication. Now, let's start with the correct flow of a self-introduction. It's essential to follow a structure that gives you confidence, and this structure is as follows: you greet, you introduce your name, where you're from, your education or profession, one interest that you have, and then you close with a thank you.",
    "hi": "डोस्तोन्, आज् हुमेइन् कुछ् बहुत् महत्वपुर्न् ग्यान् देने वालि चीज़ेइन् सीख्ने वालि हैन्। आअप् सभि को पत है कि हुमेइन् अप्नि आप्नि इन्त्रोदुच्तिओन् देने कि ज़रूरत् होति है, लेकिन् क्य आप् सभि जान्ते हैन् कि येह् कैसे किय जत है?",
    "ta": "மாணவர்களே, இன்று நாம் சில முக்கியமான விஷயங்களைப் பற்றிப் பேசப் போகிறோம். முதலில், நம்மைப் பற்றி அறிமுகப்படுத்திக் கொள்ளும்போது, அதை எப்படி சரியான முறையில் செய்வது என்று பார்ப்போம்.",
    "es": "Buenos días, estudiantes. Hoy vamos a hablar sobre cómo presentarnos a nosotros mismos de manera efectiva. La presentación de uno mismo es muy importante, especialmente cuando nos reunimos con personas nuevas. "
}

# =========================
# FUNCTION
# =========================
def generate_tts(lang, text):
    print(f"\nLoading model for {lang}...")

    model_name = models[lang]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VitsModel.from_pretrained(model_name).to(device)

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model(**inputs).waveform

    audio = output.squeeze().cpu().numpy()

    output_path = os.path.join(OUTPUT_DIR, f"tts_{lang}.wav")

    # ✅ FULL AUDIO (no segmentation)
    sf.write(output_path, audio, samplerate=model.config.sampling_rate)

    print(f"[OK] Saved: {output_path}")


# =========================
# RUN
# =========================
if __name__ == "__main__":
    for lang, text in samples.items():
        generate_tts(lang, text)

    print("\nAll done.")