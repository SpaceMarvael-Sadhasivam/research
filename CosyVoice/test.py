import sys
import os
import torch
import torchaudio

sys.path.insert(0, os.path.abspath('third_party/Matcha-TTS'))

from cosyvoice.cli.cosyvoice import CosyVoice2

MODEL_DIR = os.path.abspath('pretrained_models/CosyVoice2-0.5B')

TEST_SENTENCES = {
    "english": "Alright, class, today we're going to cover the fundamentals of self-introduction, and I want to emphasize that this is a crucial aspect of communication. Now, let's start with the correct flow of a self-introduction. It's essential to follow a structure that gives you confidence, and this structure is as follows: you greet, you introduce your name, where you're from, your education or profession, one interest that you have, and then you close with a thank you.",
    "spanish": "Buenos días, estudiantes. Hoy vamos a hablar sobre cómo presentarnos a nosotros mismos de manera efectiva. La presentación de uno mismo es muy importante, especialmente cuando nos reunimos con personas nuevas. ",
    "hindi":   "डोस्तोन्, आज् हुमेइन् कुछ् बहुत् महत्वपुर्न् ग्यान् देने वालि चीज़ेइन् सीख्ने वालि हैन्। आअप् सभि को पत है कि हुमेइन् अप्नि आप्नि इन्त्रोदुच्तिओन् देने कि ज़रूरत् होति है, लेकिन् क्य आप् सभि जान्ते हैन् कि येह् कैसे किय जत है?",
    "tamil":   "மாணவர்களே, இன்று நாம் சில முக்கியமான விஷயங்களைப் பற்றிப் பேசப் போகிறோம். முதலில், நம்மைப் பற்றி அறிமுகப்படுத்திக் கொள்ளும்போது, அதை எப்படி சரியான முறையில் செய்வது என்று பார்ப்போம்.",
}

# cross-lingual for English/Spanish (no prompt_text needed)
CROSS_LINGUAL_LANGS = {"english", "spanish"}
CROSS_LINGUAL_WAV = os.path.abspath('asset/cross_lingual_prompt.wav')

# zero-shot for Hindi/Tamil (native reference audio)
ZERO_SHOT_CONFIG = {
    "hindi": {
        "prompt_wav":  os.path.abspath('asset/hindi_prompt.wav'),
        "prompt_text": "डोस्तोन्, आज् हुमेइन् कुछ् बहुत् महत्वपुर्न् ग्यान् देने वालि चीज़ेइन् सीख्ने वालि हैन्। आअप् सभि को पत है कि हुमेइन् अप्नि आप्नि इन्त्रोदुच्तिओन् देने कि ज़रूरत् होति है, लेकिन् क्य आप् सभि जान्ते हैन् कि येह् कैसे किय जत है?",
    },
    "tamil": {
        "prompt_wav":  os.path.abspath('asset/tamil_prompt.wav'),
        "prompt_text": "மாணவர்களே, இன்று நாம் சில முக்கியமான விஷயங்களைப் பற்றிப் பேசப் போகிறோம். முதலில், நம்மைப் பற்றி அறிமுகப்படுத்திக் கொள்ளும்போது, அதை எப்படி சரியான முறையில் செய்வது என்று பார்ப்போம்.",
    },
}

OUTPUT_DIR = 'tts_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print(f"Loading model from: {MODEL_DIR}")
print("=" * 60)

if not os.path.exists(MODEL_DIR):
    print("❌ Model not found!")
    sys.exit(1)

# Check all required WAV files exist before starting
missing = []
if not os.path.exists(CROSS_LINGUAL_WAV):
    missing.append(CROSS_LINGUAL_WAV)
for lang, config in ZERO_SHOT_CONFIG.items():
    if not os.path.exists(config["prompt_wav"]):
        missing.append(f"{config['prompt_wav']}  ← run generate_refs.py to create this")

if missing:
    print("❌ Missing reference audio files:")
    for m in missing:
        print(f"   {m}")
    sys.exit(1)

cosyvoice = CosyVoice2(MODEL_DIR)
print(f"✅ Model loaded! Sample rate: {cosyvoice.sample_rate} Hz\n")

for lang, text in TEST_SENTENCES.items():
    print(f"─── Generating: {lang.upper()} ───")
    print(f"    Text: {text}")

    output_path = os.path.join(OUTPUT_DIR, f"output_{lang}.wav")

    try:
        chunks = []

        if lang in CROSS_LINGUAL_LANGS:
            print(f"    Mode: cross-lingual")
            for result in cosyvoice.inference_cross_lingual(
                tts_text=text,
                prompt_wav=CROSS_LINGUAL_WAV,
                stream=False
            ):
                chunks.append(result['tts_speech'])

        else:
            config = ZERO_SHOT_CONFIG[lang]
            print(f"    Mode: zero-shot (native {lang} reference)")
            for result in cosyvoice.inference_zero_shot(
                tts_text=text,
                prompt_text=config["prompt_text"],
                prompt_wav=config["prompt_wav"],
                stream=False
            ):
                chunks.append(result['tts_speech'])

        if chunks:
            audio = torch.cat(chunks, dim=-1)
            torchaudio.save(output_path, audio, cosyvoice.sample_rate)
            duration = audio.shape[-1] / cosyvoice.sample_rate
            print(f"    ✅ Saved → {output_path} ({duration:.1f}s)\n")
        else:
            print(f"    ❌ No audio generated.\n")

    except Exception as e:
        print(f"    ❌ Error: {e}\n")
        import traceback
        traceback.print_exc()

print("=" * 60)
print(f"Done! Check ./{OUTPUT_DIR}/ for WAV files.")
print("=" * 60)