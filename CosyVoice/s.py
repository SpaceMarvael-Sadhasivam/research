import os
import subprocess
from gtts import gTTS

ASSET_DIR = os.path.abspath('asset')
os.makedirs(ASSET_DIR, exist_ok=True)

REFERENCES = {
    "hindi": {
        "text": "नमस्ते, मेरा नाम राहुल है। मैं भारत से हूँ और हिंदी बोलता हूँ। आज का दिन बहुत अच्छा है।",
        "lang": "hi",
        "out": os.path.join(ASSET_DIR, "hindi_prompt.wav"),
    },
    "tamil": {
        "text": "வணக்கம், என் பெயர் குமார். நான் தமிழ்நாட்டிலிருந்து வந்தவன். இன்று மிகவும் மகிழ்ச்சியான நாள்.",
        "lang": "ta",
        "out": os.path.join(ASSET_DIR, "tamil_prompt.wav"),
    },
}

for lang, config in REFERENCES.items():
    print(f"Generating {lang} reference audio...")
    mp3_path = config["out"].replace(".wav", ".mp3")

    try:
        tts = gTTS(text=config["text"], lang=config["lang"])
        tts.save(mp3_path)
        print(f"  ✅ MP3 saved: {mp3_path}")

        result = subprocess.run([
            "ffmpeg", "-y",
            "-i", mp3_path,
            "-ar", "16000",
            "-ac", "1",
            config["out"]
        ], capture_output=True, text=True)

        if result.returncode == 0:
            os.remove(mp3_path)
            print(f"  ✅ WAV saved: {config['out']}")
        else:
            print(f"  ❌ ffmpeg error: {result.stderr}")

    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\nDone! Now run test.py")