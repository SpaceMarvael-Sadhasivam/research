import os
import requests

API_URL = "https://api-inference.huggingface.co/models/canopylabs/orpheus-tts"
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("Set the HF_TOKEN environment variable with your Hugging Face access token.")
HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}"
}

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def query(text):
    response = requests.post(API_URL, headers=HEADERS, json={"inputs": text})

    # Check if response is JSON (error)
    content_type = response.headers.get("content-type", "")

    if "application/json" in content_type:
        print("[ERROR] API returned JSON instead of audio:")
        print(response.json())
        return None

    if response.status_code != 200:
        print(f"[ERROR] Status: {response.status_code}")
        print(response.text)
        return None

    return response.content


test_data = {
    "en": "Hello, this is a test of Orpheus text to speech.",
    "ta": "வணக்கம் இது ஓர்பியஸ் சோதனை",
    "hi": "नमस्ते यह ऑर्फियस परीक्षण है",
    "es": "Hola, esto es una prueba de Orpheus"
}


for lang, text in test_data.items():
    print(f"[INFO] Generating {lang}...")

    audio = query(text)

    if audio is None:
        print(f"[SKIP] Failed for {lang}")
        continue

    file_path = os.path.join(OUTPUT_DIR, f"{lang}.wav")

    with open(file_path, "wb") as f:
        f.write(audio)

    print(f"[SAVED] {file_path}")

print("\nDone.")