"""
╔══════════════════════════════════════════════════════════════════════╗
║   Svara TTS — Individual Language Tests (7 Natively Supported)      ║
║   Run: python lang.py                                               ║
╚══════════════════════════════════════════════════════════════════════╝
Each test() function below can also be run standalone by calling it
directly. All audio is saved to svara_audio_output/

Only languages natively trained by Svara TTS are included:
  English, Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali

Non-native languages (French, German, Spanish, Korean, Japanese)
have been removed — Svara has no trained voices for them.
"""

import os, time, shutil, sys
os.makedirs("svara_audio_output", exist_ok=True)

try:
    from gradio_client import Client
except ImportError:
    print("Install first:  pip install gradio_client soundfile")
    sys.exit(1)

# ── Shared client & endpoint (lazy-loaded) ─────────────────────────────────────
_client   = None
_endpoint = None

def get_client():
    global _client
    if _client is None:
        print("  Connecting to kenpath/svara-tts on HuggingFace Spaces...")
        _client = Client("kenpath/svara-tts", verbose=False)
        print("  ✅ Connected!\n")
    return _client

def get_endpoint(client) -> str:
    """
    Dynamically discover the correct API endpoint.
    Tries named endpoints first, then probes candidate names.
    """
    global _endpoint
    if _endpoint is not None:
        return _endpoint

    CANDIDATES = [
        "/predict", "/generate_speech", "/infer", "/tts",
        "/synthesize", "/run", "/generate", "/speak",
    ]

    # Inspect named endpoints
    try:
        api_info  = client.view_api(print_info=False)
        endpoints = list(api_info.named_endpoints.keys()) \
                    if hasattr(api_info, "named_endpoints") else []
        for ep in CANDIDATES:
            if ep in endpoints:
                print(f"  ✅ Discovered API endpoint: {ep}\n")
                _endpoint = ep
                return _endpoint
        if endpoints:
            _endpoint = endpoints[0]
            print(f"  ℹ️  Using first available endpoint: {_endpoint}\n")
            return _endpoint
    except Exception:
        pass

    # Probe candidates manually
    for ep in CANDIDATES:
        try:
            client.predict(text="test", voice="en_female", api_name=ep)
            print(f"  ✅ Endpoint probe succeeded: {ep}\n")
            _endpoint = ep
            return _endpoint
        except Exception as e:
            err = str(e)
            if "Cannot find a function" in err or "api_name" in err:
                continue
            # Endpoint exists, error is about input — still a valid endpoint
            print(f"  ✅ Endpoint exists (input error expected): {ep}\n")
            _endpoint = ep
            return _endpoint

    raise RuntimeError(
        "Could not discover a valid API endpoint on kenpath/svara-tts.\n"
        "Run client.view_api() manually to inspect available endpoints."
    )


def _run(voice_id, text, emotion, out_filename, language):
    """Core helper: call TTS, save audio, print metrics."""
    client   = get_client()
    endpoint = get_endpoint(client)
    full     = f"{text} {emotion}"
    t0       = time.perf_counter()
    result   = client.predict(text=full, voice=voice_id, api_name=endpoint)
    elapsed  = round(time.perf_counter() - t0, 3)

    saved    = None
    duration = 0.0

    if isinstance(result, str) and os.path.exists(result):
        dst = os.path.join("svara_audio_output", out_filename)
        shutil.copy(result, dst)
        saved = dst
        try:
            import soundfile as sf
            data, sr = sf.read(dst)
            duration = round(len(data) / sr, 3)
        except Exception:
            pass

    rtf    = round(elapsed / duration, 3) if duration > 0 else None
    status = "✅" if saved else "❌ No audio"
    print(f"  {status}  [{language}]")
    print(f"       Voice      : {voice_id}")
    print(f"       Text       : {text}")
    print(f"       Emotion    : {emotion}")
    print(f"       Latency    : {elapsed} s")
    print(f"       Audio Len  : {duration} s")
    print(f"       RTF        : {rtf if rtf else 'N/A'}  {'(faster than real-time ✅)' if rtf and rtf < 1.0 else ''}")
    print(f"       Saved to   : {saved or 'FAILED'}")
    print()
    return {"language": language, "latency": elapsed, "duration": duration,
            "rtf": rtf, "audio": saved, "voice": voice_id}



# ══════════════════════════════════════════════════════════════════════
#  05 — KANNADA
# ══════════════════════════════════════════════════════════════════════
def test_kannada():
    """
    Language : Kannada (ಕನ್ನಡ)
    Voice IDs: kn_male, kn_female
    Svara training: ~120 hours (SYSPIN + RASA + IndicTTS)
    Expected quality: HIGH — natively trained
    """
    print("─" * 60)
    print("  05 · KANNADA (ಕನ್ನಡ)")
    print("─" * 60)
    _run("kn_female",
         "ಇಂದಿನ ಹವಾಮಾನ ತುಂಬಾ ಸುಂದರವಾಗಿದೆ. ಮಕ್ಕಳು ಸಂತೋಷದಿಂದ ಆಡುತ್ತಿದ್ದಾರೆ.",
         "<happy>", "05_kannada_female_happy.wav", "Kannada")
    _run("kn_male",
         "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಲಗೇಜ್ ಅನ್ನು ಜೋಪಾನವಾಗಿ ನೋಡಿಕೊಳ್ಳಿ.",
         "<clear>", "05_kannada_male_clear.wav", "Kannada")


# ══════════════════════════════════════════════════════════════════════
#  06 — MALAYALAM
# ══════════════════════════════════════════════════════════════════════
def test_malayalam():
    """
    Language : Malayalam (മലയാളം)
    Voice IDs: ml_male, ml_female
    Svara training: ~60 hours (RASA + IndicTTS)
    Expected quality: GOOD — natively trained
    """
    print("─" * 60)
    print("  06 · MALAYALAM (മലയാളം)")
    print("─" * 60)
    _run("ml_female",
         "ഇന്നത്തെ കാലാവസ്ഥ വളരെ മനോഹരമാണ്. കുട്ടികൾ സന്തോഷത്തോടെ കളിക്കുന്നു.",
         "<happy>", "06_malayalam_female_happy.wav", "Malayalam")
    _run("ml_male",
         "ദയവായി നിങ്ങളുടെ സാമഗ്രികൾ ശ്രദ്ധയോടെ സൂക്ഷിക്കുക.",
         "<clear>", "06_malayalam_male_clear.wav", "Malayalam")


# ══════════════════════════════════════════════════════════════════════
#  07 — BENGALI
# ══════════════════════════════════════════════════════════════════════
def test_bengali():
    """
    Language : Bengali (বাংলা)
    Voice IDs: bn_male, bn_female
    Svara training: ~130 hours (SYSPIN + RASA + IndicTTS)
    Expected quality: HIGH — natively trained
    """
    print("─" * 60)
    print("  07 · BENGALI (বাংলা)")
    print("─" * 60)
    _run("bn_female",
         "আজকের আবহাওয়া অত্যন্ত সুন্দর। শিশুরা আনন্দের সাথে খেলছে।",
         "<happy>", "07_bengali_female_happy.wav", "Bengali")
    _run("bn_male",
         "দয়া করে আপনার জিনিসপত্র সাবধানে রাখুন এবং কাউকে দেবেন না।",
         "<clear>", "07_bengali_male_clear.wav", "Bengali")


# ─── Run all 7 ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║   Svara TTS — Individual Language Tests (7 Natively Supported)      ║
╚══════════════════════════════════════════════════════════════════════╝
  ✅ Natively trained: English, Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali

  Setup: pip install gradio_client soundfile
  Audio will be saved to: svara_audio_output/
""")

    tests = [
        test_english, test_hindi, test_tamil, test_telugu,
        test_kannada, test_malayalam, test_bengali,
    ]

    for fn in tests:
        try:
            fn()
        except Exception as e:
            print(f"  ❌ Error in {fn.__name__}: {e}\n")
        time.sleep(1.5)

    print("═" * 60)
    print("  ✅ All 7 language tests complete!")
    print("  📁 Audio files saved in: svara_audio_output/")
    print("  ▶  Open .wav files with any player (VLC, Windows Media Player)")
    print("═" * 60)