"""
Generate missing-language audio for the IndicWhisper benchmark using gTTS.

Writes WAV files into ../Faster-Whisper/audio_samples/ (shared with other STT
benchmarks). Skips languages that already have audio or that gTTS doesn't
support.

Decode path: gTTS produces MP3, then we transcode to 16 kHz mono WAV using
the portable ffmpeg binary bundled with imageio-ffmpeg (no system install
required).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from gtts import gTTS
from imageio_ffmpeg import get_ffmpeg_exe

AUDIO_DIR = Path(__file__).parent.parent / "Faster-Whisper" / "audio_samples"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# (gtts_code, whisper_name, pretty_name, native_text)
LANGS = [
    ("en", "english",   "English",
     "Hello, my name is Rahul. The weather is very nice today. "
     "I work as a software engineer at a company in Bangalore. "
     "Yesterday I went out for an evening walk in the park."),
    ("hi", "hindi",     "Hindi",
     "नमस्ते, मेरा नाम राहुल है। आज मौसम बहुत अच्छा है। "
     "मैं बेंगलुरु में एक कंपनी में सॉफ्टवेयर इंजीनियर के रूप में काम करता हूँ।"),
    ("ta", "tamil",     "Tamil",
     "வணக்கம், என் பெயர் ராகுல். இன்று வானிலை மிகவும் நன்றாக உள்ளது. "
     "நான் பெங்களூரில் ஒரு நிறுவனத்தில் மென்பொருள் பொறியாளராக பணியாற்றுகிறேன்."),
    ("te", "telugu",    "Telugu",
     "నమస్తే, నా పేరు రాహుల్. ఈ రోజు వాతావరణం చాలా బాగుంది. "
     "నేను బెంగళూరులో ఒక కంపెనీలో సాఫ్ట్‌వేర్ ఇంజనీర్‌గా పని చేస్తున్నాను."),
    ("kn", "kannada",   "Kannada",
     "ನಮಸ್ಕಾರ, ನನ್ನ ಹೆಸರು ರಾಹುಲ್. ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ. "
     "ನಾನು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಒಂದು ಕಂಪನಿಯಲ್ಲಿ ತಂತ್ರಾಂಶ ಇಂಜಿನಿಯರ್ ಆಗಿ ಕೆಲಸ ಮಾಡುತ್ತಿದ್ದೇನೆ."),
    ("ml", "malayalam", "Malayalam",
     "നമസ്കാരം, എന്റെ പേര് രാഹുൽ. ഇന്ന് കാലാവസ്ഥ വളരെ നല്ലതാണ്. "
     "ഞാൻ ബാംഗ്ലൂരിലെ ഒരു കമ്പനിയിൽ സോഫ്റ്റ്‌വെയർ എഞ്ചിനീയറായി ജോലി ചെയ്യുന്നു."),
    ("bn", "bengali",   "Bengali",
     "নমস্কার, আমার নাম রাহুল। আজ আবহাওয়া খুব ভালো। "
     "আমি ব্যাঙ্গালোরে একটি কোম্পানিতে সফটওয়্যার ইঞ্জিনিয়ার হিসেবে কাজ করি।"),
    ("mr", "marathi",   "Marathi",
     "नमस्कार, माझे नाव राहुल आहे. आज हवामान खूप छान आहे. "
     "मी बेंगळुरूमधील एका कंपनीत सॉफ्टवेअर अभियंता म्हणून काम करतो."),
    ("gu", "gujarati",  "Gujarati",
     "નમસ્તે, મારું નામ રાહુલ છે. આજે હવામાન બહુ સારું છે. "
     "હું બેંગલુરુની એક કંપનીમાં સોફ્ટવેર એન્જિનિયર તરીકે કામ કરું છું."),
    ("pa", "punjabi",   "Punjabi",
     "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ, ਮੇਰਾ ਨਾਮ ਰਾਹੁਲ ਹੈ। ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਚੰਗਾ ਹੈ। "
     "ਮੈਂ ਬੰਗਲੌਰ ਦੀ ਇੱਕ ਕੰਪਨੀ ਵਿੱਚ ਸਾਫ਼ਟਵੇਅਰ ਇੰਜੀਨੀਅਰ ਵਜੋਂ ਕੰਮ ਕਰਦਾ ਹਾਂ।"),
    ("ur", "urdu",      "Urdu",
     "السلام علیکم، میرا نام راہول ہے۔ آج موسم بہت اچھا ہے۔ "
     "میں بنگلور کی ایک کمپنی میں سافٹ ویئر انجینئر کے طور پر کام کرتا ہوں۔"),
    ("ne", "nepali",    "Nepali",
     "नमस्ते, मेरो नाम राहुल हो। आज मौसम धेरै राम्रो छ। "
     "म बैङ्गलोरको एउटा कम्पनीमा सफ्टवेयर इन्जिनियरको रूपमा काम गर्छु।"),
]

# Whisper-tokenizer langs gTTS does NOT support — keep here for visibility
# so the user knows why they're missing from the benchmark.
UNSUPPORTED_BY_GTTS = ["sa (Sanskrit)", "sd (Sindhi)", "as (Assamese)"]

FFMPEG = get_ffmpeg_exe()


def synth(code: str, text: str, out_wav: Path) -> None:
    mp3_path = out_wav.with_suffix(".mp3")
    tts = gTTS(text=text, lang=code, slow=False)
    tts.save(str(mp3_path))
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(mp3_path),
         "-ar", "16000", "-ac", "1", str(out_wav)],
        check=True,
    )
    mp3_path.unlink()


def main() -> int:
    generated, skipped, failed = [], [], []
    for code, whisper_name, pretty, text in LANGS:
        out_wav = AUDIO_DIR / f"{code}_{whisper_name}.wav"
        if out_wav.exists():
            skipped.append(f"{code} ({pretty}) — already exists")
            continue
        try:
            print(f"[GEN] {code} ({pretty}) -> {out_wav.name}")
            synth(code, text, out_wav)
            generated.append(f"{code} ({pretty})")
        except Exception as e:
            failed.append(f"{code} ({pretty}) — {type(e).__name__}: {e}")

    print("\n=== Summary ===")
    print(f"Generated ({len(generated)}):")
    for r in generated:
        print(f"  + {r}")
    print(f"Skipped ({len(skipped)}):")
    for r in skipped:
        print(f"  = {r}")
    if failed:
        print(f"Failed ({len(failed)}):")
        for r in failed:
            print(f"  ! {r}")
    if UNSUPPORTED_BY_GTTS:
        print(f"\nNot attempted (gTTS does not support):")
        for lang in UNSUPPORTED_BY_GTTS:
            print(f"  - {lang}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
