"""Generate labeled multilingual LID test samples via edge-tts.

Output: ../audio/labeled/<iso>_<n>.mp3 (skips files that already exist).

3 different source paragraphs are translated into each of 12 target languages
(deep-translator -> Google Translate public endpoint), then synthesized with
edge-tts. Same text per row across languages = controlled comparison.
"""
import asyncio
import sys
import time
from pathlib import Path

import edge_tts
from deep_translator import GoogleTranslator

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT_DIR = REPO / "audio" / "labeled"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Source paragraphs (English) - neutral, roughly 30 words each so TTS lands
# at ~10-12s. Avoid culturally specific idioms so translations stay clean.
TEXTS_EN = [
    "Technology has transformed the way people communicate around the world. "
    "Today, we can share ideas instantly with friends and colleagues across continents, "
    "regardless of the language they speak.",
    "The natural world is full of wonders. From towering mountains to deep oceans, "
    "every corner of the planet holds something fascinating to discover and protect "
    "for future generations.",
    "Education is one of the most powerful tools we have. It opens doors to new "
    "opportunities and helps individuals build better lives for themselves, their "
    "families, and their communities.",
]

# (iso_code, google_translate_code, edge_tts_voice)
LANGUAGES = [
    ("en", "en", "en-US-AriaNeural"),
    ("hi", "hi", "hi-IN-SwaraNeural"),
    ("ta", "ta", "ta-IN-PallaviNeural"),
    ("te", "te", "te-IN-ShrutiNeural"),
    ("kn", "kn", "kn-IN-SapnaNeural"),
    ("ml", "ml", "ml-IN-SobhanaNeural"),
    ("bn", "bn", "bn-IN-TanishaaNeural"),
    ("fr", "fr", "fr-FR-DeniseNeural"),
    ("de", "de", "de-DE-KatjaNeural"),
    ("es", "es", "es-ES-ElviraNeural"),
    ("ko", "ko", "ko-KR-SunHiNeural"),
    ("ja", "ja", "ja-JP-NanamiNeural"),
]


def translate_one(text: str, target_code: str, retries: int = 4) -> str:
    if target_code == "en":
        return text
    last: Exception | None = None
    for attempt in range(retries):
        try:
            return GoogleTranslator(source="en", target=target_code).translate(text)
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise last  # type: ignore[misc]


async def synth_one(text: str, voice: str, out_path: Path, retries: int = 4) -> None:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            communicator = edge_tts.Communicate(text=text, voice=voice)
            await communicator.save(str(out_path))
            if out_path.stat().st_size == 0:
                raise RuntimeError("edge-tts wrote 0 bytes")
            return
        except Exception as e:
            last = e
            if out_path.exists() and out_path.stat().st_size == 0:
                out_path.unlink()
            await asyncio.sleep(1.5 * (attempt + 1))
    raise last  # type: ignore[misc]


async def main() -> int:
    plan: list[tuple[Path, str, str]] = []  # (out_path, text, voice)
    for iso, gt_code, voice in LANGUAGES:
        for i, src in enumerate(TEXTS_EN, start=1):
            out = OUT_DIR / f"{iso}_{i}.mp3"
            if out.exists():
                print(f"skip (exists): {out.name}")
                continue
            try:
                translated = translate_one(src, gt_code)
            except Exception as e:
                print(f"  translate FAILED {iso}#{i}: {e}", file=sys.stderr)
                continue
            plan.append((out, translated, voice))

    print(f"Synthesizing {len(plan)} clips...")
    for out, text, voice in plan:
        try:
            await synth_one(text, voice, out)
            size_kb = out.stat().st_size / 1024
            print(f"  wrote {out.name}  ({size_kb:.0f} KB)  voice={voice}")
        except Exception as e:
            print(f"  synth FAILED {out.name}: {e}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
