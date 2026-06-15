"""
Generate Hinglish and Tanglish code-switched test audio
────────────────────────────────────────────────────────
Uses Microsoft Edge TTS (free, no API key) to produce 3 Hinglish
and 3 Tanglish MP3 clips and writes them into the shared
audio/labeled/ folder so benchmark.py picks them up automatically.

Why Edge TTS:
  • Hindi (hi-IN) and Tamil (ta-IN) Neural voices natively read
    English words inside the same utterance, so the resulting audio
    is genuinely code-switched — exactly what we need to confirm
    Whisper's language=None auto-detect handles Hinglish/Tanglish.
  • No API key, no quota, runs offline-ish over HTTPS.

File naming follows the existing convention: <lang>_<n>.mp3
so the benchmark filename → language parser works unchanged.
"""

import asyncio
from pathlib import Path

import edge_tts

ROOT      = Path(__file__).resolve().parent
PROJECT   = ROOT.parent
AUDIO_DIR = PROJECT / "audio" / "labeled"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# ── Hinglish (Hindi + English code-switching) ────────────────
HINGLISH_VOICE = "hi-IN-MadhurNeural"
HINGLISH_LINES = [
    "Yaar I told you ki ye meeting cancel ho gayi hai, but you still went to the office? "
    "Tumhe pata hai na, manager ne kal hi message kiya tha. Please reschedule kar lena.",

    "Mujhe lagta hai ki this presentation needs more data points. Aaj evening tak hum dashboard "
    "ready kar denge, then we can share it with the client. Kya tum free ho 5 baje?",

    "Actually, jab maine deploy kiya last night, suddenly server crash ho gaya. I had to roll back "
    "the changes. Ab dev team is debugging the root cause. We'll push the fix by tomorrow.",
]

# ── Tanglish (Tamil + English code-switching) ────────────────
TANGLISH_VOICE = "ta-IN-PallaviNeural"
TANGLISH_LINES = [
    "Enna da, you didn't reply to my message? Naan call panninen but you didn't pick up. "
    "Office la busy ah? We can catch up tomorrow morning if you're free.",

    "Indha report la oru small mistake iruku. The revenue numbers are not matching. Please "
    "double-check pannittu, then send it to the manager. Time waste aagaadhu.",

    "Naan think pannittu iruken about that new project. Honestly, deadline romba tight, but if we "
    "split the tasks properly, we can finish on time. Let's discuss it in tomorrow's standup.",
]


async def synth(text: str, voice: str, out_path: Path):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_path))
    print(f"  saved {out_path.name}  ({len(text)} chars)")


async def main():
    print(f"Writing to: {AUDIO_DIR}\n")

    print(f"Hinglish  [{HINGLISH_VOICE}]:")
    for i, line in enumerate(HINGLISH_LINES, 1):
        await synth(line, HINGLISH_VOICE, AUDIO_DIR / f"hinglish_{i}.mp3")

    print(f"\nTanglish  [{TANGLISH_VOICE}]:")
    for i, line in enumerate(TANGLISH_LINES, 1):
        await synth(line, TANGLISH_VOICE, AUDIO_DIR / f"tanglish_{i}.mp3")

    print("\nDone. Run benchmark.py to transcribe + check latency.")


if __name__ == "__main__":
    asyncio.run(main())
