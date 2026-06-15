"""Synthesize two Hinglish / Tanglish (code-mixed) test samples via edge-tts.

Output: ./audio/<n>_<lang>.mp3
"""
import asyncio
import sys
from pathlib import Path

import edge_tts

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "audio"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = [
    (
        "1_hi_en",
        "मुझे headphones चाहिए, price कितना है और delivery कितने दिन में मिलेगी?",
        "hi-IN-SwaraNeural",
    ),
    (
        "2_ta_en",
        "எனக்கு order return பண்ண வேண்டும், refund எத்தனை நாள் ஆகும்?",
        "ta-IN-PallaviNeural",
    ),
]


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
    for name, text, voice in SAMPLES:
        out = OUT_DIR / f"{name}.mp3"
        if out.exists():
            print(f"skip (exists): {out.name}")
            continue
        try:
            await synth_one(text, voice, out)
            size_kb = out.stat().st_size / 1024
            print(f"  wrote {out.name}  ({size_kb:.0f} KB)  voice={voice}")
        except Exception as e:
            print(f"  synth FAILED {out.name}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
