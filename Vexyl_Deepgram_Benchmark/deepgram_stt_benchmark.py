"""
Deepgram STT benchmark
======================
Measures language support and latency of Deepgram's prerecorded STT API across
the labeled multilingual audio set at:

    D:/Intern/benchmarking for mulingual/audio/labeled

Each file is named <lang>_<n>.mp3 (e.g. hi_1.mp3, hinglish_2.mp3). The prefix
before the first underscore is treated as the language hint passed to Deepgram.

Per run, a timestamped folder is created under ./results/ containing:
  - results.csv     (one row per audio file: duration, latency, rtf, transcript)
  - run.log         (mirror of everything printed to the console)
  - summary.md      (markdown table the team can paste into Slack/Notion)

NOTE: Uses deepgram-sdk v7.x (Fern-generated client). API surface is:
    client.listen.v1.media.transcribe_file(request=<bytes>, model=..., language=..., ...)
"""

from __future__ import annotations

import csv
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from deepgram import DeepgramClient
from mutagen.mp3 import MP3


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

AUDIO_DIR = Path(r"D:\Intern\benchmarking for mulingual\audio\labeled")
RESULTS_ROOT = Path(__file__).parent / "results"
RESULTS_ROOT.mkdir(exist_ok=True)

API_KEY = os.getenv("DEEPGRAM_API_KEY")
MODEL = os.getenv("DEEPGRAM_MODEL", "nova-3")

if not API_KEY or API_KEY.startswith("your_"):
    raise SystemExit("Set DEEPGRAM_API_KEY in .env first")

# Per-run output folder: results/stt_run_YYYYMMDD_HHMMSS/
RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = RESULTS_ROOT / f"stt_run_{RUN_STAMP}"
RUN_DIR.mkdir(exist_ok=True)
TRANSCRIPTS_DIR = RUN_DIR / "transcripts"
TRANSCRIPTS_DIR.mkdir(exist_ok=True)
CSV_PATH = RUN_DIR / "results.csv"
LOG_PATH = RUN_DIR / "run.log"
MD_PATH = RUN_DIR / "summary.md"
ALL_TXT_PATH = RUN_DIR / "all_transcripts.txt"

# File-prefix -> Deepgram language code.
# Deepgram Nova-3 supports `multi` for code-switching (used for hinglish/tanglish).
# See: https://developers.deepgram.com/docs/models-languages-overview
LANG_MAP = {
    "bn": "bn",
    "de": "de",
    "en": "en",
    "es": "es",
    "fr": "fr",
    "hi": "hi",
    "hinglish": "multi",    # code-mixed Hindi+English
    "ja": "ja",
    "kn": "kn",
    "ko": "ko",
    "ml": "ml",
    "ta": "ta",
    "tanglish": "multi",    # code-mixed Tamil+English (no dedicated code; use multi)
    "te": "te",
}


# ---------------------------------------------------------------------------
# Tee logger: print -> console + run.log
# ---------------------------------------------------------------------------
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except UnicodeEncodeError:
                # Windows console may be cp1252; the log file is utf-8 so it'll still capture everything.
                enc = getattr(s, "encoding", "ascii") or "ascii"
                s.write(data.encode(enc, errors="replace").decode(enc, errors="replace"))
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_lang(filename: str) -> str:
    """en_1.mp3 -> en   |   hinglish_2.mp3 -> hinglish"""
    return filename.split("_", 1)[0]


def audio_duration_sec(path: Path) -> float:
    try:
        return float(MP3(path).info.length)
    except Exception:
        return 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) < 2:
        return values[0]
    qs = statistics.quantiles(values, n=100, method="inclusive")
    return qs[int(p) - 1]


def extract_transcript(response) -> str:
    """Pull the first-channel, first-alternative transcript from the response."""
    try:
        return response.results.channels[0].alternatives[0].transcript or ""
    except (AttributeError, IndexError, TypeError):
        pass
    try:
        d = response.model_dump()
        return d["results"]["channels"][0]["alternatives"][0]["transcript"] or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def short_error(msg: str, limit: int = 200) -> str:
    """Trim verbose SDK error messages down to the useful bit for the CSV/summary."""
    msg = msg.replace("\n", " ").strip()
    return msg[:limit] + ("..." if len(msg) > limit else "")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run() -> None:
    client = DeepgramClient(api_key=API_KEY)

    files = sorted(p for p in AUDIO_DIR.iterdir() if p.suffix.lower() == ".mp3")
    print(f"[INFO] Run folder: {RUN_DIR}")
    print(f"[INFO] Found {len(files)} audio files. Model = {MODEL}\n")

    rows: list[dict] = []

    for path in files:
        prefix = parse_lang(path.name)
        lang_code = LANG_MAP.get(prefix)
        if lang_code is None:
            print(f"[SKIP] {path.name} - unknown lang prefix {prefix!r}")
            continue

        duration = audio_duration_sec(path)
        audio_bytes = path.read_bytes()

        status = "ok"
        transcript = ""
        latency = 0.0
        try:
            t0 = time.perf_counter()
            response = client.listen.v1.media.transcribe_file(
                request=audio_bytes,
                model=MODEL,
                language=lang_code,
                smart_format=True,
                punctuate=True,
            )
            latency = time.perf_counter() - t0
            transcript = extract_transcript(response)
        except Exception as e:
            status = f"error: {type(e).__name__}: {short_error(str(e))}"

        rtf = (latency / duration) if duration else 0.0
        rows.append(
            {
                "file": path.name,
                "lang_prefix": prefix,
                "deepgram_lang": lang_code,
                "duration_s": round(duration, 3),
                "latency_s": round(latency, 3),
                "rtf": round(rtf, 3),
                "status": status,
                "transcript": transcript,
            }
        )

        # Write each transcript to its own .txt (named after the audio file).
        txt_path = TRANSCRIPTS_DIR / f"{path.stem}.txt"
        txt_path.write_text(transcript or f"[NO TRANSCRIPT - {status}]", encoding="utf-8")
        print(
            f"  {path.name:20s}  lang={lang_code:6s}  "
            f"dur={duration:5.2f}s  lat={latency:5.2f}s  rtf={rtf:4.2f}  "
            f"{status[:80]}"
        )
        if transcript:
            print(f"      -> {transcript[:100]}")

    if not rows:
        print("[WARN] No rows produced; nothing to summarize.")
        return

    # ----- CSV -----
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[OK] Wrote {CSV_PATH}")

    # ----- One combined transcripts.txt for easy review -----
    with open(ALL_TXT_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"===== {r['file']}  (lang={r['deepgram_lang']}, "
                    f"lat={r['latency_s']}s, status={r['status'][:60]}) =====\n")
            f.write(r["transcript"] or "[NO TRANSCRIPT]")
            f.write("\n\n")
    print(f"[OK] Wrote {ALL_TXT_PATH}")
    print(f"[OK] Wrote {len(rows)} per-file txts to {TRANSCRIPTS_DIR}")

    # ----- Summary -----
    ok_rows = [r for r in rows if r["status"] == "ok"]
    fail_rows = [r for r in rows if r["status"] != "ok"]
    lats = [r["latency_s"] for r in ok_rows]

    print("\n========== OVERALL ==========")
    print(f"Total:    {len(rows)}")
    print(f"OK:       {len(ok_rows)}")
    print(f"Failed:   {len(fail_rows)}")
    if lats:
        print(f"P50:      {percentile(lats, 50):.3f}s")
        print(f"P95:      {percentile(lats, 95):.3f}s")
        print(f"P99:      {percentile(lats, 99):.3f}s")
        print(f"Mean:     {statistics.mean(lats):.3f}s")

    print("\n========== PER LANGUAGE ==========")
    by_lang: dict[str, list[dict]] = {}
    for r in rows:
        by_lang.setdefault(r["lang_prefix"], []).append(r)
    per_lang_rows = []
    for lang in sorted(by_lang):
        items = by_lang[lang]
        ok = [i for i in items if i["status"] == "ok"]
        lat = [i["latency_s"] for i in ok]
        support = "supported" if ok else "FAILED"
        mean = statistics.mean(lat) if lat else 0.0
        per_lang_rows.append((lang, len(ok), len(items), mean, support))
        print(
            f"  {lang:10s}  ok={len(ok)}/{len(items)}  "
            f"mean_lat={mean:5.2f}s  status={support}"
        )

    if fail_rows:
        print("\n========== FAILURES ==========")
        for r in fail_rows:
            print(f"  {r['file']:20s}  {r['status'][:120]}")

    # ----- Markdown summary -----
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(f"# Deepgram STT Benchmark — {RUN_STAMP}\n\n")
        f.write(f"**Model:** `{MODEL}`  \n")
        f.write(f"**Audio dir:** `{AUDIO_DIR}`  \n")
        f.write(f"**Files:** {len(rows)} | **OK:** {len(ok_rows)} | **Failed:** {len(fail_rows)}\n\n")
        if lats:
            f.write("## Overall latency\n\n")
            f.write("| Metric | Value (s) |\n|---|---|\n")
            f.write(f"| P50  | {percentile(lats, 50):.3f} |\n")
            f.write(f"| P95  | {percentile(lats, 95):.3f} |\n")
            f.write(f"| P99  | {percentile(lats, 99):.3f} |\n")
            f.write(f"| Mean | {statistics.mean(lats):.3f} |\n\n")
        f.write("## Per language\n\n")
        f.write("| Lang | OK / Total | Mean latency (s) | Status |\n|---|---|---|---|\n")
        for lang, ok, total, mean, support in per_lang_rows:
            f.write(f"| `{lang}` | {ok}/{total} | {mean:.2f} | {support} |\n")
        if fail_rows:
            f.write("\n## Failures\n\n")
            for r in fail_rows:
                f.write(f"- `{r['file']}` — {r['status'][:200]}\n")
    print(f"[OK] Wrote {MD_PATH}")
    print(f"[OK] Wrote {LOG_PATH}")


# ---------------------------------------------------------------------------
# Entry point — wraps run() so stdout is tee'd to run.log
# ---------------------------------------------------------------------------
def main() -> None:
    # Force UTF-8 on the Windows console so Unicode transcripts don't crash print().
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    with open(LOG_PATH, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log_file)
        try:
            run()
        finally:
            sys.stdout = original_stdout


if __name__ == "__main__":
    main()
