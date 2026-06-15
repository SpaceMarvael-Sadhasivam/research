"""
Vexyl TTS benchmark (self-hosted, batch API)
============================================
Measures language support and latency of the Vexyl TTS server
(https://github.com/vexyl-ai/vexyl-tts) running locally against
the multilingual prompt set at:

    D:/Intern/benchmarking for mulingual/input

Vexyl wraps AI4Bharat's indic-parler-tts model and supports 22 Indic
languages + English (IN/US/GB). It does NOT support Spanish, so
`es.txt` is intentionally reported as "lang_not_supported" rather
than sent to the server.

Vexyl's REST API is async-batch:
  1. POST /batch/synthesize  ->  returns {"job_id": ...}
  2. Poll GET /batch/result/{id} until status == "completed"
  3. Decode base64 `audio_b64` into a .wav file

Per run, results land in ./results/tts_run_<timestamp>/ with:
  - results.csv     (lang, latency, sample_rate, audio bytes, status)
  - run.log         (console mirror)
  - summary.md      (markdown table)
Generated audio is saved to ./tts_output/<filename>.wav.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

INPUT_DIR = Path(r"D:\Intern\benchmarking for mulingual\input")
OUT_DIR = Path(__file__).parent / "tts_output"
RESULTS_ROOT = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)
RESULTS_ROOT.mkdir(exist_ok=True)

API_KEY = os.getenv("VEXYL_API_KEY", "").strip()
# Base URL of the Vexyl server (no path). Endpoints /batch/synthesize and
# /batch/result/<id> are appended.
BASE_URL = os.getenv("VEXYL_BASE_URL", "http://localhost:8092").rstrip("/")
STYLE = os.getenv("VEXYL_STYLE", "default")
MAX_CHARS = int(os.getenv("VEXYL_MAX_CHARS", "400"))
POLL_INTERVAL = float(os.getenv("VEXYL_POLL_INTERVAL_S", "0.25"))
POLL_TIMEOUT = float(os.getenv("VEXYL_POLL_TIMEOUT_S", "180"))

# Map filename language suffix -> Vexyl language code.
# Spanish is intentionally absent — Vexyl is Indic-only.
LANG_MAP = {
    "en": "en-IN",
    "hi": "hi-IN",
    "ta": "ta-IN",
    # Other Indic codes if you add more test files:
    # "bn": "bn-IN", "kn": "kn-IN", "te": "te-IN", "ml": "ml-IN", ...
}

# Per-run output folder.
RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = RESULTS_ROOT / f"tts_run_{RUN_STAMP}"
RUN_DIR.mkdir(exist_ok=True)
CSV_PATH = RUN_DIR / "results.csv"
LOG_PATH = RUN_DIR / "run.log"
MD_PATH = RUN_DIR / "summary.md"

FILENAME_RE = re.compile(r"_([a-z]{2,3})\.txt$", re.IGNORECASE)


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
                enc = getattr(s, "encoding", "ascii") or "ascii"
                s.write(data.encode(enc, errors="replace").decode(enc, errors="replace"))
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_lang_suffix(filename: str) -> str | None:
    m = FILENAME_RE.search(filename)
    return m.group(1).lower() if m else None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) < 2:
        return values[0]
    qs = statistics.quantiles(values, n=100, method="inclusive")
    return qs[int(p) - 1]


def auth_headers() -> dict:
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["X-API-Key"] = API_KEY
    return h


def health_check() -> dict | None:
    try:
        r = requests.get(f"{BASE_URL}/health", headers=auth_headers(), timeout=5)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return None


def submit_job(text: str, lang_code: str) -> str:
    payload = {"text": text, "lang": lang_code, "style": STYLE}
    r = requests.post(
        f"{BASE_URL}/batch/synthesize",
        json=payload,
        headers=auth_headers(),
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    job_id = data.get("job_id")
    if not job_id:
        raise RuntimeError(f"No job_id in submit response: {data}")
    return job_id


def wait_for_result(job_id: str) -> dict:
    """Poll /batch/result/<id> until completed; returns the final JSON."""
    deadline = time.perf_counter() + POLL_TIMEOUT
    while time.perf_counter() < deadline:
        r = requests.get(
            f"{BASE_URL}/batch/result/{job_id}",
            headers=auth_headers(),
            timeout=10,
        )
        if r.status_code in (200, 202):
            data = r.json()
            status = data.get("status")
            if status == "completed":
                return data
            if status == "failed":
                raise RuntimeError(
                    f"Job failed: {data.get('error_message', 'unknown')}"
                )
        else:
            raise RuntimeError(f"Result poll returned HTTP {r.status_code}: {r.text[:200]}")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"Job {job_id} didn't complete within {POLL_TIMEOUT}s")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run() -> None:
    print(f"[INFO] Run folder: {RUN_DIR}")
    print(f"[INFO] Vexyl base URL: {BASE_URL}")

    health = health_check()
    if health:
        print(f"[OK] /health: model={health.get('model')} device={health.get('device')} "
              f"uptime={health.get('uptime_seconds', 0):.0f}s")
    else:
        print("[WARN] /health did not respond - is the Vexyl server running?")

    files = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() == ".txt")
    print(f"[INFO] Found {len(files)} text files. Style = {STYLE}\n")

    rows: list[dict] = []

    for path in files:
        suffix = parse_lang_suffix(path.name)
        lang_code = LANG_MAP.get(suffix) if suffix else None

        text = path.read_text(encoding="utf-8").strip()
        sent = text[:MAX_CHARS]

        # Spanish (and anything else not in LANG_MAP) is intentionally skipped:
        # Vexyl is Indic-only, so this is a "language not supported" result.
        if lang_code is None:
            rows.append({
                "file": path.name,
                "input_lang": suffix or "",
                "vexyl_lang": "",
                "chars_sent": len(sent),
                "latency_s": 0.0,
                "tts_ttfb_ms": 0,
                "sample_rate": 0,
                "audio_bytes": 0,
                "status": "lang_not_supported",
                "error": f"No Vexyl mapping for '{suffix}' (Vexyl is Indic-only)",
            })
            print(f"  {path.name:55s}  lang={suffix:3s}  SKIPPED (not in Vexyl LANG_MAP)")
            continue

        status = "ok"
        latency = 0.0
        ttfb_ms = 0
        sample_rate = 0
        audio_bytes = 0
        error_msg = ""

        try:
            t0 = time.perf_counter()
            job_id = submit_job(sent, lang_code)
            result = wait_for_result(job_id)
            latency = time.perf_counter() - t0
            ttfb_ms = int(result.get("latency_ms", 0))
            sample_rate = int(result.get("sample_rate", 0))
            audio_b64 = result.get("audio_b64", "")
            if audio_b64:
                wav_bytes = base64.b64decode(audio_b64)
                out_path = OUT_DIR / f"{path.stem}.wav"
                out_path.write_bytes(wav_bytes)
                audio_bytes = len(wav_bytes)
            else:
                status = "no_audio_in_response"
        except requests.exceptions.ConnectionError as e:
            status = "connection_refused"
            error_msg = f"server not reachable at {BASE_URL}"
        except Exception as e:
            status = f"error: {type(e).__name__}"
            error_msg = str(e)[:300]

        rows.append({
            "file": path.name,
            "input_lang": suffix,
            "vexyl_lang": lang_code,
            "chars_sent": len(sent),
            "latency_s": round(latency, 3),
            "tts_ttfb_ms": ttfb_ms,
            "sample_rate": sample_rate,
            "audio_bytes": audio_bytes,
            "status": status,
            "error": error_msg,
        })
        print(
            f"  {path.name:55s}  lang={lang_code:5s}  "
            f"chars={len(sent):4d}  lat={latency:5.2f}s  "
            f"ttfb={ttfb_ms}ms  bytes={audio_bytes}  {status}"
        )

    if not rows:
        print("[WARN] No rows produced.")
        return

    # ----- CSV -----
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[OK] Wrote {CSV_PATH}")

    # ----- Summary -----
    ok = [r for r in rows if r["status"] == "ok"]
    skipped = [r for r in rows if r["status"] == "lang_not_supported"]
    failed = [r for r in rows if r["status"] not in ("ok", "lang_not_supported")]
    lats = [r["latency_s"] for r in ok]

    print("\n========== OVERALL ==========")
    print(f"Total:    {len(rows)}")
    print(f"OK:       {len(ok)}")
    print(f"Skipped:  {len(skipped)}  (language not supported by Vexyl)")
    print(f"Failed:   {len(failed)}")
    if lats:
        print(f"P50:      {percentile(lats, 50):.3f}s")
        print(f"P95:      {percentile(lats, 95):.3f}s")
        print(f"P99:      {percentile(lats, 99):.3f}s")
        print(f"Mean:     {statistics.mean(lats):.3f}s")

    print("\n========== PER LANGUAGE ==========")
    for r in rows:
        if r["status"] == "ok":
            flag = "supported"
        elif r["status"] == "lang_not_supported":
            flag = "NOT IN VEXYL"
        else:
            flag = "FAILED"
        print(f"  {r['input_lang']:3s} -> {r['vexyl_lang']:5s}  "
              f"lat={r['latency_s']:5.2f}s  {flag}")

    if failed:
        print("\n========== FAILURES ==========")
        for r in failed:
            print(f"  {r['file']}  {r['status']}  {r['error']}")

    # ----- Markdown summary -----
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(f"# Vexyl TTS Benchmark - {RUN_STAMP}\n\n")
        f.write(f"**Base URL:** `{BASE_URL}`  \n")
        f.write(f"**Style:** `{STYLE}`  \n")
        f.write(f"**Input dir:** `{INPUT_DIR}`  \n")
        f.write(f"**Files:** {len(rows)} | **OK:** {len(ok)} | "
                f"**Skipped:** {len(skipped)} | **Failed:** {len(failed)}\n\n")
        if lats:
            f.write("## Overall latency (end-to-end submit -> result)\n\n")
            f.write("| Metric | Value (s) |\n|---|---|\n")
            f.write(f"| P50  | {percentile(lats, 50):.3f} |\n")
            f.write(f"| P95  | {percentile(lats, 95):.3f} |\n")
            f.write(f"| P99  | {percentile(lats, 99):.3f} |\n")
            f.write(f"| Mean | {statistics.mean(lats):.3f} |\n\n")
        f.write("## Per language\n\n")
        f.write("| Input lang | Vexyl code | End-to-end latency (s) | TTFB (ms) | Status |\n")
        f.write("|---|---|---|---|---|\n")
        for r in rows:
            if r["status"] == "ok":
                flag = "supported"
            elif r["status"] == "lang_not_supported":
                flag = "NOT IN VEXYL"
            else:
                flag = "FAILED"
            f.write(f"| `{r['input_lang']}` | `{r['vexyl_lang'] or '-'}` | "
                    f"{r['latency_s']:.2f} | {r['tts_ttfb_ms']} | {flag} |\n")
        if failed:
            f.write("\n## Failures\n\n")
            for r in failed:
                f.write(f"- `{r['file']}` - {r['status']} - {r['error']}\n")
        if skipped:
            f.write("\n## Skipped (Vexyl doesn't support these languages)\n\n")
            for r in skipped:
                f.write(f"- `{r['file']}` (`{r['input_lang']}`)\n")
    print(f"[OK] Wrote {MD_PATH}")
    print(f"[OK] Wrote {LOG_PATH}")


def main() -> None:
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
