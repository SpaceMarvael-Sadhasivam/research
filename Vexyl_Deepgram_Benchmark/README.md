# Vexyl TTS + Deepgram STT — Multilingual Benchmark

Measures **language support** and **latency** for two cloud services on the
existing multilingual corpus in this repo.

## Folder layout

```
Vexyl_Deepgram_Benchmark/
├── requirements.txt
├── .env.example                 # copy to .env and fill in keys
├── deepgram_stt_benchmark.py    # runs against audio/labeled/
├── vexyl_tts_benchmark.py       # runs against input/
├── tts_output/                  # generated Vexyl audio is saved here
└── results/                     # CSV outputs
```

## Setup (PowerShell, one-time)

```powershell
cd "D:\Intern\benchmarking for mulingual\Vexyl_Deepgram_Benchmark"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# edit .env and paste DEEPGRAM_API_KEY + VEXYL_API_KEY
```

If PowerShell blocks the activate script:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Run

```powershell
python deepgram_stt_benchmark.py
python vexyl_tts_benchmark.py
```

Outputs:
- `results/deepgram_stt_results.csv` (one row per audio file)
- `results/vexyl_tts_results.csv` (one row per text file)
- `tts_output/*.mp3` for ear-checking Vexyl output
- Console summary with overall P50/P95/P99 + per-language status

---

## How it's built — talking points for the team

### Inputs (read-only)
- **STT corpus:** `audio/labeled/` — 42 MP3 files, 3 samples each across 14
  language buckets (bn, de, en, es, fr, hi, hinglish, ja, kn, ko, ml, ta,
  tanglish, te). Filenames encode the ground-truth language: `<lang>_<n>.mp3`.
- **TTS corpus:** `input/` — 4 plain-text instructional notes (en, es, hi, ta).
  The language code is the suffix before `.txt`.

### Deepgram STT script
1. **Language hint per file.** Filename prefix is parsed and mapped to a
   Deepgram language code via `LANG_MAP`. For `hinglish` and `tanglish` we send
   `multi` (Deepgram Nova-3's code-switching code) since there's no dedicated
   code-mixed code.
2. **Audio duration** is read straight from the MP3 header with `mutagen` — no
   FFmpeg or decoding needed.
3. **One API call per file** via the official `deepgram-sdk` v4
   (`client.listen.rest.v("1").transcribe_file`). We wrap the call in
   `time.perf_counter()` so the recorded latency is the full network +
   inference round trip from the client's perspective.
4. **Per-file metrics** captured: audio duration, end-to-end latency, RTF
   (latency / duration), the transcript, and either `ok` or the exception text.
5. **Summary statistics** use `statistics.quantiles(method="inclusive")` so
   P50/P95/P99 are computed correctly even on small samples. Per-language we
   report `ok/total` (= "did Deepgram return a transcript at all in that
   language?") and mean latency.

### Vexyl TTS script (self-hosted)
1. **Self-host first.** Vexyl AI's public cloud API (`api.vexyl.ai`) doesn't
   resolve, so we run Vexyl's server locally and point `VEXYL_TTS_URL` at it
   (default `http://localhost:8080/tts`). The Bearer auth header is only added
   if `VEXYL_API_KEY` is set — self-hosts that don't require auth just leave it
   blank.
2. **Same filename → language parse** strategy, using a regex on the trailing
   `_<lang>.txt`.
3. **Char-budget cap.** Each text file is truncated to `VEXYL_MAX_CHARS`
   (default 400) before sending. Reason: latency scales with input length, and
   we want comparable numbers across languages. Bump it in `.env` for stress
   tests.
4. **Generic REST payload.** The default `build_payload()` is OpenAI-shaped
   (`{model, input, voice, language, response_format}`). **Action item:** once
   your Vexyl self-host is running, check its actual API and adjust
   `build_payload()` + `VOICE_MAP` to match — this is intentionally the only
   place to edit.
4. **Latency = full HTTP round-trip** (request send → audio bytes received),
   measured with `time.perf_counter()`.
5. **Saved audio** is written to `tts_output/` so anyone can listen and judge
   naturalness/accent — that part is qualitative and not in the CSV.
6. **Summary** mirrors the STT script: overall P50/P95/P99, per-language
   support flag (`ok` vs. `FAILED`), and a failure list with the HTTP body so
   bad payloads are easy to debug.

### What this benchmark does NOT do
- **No WER/CER for STT.** That needs human-verified transcripts of each MP3.
  When you have a `ground_truth.json`, we can add `jiwer` in 10 minutes.
- **No MOS / naturalness scoring for TTS.** Listen to `tts_output/*.mp3`
  manually; automated MOS estimation (UTMOS, NISQA) is a separate model and
  isn't pulled in here on purpose.
- **No concurrency / load testing.** Calls are sequential, so the latency
  numbers reflect a single-user happy-path scenario. For RPS/throughput we'd
  need an async runner (`asyncio + httpx`) — flag if you want that.
- **No retries.** A flaky network blip shows up as a failure row, which is
  intentional for this run; running twice is the easiest sanity check.

### Why these design choices
- **Two separate scripts**, not one orchestrator — so a Deepgram outage doesn't
  block the TTS numbers and vice versa.
- **`.env` over hardcoded keys** — keys never enter git; `.env.example` is the
  template, and `.env` should be gitignored.
- **MP3 input for STT, MP3 output for TTS** — both APIs accept/return MP3
  natively, so we avoid an FFmpeg step that would itself add variable latency
  and confuse the numbers.
- **`time.perf_counter()` not `time.time()`** — monotonic, higher resolution,
  immune to system clock adjustments. Correct primitive for measuring durations.
- **Inclusive quantile method** — gives more useful P95/P99 on small samples
  (we only have ~42 STT calls and 4 TTS calls per run) than the default
  exclusive method, which returns NaN at the tails for tiny `n`.
