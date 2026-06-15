# Installing Vexyl TTS locally (Windows / PowerShell)

Vexyl's official docs target macOS/Linux and use `setup.sh` + `run.sh`.
On Windows we replicate those steps manually. Vexyl is pure Python +
PyTorch, so it works fine on Windows once the bash scripts are translated.

## Prerequisites

- **Python 3.10+** (you already have it: the .venv in this folder uses it)
- **git** (for cloning the repo and installing parler-tts from source)
- **~15 GB free disk space** (PyTorch CPU ~2 GB, model weights ~4-6 GB,
  dependencies ~1 GB, audio caches/buffers ~1 GB)
- **GPU is optional but ~10x faster.** Default CPU install works.

## Step 1 - Clone Vexyl beside this folder

Don't clone inside `Vexyl_Deepgram_Benchmark/` — keep it as a sibling so
their git histories don't tangle.

```powershell
cd "D:\Intern\benchmarking for mulingual"
git clone https://github.com/vexyl-ai/vexyl-tts.git
cd vexyl-tts
```

## Step 2 - Create Vexyl's own venv

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## Step 3 - Install PyTorch CPU first (heavy)

PyTorch needs the dedicated install URL or pip picks the wrong wheel.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you have an NVIDIA GPU and want CUDA acceleration:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Step 4 - Install Vexyl's own requirements

```powershell
pip install -r requirements.txt
```

This pulls `parler-tts` from GitHub (~5 min) plus transformers, soundfile,
websockets, numpy, safetensors, huggingface_hub.

## Step 5 - Create Vexyl's .env

Inside the `vexyl-tts/` folder (NOT inside `Vexyl_Deepgram_Benchmark/`),
copy the template:

```powershell
copy .env.example .env
```

Defaults are fine: `VEXYL_TTS_HOST=127.0.0.1`, `VEXYL_TTS_PORT=8092`,
`VEXYL_TTS_DEVICE=auto`. Leave `VEXYL_TTS_API_KEY` commented out for
local testing — we'll wire it up later if needed.

## Step 6 - Start the server

```powershell
python vexyl_tts_server.py
```

**First run will download ~4-6 GB of model weights from HuggingFace** to
`%USERPROFILE%\.cache\huggingface\`. This is one-time. Subsequent starts
take ~30 seconds.

The server prints when it's ready, something like:
```
[VEXYL] Listening on 127.0.0.1:8092 (HTTP + WS)
```

Leave this terminal running. Open a NEW PowerShell window for step 7.

## Step 7 - Smoke-test the endpoint

In a new terminal:

```powershell
curl http://localhost:8092/health
```

You should see JSON like `{"status":"ok","model":"indic-parler-tts","device":"cpu",...}`.

## Step 8 - Run the benchmark

```powershell
cd "D:\Intern\benchmarking for mulingual\Vexyl_Deepgram_Benchmark"
.\.venv\Scripts\Activate.ps1
python vexyl_tts_benchmark.py
```

Output lands in `results/tts_run_<timestamp>/`. Generated audio is saved
as `.wav` files in `tts_output/`.

## Known limitations / things to flag with your team

- **Spanish is not supported.** Vexyl wraps AI4Bharat's indic-parler-tts
  which only ships Indic languages + English (IN/US/GB). The `es.txt`
  file will be reported as `lang_not_supported` rather than failing —
  this is correct.
- **CPU latency is slow.** Parler-TTS on CPU is typically 5-30s per
  request depending on text length. Spinning up a GPU drops this to
  sub-second.
- **First-token latency on cold start.** The very first call loads the
  model into memory (~30s extra). The benchmark's reported latency for
  the first row of the run will include this — re-run if you want clean
  warm-cache numbers.
- **22 Indic languages available** — if you want to expand the benchmark
  beyond en/hi/ta, drop more text files into `input/` with names like
  `..._bn.txt`, `..._kn.txt` and add the mapping to `LANG_MAP` in
  `vexyl_tts_benchmark.py`.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ConnectionError: [WinError 10061]` from benchmark | Server not running | Run step 6 in a separate terminal first |
| `curl: (7) Failed to connect` | Server on different port | Check Vexyl's startup log for `Listening on ...:PORT`, update `VEXYL_BASE_URL` in `.env` |
| First call hangs >2 min | Model still downloading | Watch Vexyl's terminal — initial HF download is ~5 min on 50 Mbps |
| `OOM` or process killed | Not enough RAM (parler-tts needs ~8 GB) | Close other apps, or switch to GPU |
| `HTTP 403` | API key mismatch | Either uncomment `VEXYL_TTS_API_KEY` in Vexyl's .env AND set `VEXYL_API_KEY` in this folder's .env to the same value, or leave both blank |
