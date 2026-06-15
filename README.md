# TTS Multilingual Benchmark Scripts
### Models: CosyVoice 2 · Chatterbox · Higgs Audio V2
### Languages: Tamil · English · Hindi · Spanish

---

## Your Folder Structure

```
D:\Intern\benchmarking for mulingual\
│
├── input\                                              ← PUT YOUR TXT FILES HERE
│   ├── Communication_clarifiaction_Notes_optimized_en.txt
│   ├── Communication_clarifiaction_Notes_optimized_es.txt
│   ├── Communication_clarifiaction_Notes_optimized_hi.txt
│   └── Communication_clarifiaction_Notes_optimized_ta.txt
│
├── output\                                             ← AUTO-CREATED ON RUN
│   ├── cosyvoice2\
│   │   ├── en\  seg_000.wav, seg_001.wav ...
│   │   ├── hi\  seg_000.wav ...
│   │   ├── es\  seg_000.wav ...
│   │   ├── ta\  seg_000.wav ...
│   │   └── cosyvoice2_benchmark_report.json
│   │
│   ├── chatterbox\
│   │   ├── en\  seg_000.wav ...
│   │   ├── hi\  ...
│   │   ├── es\  ...
│   │   ├── ta\  ...
│   │   └── chatterbox_benchmark_report.json
│   │
│   └── higgs_audio_v2\
│       ├── en\  seg_000.wav ...
│       ├── hi\  ...
│       ├── es\  ...
│       ├── ta\  ...
│       └── higgs_audio_v2_benchmark_report.json
│
└── scripts\                                            ← PUT SCRIPTS HERE
    ├── cosyvoice2_tts.py
    ├── chatterbox_tts.py
    ├── higgs_audio_v2_tts.py
    └── requirements_tts_bench.txt
```

---

## Install Dependencies

```bash
pip install -r requirements_tts_bench.txt
```

---

## Run Each Script

### CosyVoice 2
```bash
# 1. Clone and set up CosyVoice repo first:
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt

# 2. Copy cosyvoice2_tts.py into the CosyVoice folder, then run:
python cosyvoice2_tts.py
```

### Chatterbox
```bash
pip install chatterbox-tts
python chatterbox_tts.py

# For better Tamil/Hindi/Spanish quality, add a reference speaker WAV:
python chatterbox_tts.py --ref_audio "D:\path\to\speaker.wav" --langs ta hi
```

### Higgs Audio V2
```bash
pip install transformers>=4.40 accelerate soundfile
python higgs_audio_v2_tts.py
# ~6 GB model downloads automatically on first run
```

---

## Output Per Script

| File | Description |
|---|---|
| `output\<model>\<lang>\seg_NNN.wav` | Generated speech audio per segment |
| `output\<model>\<model>_benchmark_report.json` | RTF, timing, and per-segment metrics |

---

## Benchmark Metrics

| Metric | Meaning |
|---|---|
| **RTF** | inference_time ÷ audio_duration — lower = faster |
| **RTF < 1.0** | Faster than real-time (good for production) |
| **Inf(s)** | Seconds the model took to generate audio |
| **Audio(s)** | Duration of the generated WAV |

---

## ⚠ Notes

- **Higgs Audio V2** — License unconfirmed. Check before production:
  https://huggingface.co/bosonai/higgs-audio-v2
- **Tamil quality** — CosyVoice 2 has the broadest confirmed multilingual training.
  For Chatterbox, supply a Tamil reference WAV via `--ref_audio`.
- **GPU** — All scripts default to CUDA. CPU fallback is automatic but much slower.
