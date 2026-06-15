"""
Helsinki-NLP/opus-mt-* Multilingual Translation Benchmark
─────────────────────────────────────────────────────────
Source: English (input/Communication_clarifiaction_Notes_optimized_en.txt)
Targets (11): hi, ta, te, kn, ml, bn, fr, de, es, ko, ja

Quality metrics:
  • BLEU (sacreBLEU)         — n-gram precision
  • chrF++                    — char F-score (good for morph-rich langs)
  • TER                       — translation edit rate

Performance metrics:
  • Model load time (s)
  • Per-sentence latency: mean / P50 / P95 / P99
  • Throughput: sentences/sec, tokens/sec
  • Peak RAM / VRAM (MB)
  • Model size on disk (MB)

References:
  • Gold   : es, hi, ta (existing files in input/)
  • Silver : de, fr, bn, ja, ko, te, kn, ml (generated via Google Translate)
"""

import os
import sys
import gc
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import torch
import psutil
import numpy as np
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer
from sacrebleu.metrics import BLEU, CHRF, TER
from deep_translator import GoogleTranslator

# ─── Paths & Config ───────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
INPUT_DIR     = ROOT.parent / "input"
SRC_FILE      = INPUT_DIR / "Communication_clarifiaction_Notes_optimized_en.txt"
OUT_DIR       = ROOT / "outputs"
TRANS_DIR     = OUT_DIR / "translations"
REF_DIR       = OUT_DIR / "silver_refs"
REPORT_FILE   = OUT_DIR / "benchmark_report.json"
SUMMARY_FILE  = OUT_DIR / "summary.txt"

DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE         = torch.float16 if DEVICE == "cuda" else torch.float32
NUM_BEAMS     = 4
MAX_LENGTH    = 512

OUT_DIR.mkdir(exist_ok=True)
TRANS_DIR.mkdir(exist_ok=True)
REF_DIR.mkdir(exist_ok=True)

# Model strategy per target language
# (model_id, lang_token)  — lang_token only used for multi-target models like opus-mt-en-dra
LANG_MODELS = {
    "hi": ("Helsinki-NLP/opus-mt-en-hi",  None),
    "fr": ("Helsinki-NLP/opus-mt-en-fr",  None),
    "de": ("Helsinki-NLP/opus-mt-en-de",  None),
    "es": ("Helsinki-NLP/opus-mt-en-es",  None),
    "bn": ("Helsinki-NLP/opus-mt-en-inc",       ">>ben<<"),  # Indo-Aryan group; en-bn doesn't exist
    "ja": ("Helsinki-NLP/opus-mt-en-jap",        None),
    "ko": ("Helsinki-NLP/opus-mt-tc-big-en-ko",  None),       # tc-big variant; en-ko doesn't exist
    "ta": ("Helsinki-NLP/opus-mt-en-dra", ">>tam<<"),
    "te": ("Helsinki-NLP/opus-mt-en-dra", ">>tel<<"),
    "kn": ("Helsinki-NLP/opus-mt-en-dra", ">>kan<<"),
    "ml": ("Helsinki-NLP/opus-mt-en-dra", ">>mal<<"),
}

# sacreBLEU tokenizer per language family (zh/ja/ko need char tokenizer)
BLEU_TOKENIZER = {
    "ja": "ja-mecab",  # falls back to "13a" if mecab not installed
    "ko": "char",
    "zh": "char",
}

LANG_NAMES = {
    "hi": "Hindi",   "fr": "French",   "de": "German",  "es": "Spanish",
    "bn": "Bengali", "ja": "Japanese", "ko": "Korean",
    "ta": "Tamil",   "te": "Telugu",   "kn": "Kannada", "ml": "Malayalam",
}

GOOGLE_LANG = {  # mapping for deep_translator / Google
    "hi": "hi", "fr": "fr", "de": "de", "es": "es", "bn": "bn",
    "ja": "ja", "ko": "ko", "ta": "ta", "te": "te", "kn": "kn", "ml": "ml",
}

GOLD_LANGS = {"es", "hi", "ta"}  # we have human(ish) reference files

# ─── Helpers ──────────────────────────────────────────────────────────────────
def read_sentences(path: Path) -> list[str]:
    """One non-empty line = one sentence/paragraph. We benchmark at line level."""
    text = path.read_text(encoding="utf-8")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def model_size_mb(model) -> float:
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    n_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return n_bytes / (1024 * 1024)


def get_vram_mb() -> float:
    if DEVICE != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def get_ram_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def percentiles(arr):
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "p50":  float(np.percentile(a, 50)),
        "p95":  float(np.percentile(a, 95)),
        "p99":  float(np.percentile(a, 99)),
        "min":  float(a.min()),
        "max":  float(a.max()),
    }


def get_bleu_tokenizer(lang: str) -> str:
    return BLEU_TOKENIZER.get(lang, "13a")


# ─── Reference loading / silver-ref generation ────────────────────────────────
def load_or_create_references(src_lines: list[str]) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}

    # Gold refs from input/
    gold_files = {
        "es": INPUT_DIR / "Communication_clarifiaction_Notes_optimized_es.txt",
        "hi": INPUT_DIR / "Communication_clarifiaction_Notes_optimized_hi.txt",
        "ta": INPUT_DIR / "Communication_clarifiaction_Notes_optimized_ta.txt",
    }
    for lang, fp in gold_files.items():
        if fp.exists():
            ref_lines = read_sentences(fp)
            # Align: if line counts mismatch, align by index up to min length
            n = min(len(ref_lines), len(src_lines))
            refs[lang] = ref_lines[:n]
            print(f"  [GOLD]   {lang}: {n} reference lines from {fp.name}")
        else:
            print(f"  [WARN]   {lang}: gold file missing — will generate silver")

    # Silver refs for the rest
    silver_targets = [l for l in LANG_MODELS if l not in refs]
    print(f"\n  [SILVER] generating refs for: {silver_targets}")
    for lang in silver_targets:
        cache = REF_DIR / f"silver_{lang}.txt"
        if cache.exists():
            refs[lang] = cache.read_text(encoding="utf-8").splitlines()
            print(f"    {lang}: cached ({len(refs[lang])} lines)")
            continue
        try:
            translator = GoogleTranslator(source="en", target=GOOGLE_LANG[lang])
            ref_lines = []
            for ln in tqdm(src_lines, desc=f"    silver→{lang}", leave=False):
                ref_lines.append(translator.translate(ln))
            cache.write_text("\n".join(ref_lines), encoding="utf-8")
            refs[lang] = ref_lines
            print(f"    {lang}: generated ({len(ref_lines)} lines) → {cache.name}")
        except Exception as e:
            print(f"    {lang}: silver-ref generation FAILED ({e}) — quality scores will be skipped")
            refs[lang] = []

    return refs


# ─── Per-language benchmark ───────────────────────────────────────────────────
def benchmark_language(lang: str, src_lines: list[str], reference: list[str]) -> dict:
    model_id, lang_token = LANG_MODELS[lang]
    print(f"\n━━━ {lang.upper()} ({LANG_NAMES[lang]}) ━━━")
    print(f"   Model: {model_id}" + (f"  token={lang_token}" if lang_token else ""))

    # Reset peak VRAM tracker
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()
    ram_before = get_ram_mb()

    # ── Load model ──
    t0 = time.time()
    tokenizer = MarianTokenizer.from_pretrained(model_id)
    model     = MarianMTModel.from_pretrained(
        model_id,
        torch_dtype=DTYPE,
        use_safetensors=True,  # bypass torch.load CVE gate (CVE-2025-32434)
    ).to(DEVICE)
    model.eval()
    load_time = time.time() - t0
    size_mb   = model_size_mb(model)
    print(f"   Loaded in {load_time:.2f}s | size = {size_mb:.1f} MB")

    # ── Translate sentence-by-sentence (timing each) ──
    hyps: list[str]    = []
    latencies: list[float] = []
    out_tok_counts: list[int] = []

    pbar = tqdm(src_lines, desc=f"   translating", leave=False)
    for ln in pbar:
        text_in = f"{lang_token} {ln}" if lang_token else ln
        inputs = tokenizer(text_in, return_tensors="pt", truncation=True,
                           max_length=MAX_LENGTH).to(DEVICE)

        t_start = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                num_beams=NUM_BEAMS,
                max_length=MAX_LENGTH,
                early_stopping=True,
            )
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.time() - t_start)

        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        hyps.append(decoded)
        out_tok_counts.append(out.shape[1])

    total_time = sum(latencies)
    total_out_tokens = sum(out_tok_counts)

    # ── Save translations ──
    out_path = TRANS_DIR / f"translation_{lang}.txt"
    out_path.write_text("\n".join(hyps), encoding="utf-8")
    print(f"   Saved → {out_path.name}")

    # ── Quality metrics (only if reference available) ──
    quality = {}
    if reference:
        n = min(len(reference), len(hyps))
        ref_aligned = reference[:n]
        hyp_aligned = hyps[:n]

        bleu_tok = get_bleu_tokenizer(lang)
        try:
            bleu = BLEU(tokenize=bleu_tok)
        except Exception:
            if bleu_tok != "13a":
                print(f"   ⚠ BLEU tokenizer {bleu_tok!r} unavailable; using '13a'")
            bleu = BLEU(tokenize="13a")
        chrf = CHRF(word_order=2)  # chrF++
        ter  = TER()

        try:
            bleu_score = bleu.corpus_score(hyp_aligned, [ref_aligned]).score
        except Exception as e:
            bleu_score = None; print(f"   BLEU error: {e}")
        try:
            chrf_score = chrf.corpus_score(hyp_aligned, [ref_aligned]).score
        except Exception as e:
            chrf_score = None; print(f"   chrF error: {e}")
        try:
            ter_score  = ter.corpus_score(hyp_aligned,  [ref_aligned]).score
        except Exception as e:
            ter_score = None; print(f"   TER error: {e}")

        quality = {
            "BLEU":  round(bleu_score, 3) if bleu_score is not None else None,
            "chrF++": round(chrf_score, 3) if chrf_score is not None else None,
            "TER":   round(ter_score, 3) if ter_score is not None else None,
            "ref_type": "gold" if lang in GOLD_LANGS else "silver",
            "n_pairs": n,
        }

    # ── Performance metrics ──
    lat = percentiles(latencies)
    n_sent = len(src_lines)
    perf = {
        "load_time_s":      round(load_time, 3),
        "model_size_MB":    round(size_mb, 1),
        "n_sentences":      n_sent,
        "total_time_s":     round(total_time, 3),
        "throughput_sent_per_s":   round(n_sent / total_time, 3) if total_time else 0,
        "throughput_tok_per_s":    round(total_out_tokens / total_time, 1) if total_time else 0,
        "latency_per_sent_s": {k: round(v, 4) for k, v in lat.items()},
        "peak_VRAM_MB":     round(get_vram_mb(), 1),
        "RAM_delta_MB":     round(get_ram_mb() - ram_before, 1),
        "device":           DEVICE,
        "dtype":            str(DTYPE).replace("torch.", ""),
        "num_beams":        NUM_BEAMS,
    }

    # ── Cleanup ──
    del model, tokenizer
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "language":  lang,
        "language_name": LANG_NAMES[lang],
        "model":     model_id,
        "lang_token": lang_token,
        "performance": perf,
        "quality":   quality,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  Helsinki-NLP/opus-mt-* Multilingual Translation Benchmark")
    print("=" * 70)
    print(f"  Device : {DEVICE.upper()}  ({torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'})")
    print(f"  Dtype  : {DTYPE}")
    print(f"  Source : {SRC_FILE.name}")
    print(f"  Targets: {list(LANG_MODELS.keys())}")
    print("=" * 70)

    if not SRC_FILE.exists():
        print(f"❌ Source file not found: {SRC_FILE}")
        sys.exit(1)

    src_lines = read_sentences(SRC_FILE)
    print(f"\n📖 Source: {len(src_lines)} non-empty lines")

    # Pre-warm CUDA
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ── References ──
    print("\n📚 Loading / generating references...")
    references = load_or_create_references(src_lines)

    # ── Run all languages ──
    results = []
    bench_t0 = time.time()
    for lang in LANG_MODELS:
        try:
            r = benchmark_language(lang, src_lines, references.get(lang, []))
            results.append(r)
        except Exception as e:
            import traceback
            print(f"\n❌ {lang} FAILED: {e}")
            traceback.print_exc()
            results.append({
                "language": lang,
                "model": LANG_MODELS[lang][0],
                "error": str(e),
            })
    bench_total = time.time() - bench_t0

    # ── Save full report ──
    report = {
        "device": DEVICE,
        "dtype": str(DTYPE).replace("torch.", ""),
        "n_source_sentences": len(src_lines),
        "total_benchmark_time_s": round(bench_total, 2),
        "results": results,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📁 Report → {REPORT_FILE}")

    # ── Console summary table ──
    print("\n" + "=" * 100)
    print(f"  📊 SUMMARY  ({DEVICE.upper()}, {len(src_lines)} sentences each)")
    print("=" * 100)
    hdr = f"  {'Lang':<5}{'Code':<32}{'Sent/s':>9}{'P50(s)':>9}{'P95(s)':>9}"
    print(hdr)
    print("-" * 70)
    rows = []
    for r in results:
        if "error" in r:
            row = f"  {r['language']:<5}{r['model'][-32:]:<32}{'ERROR':>9}"
            print(row); rows.append(row); continue
        p = r["performance"]
        short_model = r["model"].replace("Helsinki-NLP/", "")
        row = (f"  {r['language']:<5}{short_model:<32}"
               f"{p['throughput_sent_per_s']:>9.2f}"
               f"{p['latency_per_sent_s']['p50']:>9.3f}"
               f"{p['latency_per_sent_s']['p95']:>9.3f}")
        print(row); rows.append(row)
    print("-" * 70)
    print(f"\n  Total benchmark wall-clock: {bench_total:.1f}s")

    # Persist summary table
    SUMMARY_FILE.write_text(
        "\n".join([hdr, "-" * 70] + rows + ["-" * 70,
                  f"Total benchmark wall-clock: {bench_total:.1f}s"]),
        encoding="utf-8",
    )
    print(f"  Summary → {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
