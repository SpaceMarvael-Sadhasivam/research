"""
facebook/nllb-200-distilled-600M Multilingual Translation Benchmark
─────────────────────────────────────────────────────────────────────
Source: English (../input/Communication_clarifiaction_Notes_optimized_en.txt)
Targets (11): hi, fr, de, es, bn, ja, ko, ta, te, kn, ml

ONE model handles all 11 targets via FLORES-200 BCP-47 + script codes
(eng_Latn → hin_Deva, ben_Beng, tam_Taml, ...). The decoder's first token
is forced to the target-language code via `forced_bos_token_id`.

References are shared with the helsinki-NLP run:
  Gold   : es/hi/ta from ../input/
  Silver : the rest from ../helsinki-NLP/outputs/silver_refs/

Output mirrors the helsinki-NLP report format for direct comparison via
the project-root compare.py script.
"""

import os, sys, gc, json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import torch
import psutil
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu.metrics import BLEU, CHRF, TER

# ─── Paths & Config ───────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
PROJECT_ROOT  = ROOT.parent
INPUT_DIR     = PROJECT_ROOT / "input"
SILVER_DIR    = PROJECT_ROOT / "helsinki-NLP" / "outputs" / "silver_refs"
SRC_FILE      = INPUT_DIR / "Communication_clarifiaction_Notes_optimized_en.txt"
OUT_DIR       = ROOT / "outputs"
TRANS_DIR     = OUT_DIR / "translations"
REPORT_FILE   = OUT_DIR / "benchmark_report.json"
SUMMARY_FILE  = OUT_DIR / "summary.txt"

OUT_DIR.mkdir(exist_ok=True)
TRANS_DIR.mkdir(exist_ok=True)

MODEL_ID   = "facebook/nllb-200-distilled-600M"
DEVICE     = "cpu"               # explicit; CUDA optional later
DTYPE      = torch.float32
NUM_BEAMS  = 4
MAX_LENGTH = 512

SRC_LANG = "eng_Latn"
NLLB_LANG = {
    "hi": "hin_Deva",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "bn": "ben_Beng",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
}

LANG_NAMES = {
    "hi": "Hindi",   "fr": "French",   "de": "German",  "es": "Spanish",
    "bn": "Bengali", "ja": "Japanese", "ko": "Korean",
    "ta": "Tamil",   "te": "Telugu",   "kn": "Kannada", "ml": "Malayalam",
}

BLEU_TOKENIZER = {"ja": "ja-mecab", "ko": "char", "zh": "char"}

GOLD_LANGS = {"es", "hi", "ta"}
GOLD_FILES = {
    "es": INPUT_DIR / "Communication_clarifiaction_Notes_optimized_es.txt",
    "hi": INPUT_DIR / "Communication_clarifiaction_Notes_optimized_hi.txt",
    "ta": INPUT_DIR / "Communication_clarifiaction_Notes_optimized_ta.txt",
}


# ─── Helpers ──────────────────────────────────────────────────────────────────
def read_sentences(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def model_size_mb(model) -> float:
    n = sum(p.numel() * p.element_size() for p in model.parameters())
    n += sum(b.numel() * b.element_size() for b in model.buffers())
    return n / (1024 * 1024)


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


def load_references(src_lines: list[str]) -> dict[str, list[str]]:
    refs = {}
    for lang, fp in GOLD_FILES.items():
        if fp.exists():
            ref_lines = read_sentences(fp)
            n = min(len(ref_lines), len(src_lines))
            refs[lang] = ref_lines[:n]
            print(f"  [GOLD]   {lang}: {n} reference lines from {fp.name}")
    silver_targets = [l for l in NLLB_LANG if l not in refs]
    for lang in silver_targets:
        cache = SILVER_DIR / f"silver_{lang}.txt"
        if cache.exists():
            refs[lang] = cache.read_text(encoding="utf-8").splitlines()
            print(f"  [SILVER] {lang}: {len(refs[lang])} lines from {cache.name}")
        else:
            refs[lang] = []
            print(f"  [WARN]   {lang}: silver ref missing ({cache}); quality skipped")
    return refs


def benchmark_language(lang, src_lines, reference, model, tokenizer, size_mb):
    print(f"\n━━━ {lang.upper()} ({LANG_NAMES[lang]}) ━━━")
    tgt_code = NLLB_LANG[lang]
    print(f"   tgt_lang = {tgt_code}")

    tokenizer.src_lang = SRC_LANG
    forced_bos = tokenizer.convert_tokens_to_ids(tgt_code)

    hyps, latencies, out_tok_counts = [], [], []
    pbar = tqdm(src_lines, desc="   translating", leave=False)
    for ln in pbar:
        inputs = tokenizer(ln, return_tensors="pt", truncation=True,
                           max_length=MAX_LENGTH).to(DEVICE)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                num_beams=NUM_BEAMS,
                max_length=MAX_LENGTH,
                early_stopping=True,
            )
        latencies.append(time.time() - t0)
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        hyps.append(decoded)
        out_tok_counts.append(out.shape[1])

    total_time = sum(latencies)
    out_path = TRANS_DIR / f"translation_{lang}.txt"
    out_path.write_text("\n".join(hyps), encoding="utf-8")
    print(f"   Saved → {out_path.name}")

    quality = {}
    if reference:
        n = min(len(reference), len(hyps))
        ref_a, hyp_a = reference[:n], hyps[:n]
        bleu_tok = BLEU_TOKENIZER.get(lang, "13a")
        try:
            bleu = BLEU(tokenize=bleu_tok)
        except Exception:
            if bleu_tok != "13a":
                print(f"   ⚠ BLEU tokenizer {bleu_tok!r} unavailable; using '13a'")
            bleu = BLEU(tokenize="13a")
        chrf = CHRF(word_order=2)
        ter  = TER()
        try:    bleu_score = bleu.corpus_score(hyp_a, [ref_a]).score
        except Exception as e: bleu_score = None; print(f"   BLEU error: {e}")
        try:    chrf_score = chrf.corpus_score(hyp_a, [ref_a]).score
        except Exception as e: chrf_score = None; print(f"   chrF error: {e}")
        try:    ter_score  = ter.corpus_score(hyp_a, [ref_a]).score
        except Exception as e: ter_score = None; print(f"   TER error: {e}")
        quality = {
            "BLEU":   round(bleu_score, 3) if bleu_score is not None else None,
            "chrF++": round(chrf_score, 3) if chrf_score is not None else None,
            "TER":    round(ter_score, 3)  if ter_score  is not None else None,
            "ref_type": "gold" if lang in GOLD_LANGS else "silver",
            "n_pairs": n,
        }

    lat = percentiles(latencies)
    perf = {
        "load_time_s":      None,                 # filled by caller
        "model_size_MB":    round(size_mb, 1),
        "n_sentences":      len(src_lines),
        "total_time_s":     round(total_time, 3),
        "throughput_sent_per_s": round(len(src_lines) / total_time, 3) if total_time else 0,
        "throughput_tok_per_s":  round(sum(out_tok_counts) / total_time, 1) if total_time else 0,
        "latency_per_sent_s":    {k: round(v, 4) for k, v in lat.items()},
        "peak_VRAM_MB":     0.0,
        "RAM_MB":           round(get_ram_mb(), 1),
        "device":           DEVICE,
        "dtype":            str(DTYPE).replace("torch.", ""),
        "num_beams":        NUM_BEAMS,
    }
    return {
        "language":      lang,
        "language_name": LANG_NAMES[lang],
        "model":         MODEL_ID,
        "tgt_lang_code": tgt_code,
        "performance":   perf,
        "quality":       quality,
    }


def main():
    print("=" * 70)
    print("  facebook/nllb-200-distilled-600M Translation Benchmark")
    print("=" * 70)
    print(f"  Device : {DEVICE.upper()}")
    print(f"  Dtype  : {DTYPE}")
    print(f"  Source : {SRC_FILE.name}")
    print(f"  Targets: {list(NLLB_LANG.keys())}")
    print("=" * 70)

    if not SRC_FILE.exists():
        print(f"❌ Source file not found: {SRC_FILE}")
        sys.exit(1)

    src_lines = read_sentences(SRC_FILE)
    print(f"\n📖 Source: {len(src_lines)} non-empty lines")

    print("\n📚 Loading references...")
    references = load_references(src_lines)

    print(f"\n🔄 Loading {MODEL_ID}  (~2.4 GB on first run)...")
    ram_before = get_ram_mb()
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    model.eval()
    load_time = time.time() - t0
    size_mb   = model_size_mb(model)
    print(f"   Loaded in {load_time:.2f}s | size = {size_mb:.1f} MB | RAM = +{get_ram_mb()-ram_before:.0f} MB")

    results, bench_t0 = [], time.time()
    for lang in NLLB_LANG:
        try:
            r = benchmark_language(lang, src_lines, references.get(lang, []),
                                   model, tokenizer, size_mb)
            r["performance"]["load_time_s"] = round(load_time, 3)
            results.append(r)
        except Exception as e:
            import traceback
            print(f"\n❌ {lang} FAILED: {e}")
            traceback.print_exc()
            results.append({"language": lang, "model": MODEL_ID, "error": str(e)})
    bench_total = time.time() - bench_t0

    report = {
        "system": "NLLB-200-distilled-600M",
        "device": DEVICE,
        "dtype":  str(DTYPE).replace("torch.", ""),
        "n_source_sentences":     len(src_lines),
        "shared_model_load_s":    round(load_time, 3),
        "shared_model_size_MB":   round(size_mb, 1),
        "total_benchmark_time_s": round(bench_total, 2),
        "results": results,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📁 Report → {REPORT_FILE}")

    print("\n" + "=" * 100)
    print(f"  📊 SUMMARY  ({DEVICE.upper()}, {len(src_lines)} sentences each)")
    print("=" * 100)
    hdr = f"  {'Lang':<5}{'Code':<11}{'Sent/s':>9}{'P50(s)':>9}{'P95(s)':>9}"
    print(hdr); print("-" * 50)
    rows = [hdr, "-" * 50]
    for r in results:
        if "error" in r:
            row = f"  {r['language']:<5}{'ERROR':<11}"
            print(row); rows.append(row); continue
        p = r["performance"]
        row = (f"  {r['language']:<5}{r['tgt_lang_code']:<11}"
               f"{p['throughput_sent_per_s']:>9.2f}"
               f"{p['latency_per_sent_s']['p50']:>9.3f}"
               f"{p['latency_per_sent_s']['p95']:>9.3f}")
        print(row); rows.append(row)
    print("-" * 50)
    print(f"\n  Shared model load: {load_time:.1f}s | size: {size_mb:.0f} MB")
    print(f"  Total benchmark wall-clock: {bench_total:.1f}s")
    rows += [
        "-" * 50,
        f"Shared model load: {load_time:.1f}s | size: {size_mb:.0f} MB",
        f"Total benchmark wall-clock: {bench_total:.1f}s",
    ]
    SUMMARY_FILE.write_text("\n".join(rows), encoding="utf-8")
    print(f"  Summary → {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
