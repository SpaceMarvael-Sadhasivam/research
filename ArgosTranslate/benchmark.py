"""
ArgosTranslate Multilingual Translation Benchmark
──────────────────────────────────────────────────
CTranslate2-based offline runtime executing OPUS-MT (Helsinki-NLP) weights
that have been pre-converted into .argosmodel packages. Each en→XX pair has
its own package; the script auto-installs missing ones on first run.

Differences from the Helsinki/NLLB benchmarks:
  • CPU only (CTranslate2 INT8); no torch needed.
  • Per-language load = package install + first-translate warmup.
  • Languages without an Argos package (likely ta/te/kn/ml) are recorded
    as ERROR with a clear message — the rest still run.

References shared with helsinki-NLP (gold from ../input/, silver from
../helsinki-NLP/outputs/silver_refs/).
"""

import os, sys, gc, json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import psutil
import numpy as np
from tqdm import tqdm
from sacrebleu.metrics import BLEU, CHRF, TER

import argostranslate.package
import argostranslate.translate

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

SRC_CODE = "en"
TARGETS  = ["hi", "fr", "de", "es", "bn", "ja", "ko", "ta", "te", "kn", "ml"]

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


def dir_size_mb(path) -> float:
    if path is None:
        return 0.0
    p = Path(path)
    if not p.exists():
        return 0.0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024 * 1024)


def load_references(src_lines: list[str]) -> dict[str, list[str]]:
    refs = {}
    for lang, fp in GOLD_FILES.items():
        if fp.exists():
            ref_lines = read_sentences(fp)
            n = min(len(ref_lines), len(src_lines))
            refs[lang] = ref_lines[:n]
            print(f"  [GOLD]   {lang}: {n} reference lines from {fp.name}")
    silver_targets = [l for l in TARGETS if l not in refs]
    for lang in silver_targets:
        cache = SILVER_DIR / f"silver_{lang}.txt"
        if cache.exists():
            refs[lang] = cache.read_text(encoding="utf-8").splitlines()
            print(f"  [SILVER] {lang}: {len(refs[lang])} lines from {cache.name}")
        else:
            refs[lang] = []
            print(f"  [WARN]   {lang}: silver ref missing — quality skipped")
    return refs


def installed_pkg_for(src: str, tgt: str):
    for p in argostranslate.package.get_installed_packages():
        if p.from_code == src and p.to_code == tgt:
            return p
    return None


def install_package(src: str, tgt: str) -> tuple[bool, float, str | None]:
    """Returns (ok, install_time_s, error_or_None). install_time_s = 0 if cached."""
    if installed_pkg_for(src, tgt):
        return (True, 0.0, None)

    available = argostranslate.package.get_available_packages()
    pkg = next((p for p in available if p.from_code == src and p.to_code == tgt), None)
    if pkg is None:
        return (False, 0.0, f"no Argos package for {src}->{tgt}")

    t0 = time.time()
    try:
        download_path = pkg.download()
        argostranslate.package.install_from_path(download_path)
        return (True, time.time() - t0, None)
    except Exception as e:
        return (False, time.time() - t0, f"install failed: {e}")


def benchmark_language(lang: str, src_lines: list[str], reference: list[str]) -> dict:
    print(f"\n━━━ {lang.upper()} ({LANG_NAMES[lang]}) ━━━")
    print(f"   pair: {SRC_CODE}->{lang}")

    ok, install_time, err = install_package(SRC_CODE, lang)
    if not ok:
        print(f"   ❌ {err}")
        return {"language": lang, "model": f"argos-{SRC_CODE}-{lang}", "error": err}

    pkg = installed_pkg_for(SRC_CODE, lang)
    pkg_path = getattr(pkg, "package_path", None)
    size_mb = dir_size_mb(pkg_path)

    # Warmup translate — loads CT2 model into memory; counts toward "load time".
    ram_before = get_ram_mb()
    t0 = time.time()
    try:
        _ = argostranslate.translate.translate(src_lines[0], SRC_CODE, lang)
    except Exception as e:
        print(f"   ❌ warmup failed: {e}")
        return {"language": lang, "model": f"argos-{SRC_CODE}-{lang}",
                "error": f"warmup failed: {e}"}
    warmup_time = time.time() - t0
    load_time = install_time + warmup_time
    print(f"   Loaded in {load_time:.2f}s "
          f"(install={install_time:.2f}s + warmup={warmup_time:.2f}s) | size = {size_mb:.1f} MB")

    hyps, latencies = [], []
    pbar = tqdm(src_lines, desc="   translating", leave=False)
    for ln in pbar:
        t0 = time.time()
        out = argostranslate.translate.translate(ln, SRC_CODE, lang)
        latencies.append(time.time() - t0)
        hyps.append(out)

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
        "load_time_s":      round(load_time, 3),
        "install_time_s":   round(install_time, 3),
        "warmup_time_s":    round(warmup_time, 3),
        "model_size_MB":    round(size_mb, 1),
        "n_sentences":      len(src_lines),
        "total_time_s":     round(total_time, 3),
        "throughput_sent_per_s": round(len(src_lines) / total_time, 3) if total_time else 0,
        "latency_per_sent_s":    {k: round(v, 4) for k, v in lat.items()},
        "peak_VRAM_MB":     0.0,
        "RAM_delta_MB":     round(get_ram_mb() - ram_before, 1),
        "device":           "cpu",
        "runtime":          "CTranslate2 (INT8)",
    }
    gc.collect()

    return {
        "language":      lang,
        "language_name": LANG_NAMES[lang],
        "model":         f"argos-{SRC_CODE}-{lang} (opus-mt via CT2)",
        "performance":   perf,
        "quality":       quality,
    }


def main():
    print("=" * 70)
    print("  ArgosTranslate (CTranslate2 / opus-mt) Translation Benchmark")
    print("=" * 70)
    print(f"  Source : {SRC_FILE.name}")
    print(f"  Targets: {TARGETS}")
    print("=" * 70)

    if not SRC_FILE.exists():
        print(f"❌ Source file not found: {SRC_FILE}")
        sys.exit(1)

    src_lines = read_sentences(SRC_FILE)
    print(f"\n📖 Source: {len(src_lines)} non-empty lines")

    print("\n📚 Loading references...")
    references = load_references(src_lines)

    print("\n🔄 Updating Argos package index...")
    try:
        argostranslate.package.update_package_index()
    except Exception as e:
        print(f"   ⚠ Failed to update index: {e}")
        print(f"   Will try with cached index.")

    results, bench_t0 = [], time.time()
    for lang in TARGETS:
        try:
            r = benchmark_language(lang, src_lines, references.get(lang, []))
            results.append(r)
        except Exception as e:
            import traceback
            print(f"\n❌ {lang} FAILED: {e}")
            traceback.print_exc()
            results.append({"language": lang, "model": f"argos-en-{lang}", "error": str(e)})
    bench_total = time.time() - bench_t0

    report = {
        "system":  "ArgosTranslate",
        "device":  "cpu",
        "runtime": "CTranslate2 (INT8)",
        "n_source_sentences":     len(src_lines),
        "total_benchmark_time_s": round(bench_total, 2),
        "results": results,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📁 Report → {REPORT_FILE}")

    print("\n" + "=" * 100)
    print(f"  📊 SUMMARY  (CPU / CTranslate2 INT8, {len(src_lines)} sentences each)")
    print("=" * 100)
    hdr = f"  {'Lang':<5}{'Code':<10}{'Sent/s':>9}{'P50(s)':>9}{'P95(s)':>9}"
    print(hdr); print("-" * 50)
    rows = [hdr, "-" * 50]
    for r in results:
        if "error" in r:
            row = f"  {r['language']:<5}{('en->'+r['language']):<10}    ERROR  {r['error'][:50]}"
            print(row); rows.append(row); continue
        p = r["performance"]
        row = (f"  {r['language']:<5}{('en->'+r['language']):<10}"
               f"{p['throughput_sent_per_s']:>9.2f}"
               f"{p['latency_per_sent_s']['p50']:>9.3f}"
               f"{p['latency_per_sent_s']['p95']:>9.3f}")
        print(row); rows.append(row)
    print("-" * 50)
    print(f"\n  Total benchmark wall-clock: {bench_total:.1f}s")
    rows += ["-" * 50,
             f"Total benchmark wall-clock: {bench_total:.1f}s"]
    SUMMARY_FILE.write_text("\n".join(rows), encoding="utf-8")
    print(f"  Summary → {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
