"""
Round-trip benchmark: target-language outputs → English (using same system)
─────────────────────────────────────────────────────────────────────────────
For each system × language:
  Read <system>/outputs/translations/translation_<lang>.txt   (forward output)
  Translate each line back to English using that same system
  Save  <system>/outputs/back_to_en/translation_<lang>_back.txt
  Score against the original English source

This measures end-to-end semantic preservation: high score => system can
both produce and understand the target language well; low score => meaning
got lost in either direction.

All three systems are handled in this single file so you can run one
command. Each section (helsinki / nllb / argos) is independent — if one
system's deps aren't installed, the others still run.

Output: roundtrip_report.json + per-system summary.
"""

import gc
import json
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import psutil
import numpy as np
from tqdm import tqdm
from sacrebleu.metrics import BLEU, CHRF, TER

ROOT      = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
SRC_FILE  = INPUT_DIR / "Communication_clarifiaction_Notes_optimized_en.txt"
OUT_REPORT = ROOT / "roundtrip_report.json"

LANGS = ["hi", "fr", "de", "es", "bn", "ja", "ko", "ta", "te", "kn", "ml"]
LANG_NAMES = {
    "hi": "Hindi",   "fr": "French",   "de": "German",  "es": "Spanish",
    "bn": "Bengali", "ja": "Japanese", "ko": "Korean",
    "ta": "Tamil",   "te": "Telugu",   "kn": "Kannada", "ml": "Malayalam",
}


# ─── Shared helpers ───────────────────────────────────────────────────────────
def read_lines(path):
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def get_ram_mb():
    return psutil.Process().memory_info().rss / (1024 * 1024)


def percentiles(arr):
    a = np.asarray(arr, dtype=np.float64)
    return {k: float(v) for k, v in {
        "mean": a.mean(), "p50": np.percentile(a, 50),
        "p95": np.percentile(a, 95), "p99": np.percentile(a, 99),
        "min": a.min(), "max": a.max(),
    }.items()}


def score(hyps, refs):
    n = min(len(hyps), len(refs))
    h, r = hyps[:n], refs[:n]
    try:
        bleu = BLEU(tokenize="13a").corpus_score(h, [r]).score
    except Exception as e:
        print(f"     BLEU error: {e}"); bleu = None
    try:
        chrf = CHRF(word_order=2).corpus_score(h, [r]).score
    except Exception as e:
        print(f"     chrF error: {e}"); chrf = None
    try:
        ter  = TER().corpus_score(h, [r]).score
    except Exception as e:
        print(f"     TER error: {e}"); ter = None
    return {
        "BLEU":   round(bleu, 3) if bleu is not None else None,
        "chrF++": round(chrf, 3) if chrf is not None else None,
        "TER":    round(ter, 3)  if ter  is not None else None,
        "n_pairs": n,
    }


def perf_block(load_time, latencies, n_lines):
    total = sum(latencies)
    return {
        "load_time_s":     round(load_time, 3),
        "n_sentences":     n_lines,
        "total_time_s":    round(total, 3),
        "throughput_sent_per_s": round(n_lines / total, 3) if total else 0,
        "latency_per_sent_s":    {k: round(v, 4) for k, v in percentiles(latencies).items()},
    }


# ─── Helsinki-NLP reverse ─────────────────────────────────────────────────────
HELSINKI_REVERSE = {
    "hi": "Helsinki-NLP/opus-mt-hi-en",
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    "de": "Helsinki-NLP/opus-mt-de-en",
    "es": "Helsinki-NLP/opus-mt-es-en",
    "bn": "Helsinki-NLP/opus-mt-bn-en",        # may not exist
    "ja": "Helsinki-NLP/opus-mt-jap-en",       # note: 'jap', not 'ja'
    "ko": "Helsinki-NLP/opus-mt-ko-en",        # may not exist
    "ta": "Helsinki-NLP/opus-mt-dra-en",       # dra-en is many→one, no token needed
    "te": "Helsinki-NLP/opus-mt-dra-en",
    "kn": "Helsinki-NLP/opus-mt-dra-en",
    "ml": "Helsinki-NLP/opus-mt-dra-en",
}


def run_helsinki(src_eng):
    try:
        import torch
        from transformers import MarianMTModel, MarianTokenizer
    except ImportError as e:
        return {"system": "Helsinki-NLP", "error": f"deps missing: {e}"}

    fwd_dir  = ROOT / "helsinki-NLP" / "outputs" / "translations"
    back_dir = ROOT / "helsinki-NLP" / "outputs" / "back_to_en"
    back_dir.mkdir(exist_ok=True)

    results = []
    cache = {}  # model_id -> (tokenizer, model)

    for lang in LANGS:
        print(f"\n  ━ {lang} ({LANG_NAMES[lang]}) → en")
        fwd_fp = fwd_dir / f"translation_{lang}.txt"
        if not fwd_fp.exists():
            print(f"     skip — no forward translation")
            results.append({"language": lang, "error": "no forward translation file"}); continue

        forward = read_lines(fwd_fp)
        if not forward:
            results.append({"language": lang, "error": "empty forward translation"}); continue

        model_id = HELSINKI_REVERSE[lang]
        try:
            if model_id in cache:
                tok, mdl = cache[model_id]
                load_time = 0.0
                print(f"     reuse {model_id}")
            else:
                t0 = time.time()
                tok = MarianTokenizer.from_pretrained(model_id)
                mdl = MarianMTModel.from_pretrained(model_id, torch_dtype=torch.float32).to("cpu")
                mdl.eval()
                load_time = time.time() - t0
                cache[model_id] = (tok, mdl)
                print(f"     loaded {model_id} in {load_time:.2f}s")
        except Exception as e:
            print(f"     ❌ load failed: {e}")
            results.append({"language": lang, "model": model_id, "error": f"load failed: {e}"}); continue

        hyps, latencies = [], []
        for ln in tqdm(forward, desc=f"     {lang}->en", leave=False):
            inputs = tok(ln, return_tensors="pt", truncation=True, max_length=512).to("cpu")
            t0 = time.time()
            with torch.no_grad():
                out = mdl.generate(**inputs, num_beams=4, max_length=512, early_stopping=True)
            latencies.append(time.time() - t0)
            hyps.append(tok.decode(out[0], skip_special_tokens=True))

        (back_dir / f"translation_{lang}_back.txt").write_text("\n".join(hyps), encoding="utf-8")
        results.append({
            "language":      lang,
            "language_name": LANG_NAMES[lang],
            "model":         model_id,
            "performance":   perf_block(load_time, latencies, len(forward)),
            "quality":       score(hyps, src_eng),
        })

    # Free cached models
    for k in list(cache):
        del cache[k]
    gc.collect()
    return {"system": "Helsinki-NLP", "direction": "xx_to_en", "results": results}


# ─── NLLB-200 reverse ─────────────────────────────────────────────────────────
NLLB_LANG = {
    "hi": "hin_Deva", "fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn",
    "bn": "ben_Beng", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "ta": "tam_Taml", "te": "tel_Telu", "kn": "kan_Knda", "ml": "mal_Mlym",
}


def run_nllb(src_eng):
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    except ImportError as e:
        return {"system": "NLLB-200", "error": f"deps missing: {e}"}

    fwd_dir  = ROOT / "NLLB-200" / "outputs" / "translations"
    back_dir = ROOT / "NLLB-200" / "outputs" / "back_to_en"
    back_dir.mkdir(exist_ok=True)

    print("  Loading facebook/nllb-200-distilled-600M ...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    mdl = AutoModelForSeq2SeqLM.from_pretrained(
        "facebook/nllb-200-distilled-600M", torch_dtype=torch.float32
    ).to("cpu")
    mdl.eval()
    load_time = time.time() - t0
    print(f"     loaded in {load_time:.2f}s")

    forced_bos_eng = tok.convert_tokens_to_ids("eng_Latn")
    if forced_bos_eng is None or forced_bos_eng == tok.unk_token_id:
        if hasattr(tok, "lang_code_to_id"):
            forced_bos_eng = tok.lang_code_to_id.get("eng_Latn")

    results = []
    for lang in LANGS:
        print(f"\n  ━ {lang} ({LANG_NAMES[lang]}) → en")
        fwd_fp = fwd_dir / f"translation_{lang}.txt"
        if not fwd_fp.exists():
            results.append({"language": lang, "error": "no forward translation file"}); continue
        forward = read_lines(fwd_fp)
        if not forward:
            results.append({"language": lang, "error": "empty forward translation"}); continue

        tok.src_lang = NLLB_LANG[lang]
        hyps, latencies = [], []
        for ln in tqdm(forward, desc=f"     {lang}->en", leave=False):
            inputs = tok(ln, return_tensors="pt", truncation=True, max_length=512).to("cpu")
            t0 = time.time()
            with torch.no_grad():
                out = mdl.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_eng,
                    num_beams=4, max_length=512, early_stopping=True,
                )
            latencies.append(time.time() - t0)
            hyps.append(tok.decode(out[0], skip_special_tokens=True))

        (back_dir / f"translation_{lang}_back.txt").write_text("\n".join(hyps), encoding="utf-8")
        per_lang_load = load_time if lang == LANGS[0] else 0.0
        results.append({
            "language":      lang,
            "language_name": LANG_NAMES[lang],
            "model":         "facebook/nllb-200-distilled-600M",
            "src_lang_code": NLLB_LANG[lang],
            "performance":   perf_block(per_lang_load, latencies, len(forward)),
            "quality":       score(hyps, src_eng),
        })

    del mdl, tok; gc.collect()
    return {
        "system":              "NLLB-200",
        "direction":           "xx_to_en",
        "shared_model_load_s": round(load_time, 3),
        "results":             results,
    }


# ─── ArgosTranslate reverse ───────────────────────────────────────────────────
def run_argos(src_eng):
    try:
        import argostranslate.package
        import argostranslate.translate
    except ImportError as e:
        return {"system": "ArgosTranslate", "error": f"deps missing: {e}"}

    fwd_dir  = ROOT / "ArgosTranslate" / "outputs" / "translations"
    back_dir = ROOT / "ArgosTranslate" / "outputs" / "back_to_en"
    back_dir.mkdir(exist_ok=True)

    try:
        argostranslate.package.update_package_index()
    except Exception as e:
        print(f"  ⚠ Failed to update package index: {e}")

    results = []
    for lang in LANGS:
        print(f"\n  ━ {lang} ({LANG_NAMES[lang]}) → en")
        fwd_fp = fwd_dir / f"translation_{lang}.txt"
        if not fwd_fp.exists():
            results.append({"language": lang, "error": "no forward translation file"}); continue
        forward = read_lines(fwd_fp)
        if not forward:
            results.append({"language": lang, "error": "empty forward translation"}); continue

        already = any(
            p.from_code == lang and p.to_code == "en"
            for p in argostranslate.package.get_installed_packages()
        )
        install_time = 0.0
        if not already:
            avail = argostranslate.package.get_available_packages()
            pkg = next((p for p in avail if p.from_code == lang and p.to_code == "en"), None)
            if pkg is None:
                print(f"     ❌ no Argos {lang}->en package")
                results.append({"language": lang, "error": f"no Argos {lang}->en package"}); continue
            t0 = time.time()
            try:
                argostranslate.package.install_from_path(pkg.download())
                install_time = time.time() - t0
                print(f"     installed in {install_time:.2f}s")
            except Exception as e:
                print(f"     ❌ install failed: {e}")
                results.append({"language": lang, "error": f"install failed: {e}"}); continue

        t0 = time.time()
        try:
            _warm = argostranslate.translate.translate(forward[0], lang, "en")
        except Exception as e:
            print(f"     ❌ warmup failed: {e}")
            results.append({"language": lang, "error": f"warmup failed: {e}"}); continue
        warmup_time = time.time() - t0

        hyps, latencies = [], []
        for ln in tqdm(forward, desc=f"     {lang}->en", leave=False):
            t0 = time.time()
            out = argostranslate.translate.translate(ln, lang, "en")
            latencies.append(time.time() - t0)
            hyps.append(out)

        (back_dir / f"translation_{lang}_back.txt").write_text("\n".join(hyps), encoding="utf-8")
        results.append({
            "language":      lang,
            "language_name": LANG_NAMES[lang],
            "model":         f"argos-{lang}-en (opus-mt via CT2)",
            "performance": {
                **perf_block(install_time + warmup_time, latencies, len(forward)),
                "install_time_s": round(install_time, 3),
                "warmup_time_s":  round(warmup_time, 3),
            },
            "quality":       score(hyps, src_eng),
        })

    return {"system": "ArgosTranslate", "direction": "xx_to_en", "results": results}


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 78)
    print("  Round-trip benchmark: target language → English (3 systems)")
    print("=" * 78)
    if not SRC_FILE.exists():
        print(f"❌ Source not found: {SRC_FILE}"); return

    src_eng = read_lines(SRC_FILE)
    print(f"\n📖 Original English source: {len(src_eng)} lines (will serve as reference)")

    all_reports = {}

    print("\n" + "━" * 50 + "\n  HELSINKI-NLP reverse\n" + "━" * 50)
    try:
        all_reports["Helsinki-NLP"] = run_helsinki(src_eng)
    except Exception as e:
        import traceback; traceback.print_exc()
        all_reports["Helsinki-NLP"] = {"error": str(e)}

    print("\n" + "━" * 50 + "\n  NLLB-200 reverse\n" + "━" * 50)
    try:
        all_reports["NLLB-200"] = run_nllb(src_eng)
    except Exception as e:
        import traceback; traceback.print_exc()
        all_reports["NLLB-200"] = {"error": str(e)}

    print("\n" + "━" * 50 + "\n  ARGOSTRANSLATE reverse\n" + "━" * 50)
    try:
        all_reports["ArgosTranslate"] = run_argos(src_eng)
    except Exception as e:
        import traceback; traceback.print_exc()
        all_reports["ArgosTranslate"] = {"error": str(e)}

    OUT_REPORT.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📁 Round-trip report → {OUT_REPORT}")

    # Console summary
    print("\n" + "=" * 86)
    print("  ROUND-TRIP SUMMARY  (XX → English, scored against original English)")
    print("=" * 86)
    for sys_name, rep in all_reports.items():
        print(f"\n  {sys_name}")
        if "results" not in rep:
            print(f"    ERROR: {rep.get('error', 'unknown')}"); continue
        print(f"    {'Lang':<6}{'BLEU':>8}{'chrF++':>9}{'TER':>8}{'Sent/s':>9}    Status")
        print("    " + "-" * 60)
        for r in rep["results"]:
            lang = r["language"]
            if "error" in r:
                print(f"    {lang:<6}{'—':>8}{'—':>9}{'—':>8}{'—':>9}    {r['error'][:40]}"); continue
            q, p = r["quality"], r["performance"]
            bleu = f"{q['BLEU']:.2f}"   if q.get("BLEU")   is not None else "—"
            chrf = f"{q['chrF++']:.2f}" if q.get("chrF++") is not None else "—"
            ter  = f"{q['TER']:.2f}"    if q.get("TER")    is not None else "—"
            print(f"    {lang:<6}{bleu:>8}{chrf:>9}{ter:>8}{p['throughput_sent_per_s']:>9.2f}    ok")
    print("\n" + "=" * 86)
    print("  Run `python compare.py` to see this folded into the cross-system comparison.")


if __name__ == "__main__":
    main()
