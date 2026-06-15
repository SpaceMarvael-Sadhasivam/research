"""
Backfill the ja entry in each system's benchmark_report.json without
re-translating. The original runs failed only on BLEU(tokenize='ja-mecab')
because mecab-python3 wasn't installed; the actual translations are fine.

Reads each system's outputs/translations/translation_ja.txt, scores it
against the silver Japanese reference (helsinki-NLP/outputs/silver_refs/silver_ja.txt)
using BLEU(tokenize='13a'), chrF++, and TER, then writes the result back
into the report's ja entry.
"""

import json
from pathlib import Path
from sacrebleu.metrics import BLEU, CHRF, TER

ROOT = Path(__file__).resolve().parent
SILVER_REF = ROOT / "helsinki-NLP" / "outputs" / "silver_refs" / "silver_ja.txt"

SYSTEMS = ["helsinki-NLP", "NLLB-200", "ArgosTranslate"]


def read_lines(path):
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main():
    if not SILVER_REF.exists():
        print(f"❌ Reference not found: {SILVER_REF}")
        return
    ref = read_lines(SILVER_REF)
    print(f"📖 Reference: {len(ref)} lines from {SILVER_REF.name}")

    for system in SYSTEMS:
        report_fp = ROOT / system / "outputs" / "benchmark_report.json"
        trans_fp  = ROOT / system / "outputs" / "translations" / "translation_ja.txt"
        if not report_fp.exists():
            print(f"⚠ {system}: no benchmark_report.json — skipping"); continue
        if not trans_fp.exists():
            print(f"⚠ {system}: no translation_ja.txt — skipping"); continue

        hyp = read_lines(trans_fp)
        n = min(len(hyp), len(ref))
        h, r = hyp[:n], ref[:n]

        bleu = BLEU(tokenize="13a").corpus_score(h, [r]).score
        chrf = CHRF(word_order=2).corpus_score(h, [r]).score
        ter  = TER().corpus_score(h, [r]).score

        report = json.loads(report_fp.read_text(encoding="utf-8"))
        for entry in report["results"]:
            if entry["language"] != "ja":
                continue
            entry.pop("error", None)
            entry["language_name"] = "Japanese"
            entry.setdefault("model", entry.get("model", "n/a"))
            entry["quality"] = {
                "BLEU":   round(bleu, 3),
                "chrF++": round(chrf, 3),
                "TER":    round(ter, 3),
                "ref_type": "silver",
                "n_pairs": n,
                "bleu_tokenizer": "13a (ja-mecab fallback)",
            }
            entry.setdefault("performance", {
                "note": "performance metrics from original run not preserved; rescored only",
            })
            print(f"✓ {system} ja: BLEU={bleu:.2f} chrF++={chrf:.2f} TER={ter:.2f} (n={n})")
            break

        report_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n📁 Reports updated in place. Re-run compare.py to see ja included.")


if __name__ == "__main__":
    main()
