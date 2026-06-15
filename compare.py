"""
Cross-system comparison: Helsinki-NLP vs NLLB-200 vs ArgosTranslate
─────────────────────────────────────────────────────────────────────
Reads each system's outputs/benchmark_report.json (forward, en→XX) and
the project-root roundtrip_report.json (XX→en) if it exists, then emits:
  - comparison_report.json   raw merged data
  - comparison_report.md     per-lang and aggregate tables, with margins
  - console summary

Quality (higher = better unless noted):
  • BLEU, chrF++   higher is better
  • TER            lower is better
Performance:
  • Throughput sent/s              higher is better
  • P50 latency, RAM, size, load   lower is better
Coverage:
  • n_success      number of languages that completed without error
"""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent

FWD_REPORTS = {
    "Helsinki-NLP":   ROOT / "helsinki-NLP"   / "outputs" / "benchmark_report.json",
    "NLLB-200":       ROOT / "NLLB-200"       / "outputs" / "benchmark_report.json",
    "ArgosTranslate": ROOT / "ArgosTranslate" / "outputs" / "benchmark_report.json",
}
RT_REPORT = ROOT / "roundtrip_report.json"

OUT_JSON = ROOT / "comparison_report.json"
OUT_MD   = ROOT / "comparison_report.md"

LANGS = ["hi", "fr", "de", "es", "bn", "ja", "ko", "ta", "te", "kn", "ml"]


# ─── Loading ──────────────────────────────────────────────────────────────────
def load_fwd():
    out = {}
    for s, p in FWD_REPORTS.items():
        if p.exists():
            out[s] = json.loads(p.read_text(encoding="utf-8"))
            print(f"  ✓ forward   {s}: {p.relative_to(ROOT)}")
        else:
            print(f"  ✗ forward   {s}: missing")
            out[s] = None
    return out


def load_rt():
    if not RT_REPORT.exists():
        print(f"  ✗ round-trip: missing ({RT_REPORT.name}) — run `python roundtrip.py`")
        return {}
    print(f"  ✓ round-trip: {RT_REPORT.name}")
    return json.loads(RT_REPORT.read_text(encoding="utf-8"))


def index_results(report):
    if report is None or "results" not in report:
        return {}
    return {r["language"]: r for r in report["results"]}


# ─── Helpers ──────────────────────────────────────────────────────────────────
def get(d, *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def fmt(v, dec=2, default="—"):
    return default if v is None else f"{v:.{dec}f}"


def aggregate(systems_results, langs):
    out = {}
    for s, results in systems_results.items():
        bleu, chrf, ter, sps, p50, ram, sizes, loads = [], [], [], [], [], [], [], []
        ok = 0
        for lang in langs:
            r = results.get(lang)
            if not r or "error" in r: continue
            ok += 1
            q, p = r.get("quality", {}), r.get("performance", {})
            if q.get("BLEU")   is not None: bleu.append(q["BLEU"])
            if q.get("chrF++") is not None: chrf.append(q["chrF++"])
            if q.get("TER")    is not None: ter.append(q["TER"])
            if p.get("throughput_sent_per_s") is not None: sps.append(p["throughput_sent_per_s"])
            v = get(p, "latency_per_sent_s", "p50")
            if v is not None: p50.append(v)
            for k in ("RAM_delta_MB", "RAM_MB"):
                if p.get(k) is not None: ram.append(p[k]); break
            if p.get("model_size_MB") is not None: sizes.append(p["model_size_MB"])
            if p.get("load_time_s")   is not None: loads.append(p["load_time_s"])
        out[s] = {
            "n_success": ok, "n_total": len(langs),
            "avg_BLEU":       mean(bleu)  if bleu  else None,
            "avg_chrF++":     mean(chrf)  if chrf  else None,
            "avg_TER":        mean(ter)   if ter   else None,
            "avg_sent_per_s": mean(sps)   if sps   else None,
            "avg_p50_s":      mean(p50)   if p50   else None,
            "avg_RAM_MB":     mean(ram)   if ram   else None,
            "avg_size_MB":    mean(sizes) if sizes else None,
            "avg_load_s":     mean(loads) if loads else None,
        }
    return out


def winner_with_margin(agg, key, higher_better=True):
    """Return (winner_name, margin_vs_runner_up) or (None, None)."""
    vals = [(s, a.get(key)) for s, a in agg.items() if a.get(key) is not None]
    if not vals: return (None, None)
    vals.sort(key=lambda x: x[1], reverse=higher_better)
    if len(vals) == 1: return (vals[0][0], None)
    return (vals[0][0], abs(vals[0][1] - vals[1][1]))


# ─── Markdown ─────────────────────────────────────────────────────────────────
def make_md(fwd, rt, agg_fwd, agg_rt):
    L = []
    L.append("# Multilingual Translation Benchmark — Cross-System Comparison\n")
    L.append("Three systems on 18 English sentences → 11 target languages, then back to English.")
    L.append("Gold refs (forward): es / hi / ta. Silver (Google MT) for the rest.")
    L.append("Round-trip uses the *original* English source as reference.\n")

    # Forward aggregate
    L.append("## 1. Forward direction (en → XX) — aggregate\n")
    L.append("| Metric | Helsinki-NLP | NLLB-200 | ArgosTranslate | Winner | Margin |")
    L.append("|---|---:|---:|---:|---|---:|")
    rows = [
        ("Successful langs",            "n_success",      0,  True),
        ("Avg throughput (sent/s) ↑",   "avg_sent_per_s", 2,  True),
        ("Avg P50 latency (s) ↓",       "avg_p50_s",      3,  False),
        ("Avg RAM (MB) ↓",              "avg_RAM_MB",     0,  False),
        ("Avg model size (MB) ↓",       "avg_size_MB",    0,  False),
        ("Avg load time (s) ↓",         "avg_load_s",     1,  False),
    ]
    for label, key, dec, higher in rows:
        h = agg_fwd.get("Helsinki-NLP",   {}).get(key)
        n = agg_fwd.get("NLLB-200",       {}).get(key)
        a = agg_fwd.get("ArgosTranslate", {}).get(key)
        w, m = winner_with_margin(agg_fwd, key, higher_better=higher)
        L.append(f"| {label} | {fmt(h, dec)} | {fmt(n, dec)} | {fmt(a, dec)} | **{w or '—'}** | {fmt(m, dec)} |")

    # Forward per-language quality
    for metric, label, dec, higher in [
        ("BLEU",   "BLEU ↑",   2, True),
        ("chrF++", "chrF++ ↑", 2, True),
        ("TER",    "TER ↓",    2, False),
    ]:
        L.append(f"\n## 2. Forward per-language {label}\n")
        L.append("| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Best |")
        L.append("|---|---:|---:|---:|---|")
        for lang in LANGS:
            row = {}
            for s in ("Helsinki-NLP", "NLLB-200", "ArgosTranslate"):
                r = fwd[s].get(lang)
                row[s] = get(r or {}, "quality", metric) if (r and "error" not in r) else None
            valid = [(k, v) for k, v in row.items() if v is not None]
            best = (max if higher else min)(valid, key=lambda x: x[1])[0] if valid else "—"
            L.append(
                f"| {lang} "
                f"| {fmt(row['Helsinki-NLP'], dec)} "
                f"| {fmt(row['NLLB-200'], dec)} "
                f"| {fmt(row['ArgosTranslate'], dec)} "
                f"| **{best}** |"
            )

    # Forward per-lang throughput
    L.append("\n## 3. Forward per-language throughput (sent/s, higher = better)\n")
    L.append("| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Fastest |")
    L.append("|---|---:|---:|---:|---|")
    for lang in LANGS:
        row = {}
        for s in ("Helsinki-NLP", "NLLB-200", "ArgosTranslate"):
            r = fwd[s].get(lang)
            row[s] = get(r or {}, "performance", "throughput_sent_per_s") if (r and "error" not in r) else None
        valid = [(k, v) for k, v in row.items() if v is not None]
        best = max(valid, key=lambda x: x[1])[0] if valid else "—"
        L.append(
            f"| {lang} "
            f"| {fmt(row['Helsinki-NLP'], 2)} "
            f"| {fmt(row['NLLB-200'], 2)} "
            f"| {fmt(row['ArgosTranslate'], 2)} "
            f"| **{best}** |"
        )

    # Round-trip section (only if data present)
    if any(rt):
        L.append("\n## 4. Round-trip (XX → en, scored vs original English) — aggregate\n")
        L.append("| Metric | Helsinki-NLP | NLLB-200 | ArgosTranslate | Winner | Margin |")
        L.append("|---|---:|---:|---:|---|---:|")
        for label, key, dec, higher in rows:
            h = agg_rt.get("Helsinki-NLP",   {}).get(key)
            n = agg_rt.get("NLLB-200",       {}).get(key)
            a = agg_rt.get("ArgosTranslate", {}).get(key)
            w, m = winner_with_margin(agg_rt, key, higher_better=higher)
            L.append(f"| {label} | {fmt(h, dec)} | {fmt(n, dec)} | {fmt(a, dec)} | **{w or '—'}** | {fmt(m, dec)} |")

        L.append("\n### Round-trip per-language chrF++ (semantic preservation)\n")
        L.append("| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Best |")
        L.append("|---|---:|---:|---:|---|")
        for lang in LANGS:
            row = {}
            for s in ("Helsinki-NLP", "NLLB-200", "ArgosTranslate"):
                r = rt.get(s, {}).get(lang)
                row[s] = get(r or {}, "quality", "chrF++") if (r and "error" not in r) else None
            valid = [(k, v) for k, v in row.items() if v is not None]
            best = max(valid, key=lambda x: x[1])[0] if valid else "—"
            L.append(
                f"| {lang} "
                f"| {fmt(row['Helsinki-NLP'], 2)} "
                f"| {fmt(row['NLLB-200'], 2)} "
                f"| {fmt(row['ArgosTranslate'], 2)} "
                f"| **{best}** |"
            )

    # Verdict
    L.append("\n## 5. Verdict\n")
    qw, qm = winner_with_margin(agg_fwd, "avg_chrF++", True)
    sw, sm = winner_with_margin(agg_fwd, "avg_sent_per_s", True)
    cw, cm = winner_with_margin(agg_fwd, "n_success", True)
    L.append(f"- **Best translation quality (forward avg chrF++):** {qw or '—'}"
             + (f"  (+{qm:.2f} over runner-up)" if qm else ""))
    L.append(f"- **Fastest (forward avg sent/s):** {sw or '—'}"
             + (f"  ({sm:.2f} ahead)" if sm else ""))
    L.append(f"- **Best language coverage:** {cw or '—'}"
             + (f"  ({cm:.0f} more languages)" if cm else ""))
    if any(rt):
        rqw, rqm = winner_with_margin(agg_rt, "avg_chrF++", True)
        L.append(f"- **Best round-trip semantic preservation (avg chrF++):** {rqw or '—'}"
                 + (f"  (+{rqm:.2f} over runner-up)" if rqm else ""))

    return "\n".join(L) + "\n"


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 78)
    print("  Cross-System Comparison: Helsinki-NLP vs NLLB-200 vs ArgosTranslate")
    print("=" * 78)
    print("\n📁 Loading reports...")
    fwd_raw = load_fwd()
    rt_raw  = load_rt()

    fwd = {s: index_results(rep) for s, rep in fwd_raw.items()}
    rt  = {s: index_results(rep) for s, rep in rt_raw.items()} if rt_raw else {}

    agg_fwd = aggregate(fwd, LANGS)
    agg_rt  = aggregate(rt,  LANGS) if rt else {}

    OUT_JSON.write_text(json.dumps({
        "forward":   {"aggregate": agg_fwd,
                      "per_language": {lang: {s: fwd[s].get(lang) for s in FWD_REPORTS} for lang in LANGS}},
        "roundtrip": {"aggregate": agg_rt,
                      "per_language": {lang: {s: rt.get(s, {}).get(lang) for s in FWD_REPORTS} for lang in LANGS}}
                      if rt else None,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📁 Raw comparison → {OUT_JSON}")

    OUT_MD.write_text(make_md(fwd, rt, agg_fwd, agg_rt), encoding="utf-8")
    print(f"📁 Markdown      → {OUT_MD}")

    # Console summary
    def print_agg(title, agg):
        print("\n" + "=" * 70)
        print(f"  {title}")
        print("=" * 70)
        print(f"  {'Metric':<32}{'Helsinki':>12}{'NLLB':>12}{'Argos':>12}")
        print("-" * 70)
        rows = [
            ("Successful langs (out of 11)",  "n_success",      0),
            ("Avg throughput (sent/s) ↑",     "avg_sent_per_s", 2),
            ("Avg P50 latency (s) ↓",         "avg_p50_s",      3),
            ("Avg load time (s) ↓",           "avg_load_s",     1),
        ]
        for label, key, dec in rows:
            h = agg.get("Helsinki-NLP",   {}).get(key)
            n = agg.get("NLLB-200",       {}).get(key)
            a = agg.get("ArgosTranslate", {}).get(key)
            print(f"  {label:<32}{fmt(h, dec):>12}{fmt(n, dec):>12}{fmt(a, dec):>12}")
        print("-" * 70)

    print_agg("FORWARD (en → XX) — aggregate", agg_fwd)
    if agg_rt:
        print_agg("ROUND-TRIP (XX → en) — aggregate", agg_rt)


if __name__ == "__main__":
    main()
