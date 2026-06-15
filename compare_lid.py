"""Compare top-1 predictions of the 3 LID models on the labeled audio set.

Reads each subfolder's outputs/results.json. All files are expected under
audio/labeled/<iso>_<n>.mp3 — the iso prefix gives the ground truth.

Writes lid_comparison_report.{md,json}.
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUBDIRS = {
    "speechbrain/lang-id-voxlingua107-ecapa": ROOT / "LangID-VoxLingua107-ECAPA" / "outputs" / "results.json",
    "facebook/mms-lid-256": ROOT / "MMS-LID-256" / "outputs" / "results.json",
    "facebook/mms-lid-1024": ROOT / "MMS-LID-1024" / "outputs" / "results.json",
}

# Ground-truth ISO 639-1 -> per-model expected label.
# VoxLingua107 emits "<iso2>: <Name>"; MMS emits ISO 639-3 directly.
GT_TO_VOXLINGUA = {
    "en": "en", "hi": "hi", "ta": "ta", "te": "te", "kn": "kn", "ml": "ml",
    "bn": "bn", "fr": "fr", "de": "de", "es": "es", "ko": "ko", "ja": "ja",
}
GT_TO_MMS = {
    "en": "eng", "hi": "hin", "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal",
    "bn": "ben", "fr": "fra", "de": "deu", "es": "spa", "ko": "kor", "ja": "jpn",
}
LANG_NAMES = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu",
    "kn": "Kannada", "ml": "Malayalam", "bn": "Bengali", "fr": "French",
    "de": "German", "es": "Spanish", "ko": "Korean", "ja": "Japanese",
}


def gt_from_path(rel_path: str) -> str | None:
    """audio/labeled/<iso>_<n>.mp3 -> iso. None if not under labeled/."""
    p = Path(rel_path)
    if p.parts[0] != "labeled":
        return None
    stem = p.stem  # e.g. "en_1"
    iso = stem.split("_", 1)[0]
    return iso if iso in LANG_NAMES else None


def is_correct(gt: str, model: str, pred_label: str) -> bool:
    pred_norm = pred_label.split(":", 1)[0].strip().lower()
    if "voxlingua" in model:
        return pred_norm == GT_TO_VOXLINGUA[gt]
    return pred_norm == GT_TO_MMS[gt]


def load_all() -> tuple[dict[str, dict[str, dict]], list[str]]:
    per_model: dict[str, dict[str, dict]] = {}
    files: set[str] = set()
    for name, path in SUBDIRS.items():
        if not path.exists():
            print(f"WARN: missing {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        per_model[name] = {r["file"]: r for r in data["results"]}
        files.update(per_model[name].keys())
    return per_model, sorted(files)


def main() -> None:
    per_model, files = load_all()
    labeled = [f for f in files if gt_from_path(f) is not None]

    md: list[str] = []
    md.append("# Language ID Model Comparison")
    md.append("")
    md.append(f"**Audio:** {len(labeled)} labeled clips under `audio/labeled/`.")
    md.append("**Metric:** top-1 language label, softmax confidence, per-file inference seconds.")
    md.append("")

    # ---- per-language accuracy ----
    md.append("## Per-language accuracy on labeled clips")
    md.append("")
    md.append("| Language | " + " | ".join(SUBDIRS.keys()) + " |")
    md.append("|" + "|".join(["---"] * (len(SUBDIRS) + 1)) + "|")

    accuracy_table: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)  # lang -> model -> (correct, total)
    for iso in LANG_NAMES:
        row = [f"{iso} ({LANG_NAMES[iso]})"]
        for name in SUBDIRS:
            correct, total = 0, 0
            for f in labeled:
                if gt_from_path(f) != iso:
                    continue
                r = per_model.get(name, {}).get(f)
                if r is None:
                    continue
                total += 1
                if is_correct(iso, name, r["top1_label"]):
                    correct += 1
            accuracy_table[iso][name] = (correct, total)
            row.append(f"{correct}/{total}" if total else "—")
        md.append("| " + " | ".join(row) + " |")

    # overall row
    row = ["**Overall**"]
    for name in SUBDIRS:
        c = sum(v[name][0] for v in accuracy_table.values() if name in v)
        t = sum(v[name][1] for v in accuracy_table.values() if name in v)
        if t:
            row.append(f"**{c}/{t} ({100 * c / t:.1f}%)**")
        else:
            row.append("—")
    md.append("| " + " | ".join(row) + " |")
    md.append("")

    # ---- per-file table ----
    md.append("## Per-file predictions")
    md.append("")
    md.append("Format: `top1_label  (p=confidence, t=seconds)`. Bold = correct vs. ground truth.")
    md.append("")
    md.append("| File | GT | " + " | ".join(SUBDIRS.keys()) + " |")
    md.append("|" + "|".join(["---"] * (len(SUBDIRS) + 2)) + "|")
    for f in labeled:
        gt = gt_from_path(f)
        cells = [f, gt or "—"]
        for name in SUBDIRS:
            r = per_model.get(name, {}).get(f)
            if r is None:
                cells.append("—")
                continue
            cell = f"{r['top1_label']} (p={r['confidence']:.3f}, t={r['inference_seconds']:.2f}s)"
            if gt and is_correct(gt, name, r["top1_label"]):
                cell = f"**{cell}**"
            cells.append(cell)
        md.append("| " + " | ".join(cells) + " |")
    md.append("")

    # ---- timing + confidence summary ----
    md.append("## Aggregate metrics")
    md.append("")
    md.append("| Model | Min (s) | Mean (s) | Max (s) | Avg confidence |")
    md.append("|---|---|---|---|---|")
    for name in SUBDIRS:
        rs = list(per_model.get(name, {}).values())
        if not rs:
            md.append(f"| {name} | — | — | — | — |")
            continue
        ts = [r["inference_seconds"] for r in rs]
        avg_c = sum(r["confidence"] for r in rs) / len(rs)
        md.append(f"| {name} | {min(ts):.3f} | {sum(ts) / len(ts):.3f} | {max(ts):.3f} | {avg_c:.3f} |")
    md.append("")

    (ROOT / "lid_comparison_report.md").write_text("\n".join(md), encoding="utf-8")
    (ROOT / "lid_comparison_report.json").write_text(
        json.dumps(
            {
                "files": labeled,
                "per_model": per_model,
                "accuracy": {
                    iso: {model: list(v) for model, v in m.items()}
                    for iso, m in accuracy_table.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Wrote lid_comparison_report.md and lid_comparison_report.json")
    # also print overall to stdout for quick read
    for name in SUBDIRS:
        c = sum(v[name][0] for v in accuracy_table.values() if name in v)
        t = sum(v[name][1] for v in accuracy_table.values() if name in v)
        if t:
            print(f"  {name}: {c}/{t} = {100 * c / t:.1f}%")


if __name__ == "__main__":
    main()
