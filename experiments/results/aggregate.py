"""Aggregate all runs/<cfg>/{meta.json,eval_summary.json} into results tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

EVAL_SUFFIX = ""

COLS = [
    "run", "model", "lang", "quant", "scheme", "scope", "nfe", "n",
    "utmos", "wer", "cer", "sim", "mfccd",
    "rtf", "load_s", "rss_mb", "asr",
]


def one_run(d: Path) -> dict | None:
    meta_p = d / "meta.json"
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text())
    cfg, summ = meta["config"], meta["summary"]
    row = {
        "run": d.name,
        "model": cfg.get("model"),
        "lang": cfg.get("lang"),
        "quant": cfg.get("quant"),
        "scheme": cfg.get("scheme") or ("per_channel" if cfg.get("quant") not in
                                        (None, "none", "dyn8") else ""),
        "scope": cfg.get("scope") or (
            "all" if not cfg.get("components") or len(cfg["components"]) >= 4
            else ",".join(cfg["components"])
        ),
        "nfe": cfg.get("num_step") or cfg.get("steps"),
        "n": summ.get("n_utts"),
        "rtf": summ.get("rtf_overall"),
        "load_s": cfg.get("load_s"),
        "rss_mb": summ.get("peak_rss_mb"),
    }
    ev_p = d / f"eval_summary{EVAL_SUFFIX}.json"
    if ev_p.exists():
        ev = json.loads(ev_p.read_text())
        row.update({
            "utmos": ev.get("utmos_mean"), "wer": ev.get("wer_mean"),
            "cer": ev.get("cer_mean"), "sim": ev.get("sim_mean"),
            "mfccd": ev.get("mcd_mean"), "asr": ev.get("asr_model"),
        })
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--suffix", default="",
                    help="read eval_summary<suffix>.json and write grid<suffix>.*")
    args = ap.parse_args()
    global EVAL_SUFFIX
    EVAL_SUFFIX = args.suffix

    rows = []
    for d in sorted(Path(args.runs).iterdir()):
        if d.is_dir() and not d.name.startswith(
                ("smoke_", "probe_", "supertonic_variants")):
            r = one_run(d)
            if r:
                rows.append(r)
    rows.sort(key=lambda r: (str(r["model"]), str(r["lang"]), str(r["nfe"]),
                             str(r["quant"]), str(r["scheme"]), str(r["scope"])))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    with open(out / f"grid{EVAL_SUFFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in COLS})

    def fmt(v, nd=3):
        return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    with open(out / f"grid{EVAL_SUFFIX}.md", "w") as f:
        f.write("# Aggregated grid results\n\n")
        f.write(
            "**Read the `rtf` / `rss_mb` columns with care.** Every `w8/w6/w4/"
            "w8sim/w6sim/w4sim/mixed` row is *simulated* quantization: weights "
            "carry quantization noise but are dequantized back, so the model "
            "still executes in its original dtype. Those rows therefore show "
            "quantization's effect on QUALITY only - their RTF and memory are "
            "the fp baseline's, plus measurement noise, and must never be read "
            "as a speed or footprint result. Only `quant=dyn8` and "
            "`quant=stat8` rows execute real int8 kernels. Authoritative "
            "system metrics come from the pinned-thread, quiet-machine "
            "campaign in `results/timing_mini.md`; the RTFs here were "
            "collected under contention.\n\n"
            "**`rss_mb` here is worse than contended - it is invalid for any "
            "row whose ONNX variant was built in the same process.** Variant "
            "construction (`quantize_dynamic` / `quantize_static`) runs before "
            "synthesis, so its allocations land in the same `ru_maxrss` and "
            "the row reports the quantizer's peak rather than the model's: "
            "`supertonic_en_dyn8_novoc_nfe8` shows 1785 MB having built its "
            "own variant, against 362 MB for `dyn8_all` from cache. Read "
            "footprint only from `results/timing_mini.md`, where a discarded "
            "warm-up builds the variant before measurement begins.\n\n")
        f.write("| " + " | ".join(COLS) + " |\n")
        f.write("|" + "---|" * len(COLS) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(c)) for c in COLS) + " |\n")
    print(f"{len(rows)} runs -> {out}/grid{EVAL_SUFFIX}.csv, {out}/grid{EVAL_SUFFIX}.md")


if __name__ == "__main__":
    main()
