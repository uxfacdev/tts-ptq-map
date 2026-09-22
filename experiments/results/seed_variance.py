#!/usr/bin/env python
"""Across-seed variance of the paired quantization deltas."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

# (label, quant run base, fp run base, seed suffixes: "" = canonical seed)
CONDITIONS = [
    ("omnivoice_en_w4_pc_cuda",
     "omnivoice_en_w4_all_nfe32_cuda",
     "omnivoice_en_fp16_all_nfe32_cuda", ["", "_sb881", "_sb882"]),
    ("omnivoice_en_w4_g128_cuda",
     "omnivoice_en_w4g128_all_nfe32_cuda",
     "omnivoice_en_fp16_all_nfe32_cuda", ["", "_sb881", "_sb882"]),
    ("omnivoice_en_w4_codec_cuda",
     "omnivoice_en_w4_codec_nfe32_cuda",
     "omnivoice_en_fp16_all_nfe32_cuda", ["", "_sb881", "_sb882"]),
    ("omnivoice_en_w4_proj_cuda",
     "omnivoice_en_w4_proj_nfe32_cuda",
     "omnivoice_en_fp16_all_nfe32_cuda", ["", "_sb881", "_sb882"]),

    ("f5_en_w4_pc_cuda", "f5_en_w4_all_nfe32", "f5_en_fp32_all_nfe32", ["", "_sb881", "_sb882"]),
    ("f5_en_w4_vocoder_cuda", "f5_en_w4_vocoder_nfe32", "f5_en_fp32_all_nfe32", ["", "_sb881", "_sb882"]),
    ("mms_en_w4_pc_cuda", "mms_en_w4_all", "mms_en_fp32_all", ["", "_sb881", "_sb882"]),
    ("mms_en_w4_decoder_cuda", "mms_en_w4_decoder", "mms_en_fp32_all", ["", "_sb881", "_sb882"]),
    ("zonos_en_w4_pc_cuda", "zonos_en_w4_all", "zonos_en_fp_all", ["", "_sb881", "_sb882"]),
    ("zonos_en_w4_lm_cuda", "zonos_en_w4_lm", "zonos_en_fp_all", ["", "_sb881", "_sb882"]),

    ("orpheus_en_w4_pc_cuda", "orpheus_en_w4_all", "orpheus_en_fp_all", ["", "_sb881"]),
    ("orpheus_en_w4_g128_cuda", "orpheus_en_w4_all_g128", "orpheus_en_fp_all", ["", "_sb881"]),
    ("kyutai_en_w4_lm_cuda", "kyutai_en_w4_lm", "kyutai_en_fp_all", ["", "_sb881"]),
    ("kyutai_en_w4_lm_g128_cuda", "kyutai_en_w4_lm_g128", "kyutai_en_fp_all", ["", "_sb881"]),
    ("dia_en_w4_pc_cuda", "dia_en_w4_all", "dia_en_fp_all", ["", "_sb881"]),
    ("supertonic_en_w4sim_pc_r6k",
     "supertonic_en_w4sim_all_nfe8_r6k",
     "supertonic_en_fp32_all_nfe8_r6k", ["", "_sb771", "_sb772"]),

    ("chatterbox_en_w4_pc_cuda", "chatterbox_en_w4_all", "chatterbox_en_fp_all", ["", "_sb991", "_sb992"]),
    ("chatterbox_en_recipe_cuda", "chatterbox_en_mixed_t3-4_s3gen8", "chatterbox_en_fp_all", ["", "_sb991", "_sb992"]),
    ("voxcpm_en_w4_pc_cuda", "voxcpm_en_w4_all", "voxcpm_en_fp_all", ["", "_sb771"]),
    ("omnivoice_en_int4wo_lm_cuda", "omnivoice_en_int4wo_lm_nfe32_cuda",
     "omnivoice_en_fp16_all_nfe32_cuda", ["", "_sb881", "_sb882"]),
    ("omnivoice_en_w4a8_recipe_cuda", "omnivoice_en_w4a8sim_pchannel_all_g128_nfe32_cuda",
     "omnivoice_en_fp16_all_nfe32_cuda", ["", "_sb881", "_sb882"]),
    ("orpheus_en_int4wo_cuda", "orpheus_en_int4wo_compiled", "orpheus_en_fp_all", ["", "_sb881", "_sb882"]),
]


def load_utts(d: Path, suffix: str) -> dict:
    p = d / f"eval_utts{suffix}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def paired_delta(q: dict, f: dict, key: str) -> float | None:
    vals = [(q[i].get(key), f[i].get(key)) for i in q if i in f]
    vals = [(a, b) for a, b in vals if a is not None and b is not None]
    if not vals:
        return None
    return sum(a - b for a, b in vals) / len(vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    root = Path(args.runs)

    rows = []
    for label, qbase, fbase, seeds in CONDITIONS:
        per_seed = []
        for sfx in seeds:
            q = load_utts(root / (qbase + sfx), args.suffix)
            f = load_utts(root / (fbase + sfx), args.suffix)
            if not q or not f:
                print(f"  [skip] {label}{sfx or ' (canonical)'}: eval files missing")
                continue
            seed_meta = json.loads(
                (root / (qbase + sfx) / "meta.json").read_text())["config"].get("seed_base")
            per_seed.append({
                "seed_base": seed_meta, "n": len(set(q) & set(f)),
                "d_utmos": paired_delta(q, f, "utmos"),
                "d_wer": paired_delta(q, f, "wer"),
                "d_cer": paired_delta(q, f, "cer"),
                "fp_utmos": (sum(v["utmos"] for v in f.values() if v.get("utmos") is not None)
                             / max(1, sum(1 for v in f.values() if v.get("utmos") is not None))),
            })
        if len(per_seed) < 2:
            print(f"  [skip] {label}: fewer than 2 seeds evaluated")
            continue
        row = {"condition": label, "n_seeds": len(per_seed),
               "n_utts": per_seed[0]["n"]}
        for m in ("d_utmos", "d_wer", "d_cer", "fp_utmos"):
            vals = [s[m] for s in per_seed if s[m] is not None]
            if not vals:
                continue
            row[f"{m}_mean"] = statistics.mean(vals)
            row[f"{m}_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
            row[f"{m}_range"] = max(vals) - min(vals)
        for s in per_seed:
            rows.append({**row, **{f"seed_{k}": v for k, v in s.items()}})
        print(f"  {label}: d_utmos per seed "
              + ", ".join(f"{s['seed_base']}:{s['d_utmos']:+.4f}" for s in per_seed
                          if s["d_utmos"] is not None)
              + f"  (sd {row.get('d_utmos_sd', float('nan')):.4f})")

    if not rows:
        print("nothing evaluated yet - rerun after the seed runs land")
        return 1
    outdir = Path(args.out)
    cols = sorted({k for r in rows for k in r}, key=lambda c: (c.startswith("seed_"), c))
    with open(outdir / f"seed_variance{args.suffix}.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items()})

    lines = ["# Across-seed variance of paired deltas (3 seed bases per cell)",
             "",
             "Each seed's delta is paired against its SAME-SEED fp baseline on the",
             "same platform. sd/range are across seed bases. Compare the sd to the",
             "effect size and to the sentence-sampling CI half-width in ci.csv.",
             "",
             "| condition | seeds | d UTMOS mean | across-seed sd | range | d WER mean | sd |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    seen = set()
    for r in rows:
        if r["condition"] in seen:
            continue
        seen.add(r["condition"])
        lines.append(
            f"| {r['condition']} | {r['n_seeds']} | "
            f"{r.get('d_utmos_mean', float('nan')):+.4f} | "
            f"{r.get('d_utmos_sd', float('nan')):.4f} | "
            f"{r.get('d_utmos_range', float('nan')):.4f} | "
            f"{r.get('d_wer_mean', float('nan')):+.4f} | "
            f"{r.get('d_wer_sd', float('nan')):.4f} |")
    (outdir / f"seed_variance{args.suffix}.md").write_text("\n".join(lines) + "\n")
    print(f"-> {outdir}/seed_variance{args.suffix}.csv, .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
