#!/usr/bin/env python3
"""Analyze the v2 listening test (analysis/make_listening_test.py): the JSON files the listeners saved, in runs/listening_test_v2/responses/*.json, against the private manifest (results/listening_test_v2"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]


def boot_ci(x, n=10000, seed=20260918):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic) if len(a) >= 3 else float("nan")


def sign_test_p(x):
    """two-sided sign test on the non-zero entries"""
    nz = [v for v in x if v != 0]
    if not nz:
        return 1.0
    k, n = sum(v > 0 for v in nz), len(nz)
    p = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", default=str(EXP / "runs" / "listening_test_v2" / "responses"))
    ap.add_argument("--manifest", default=str(EXP / "results" / "listening_test_v2_manifest.json"))
    ap.add_argument("--out", default=str(EXP / "results"), help="directory for listening_test_v2.{md,csv}")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    man = json.load(open(args.manifest))
    clips = man["clips"]
    files = sorted(Path(args.responses).glob("*.json"))
    resp = [json.load(open(f)) for f in files]
    resp = [r for r in resp if r.get("mos")]
    print(f"{len(resp)} listeners: {[r['name'] for r in resp]}")

    # ---- Part A
    by_clip = defaultdict(list)        # clip -> ratings
    by_cond = defaultdict(list)        # (model, run) -> ratings
    consistency = []
    for r in resp:
        seen = {}
        for m in r["mos"]:
            c = m["clip"]
            by_clip[c].append(m["rating"])
            by_cond[(clips[c]["model"], clips[c]["run"])].append(m["rating"])
            if c in seen:
                consistency.append(abs(seen[c] - m["rating"]))
            seen[c] = m["rating"]
    rows = []
    for model, conds in groupby_model(clips):
        fp_run = next(run for run in conds if clips_first(clips, run)["fp"])
        fp_mean = statistics.mean(by_cond[(model, fp_run)]) if by_cond[(model, fp_run)] else float("nan")
        for run in conds:
            x = by_cond[(model, run)]
            if not x:
                continue
            lo, hi = boot_ci(x)
            u = [clips[c]["utmos"] for c in clips if clips[c]["run"] == run and clips[c]["utmos"] is not None]
            rows.append({"model": model, "run": run, "label": clips_first(clips, run)["label"], "n": len(x),
                         "mos": statistics.mean(x), "lo": lo, "hi": hi, "d_fp": statistics.mean(x) - fp_mean,
                         "utmos": statistics.mean(u) if u else float("nan")})
    # rank agreement per model (condition means vs condition UTMOS means)
    agree = {}
    for model in {r["model"] for r in rows}:
        rr = [r for r in rows if r["model"] == model]
        if len(rr) >= 3:
            agree[model] = spearman([r["mos"] for r in rr], [r["utmos"] for r in rr])
    clip_m = [(statistics.mean(v), clips[c]["utmos"]) for c, v in by_clip.items() if clips[c]["utmos"] is not None]
    rho_clip = spearman([a for a, _ in clip_m], [b for _, b in clip_m])

    loo = []
    for i, r in enumerate(resp):
        mine = {m["clip"]: m["rating"] for m in r["mos"]}
        others = defaultdict(list)
        for j, o in enumerate(resp):
            if j != i:
                for m in o["mos"]:
                    others[m["clip"]].append(m["rating"])
        common = [c for c in mine if others.get(c)]
        if len(common) >= 3:
            loo.append(spearman([mine[c] for c in common], [statistics.mean(others[c]) for c in common]))

    # ---- Part B
    pair_rows = []
    by_pair = defaultdict(list)
    for r in resp:
        for c in r["cmos"]:
            by_pair[(clips[c["b"]]["model"], clips[c["b"]]["run"])].append(c["score_b_minus_a"])
    for (model, run), x in sorted(by_pair.items()):
        lo, hi = boot_ci(x)
        pair_rows.append({"model": model, "run": run, "label": clips_first(clips, run)["label"], "n": len(x),
                          "cmos": statistics.mean(x), "lo": lo, "hi": hi,
                          "same_or_better": sum(v >= 0 for v in x) / len(x), "p_sign": sign_test_p(x)})

    # ---- write
    with open(out_dir / "listening_test_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"]); w.writeheader(); w.writerows(rows)
    md = [f"# Listening test v2 ({len(resp)} listeners, {sum(len(r['mos']) for r in resp)} MOS ratings, "
          f"{sum(len(r['cmos']) for r in resp)} pair judgments)", "",
          f"Listeners: {len(resp)} (L1 - L{len(resp)}; names stay in the response files, not in this report). Headphones: {sum(r['headphones'].startswith('head') for r in resp)} of {len(resp)}. "
          f"First language: {dict((k, sum(r['first_language'] == k for r in resp)) for k in {r['first_language'] for r in resp})}.",
          f"Repeated-clip consistency: mean absolute difference {statistics.mean(consistency):.2f} over {len(consistency)} repeats." if consistency else "",
          f"Leave-one-out listener agreement on clip means: Spearman median {statistics.median(loo):.2f} (min {min(loo):.2f})." if loo else "",
          f"Clip-level MOS vs UTMOS: Spearman {rho_clip:.2f} over {len(clip_m)} clips.", "",
          "## Part A: MOS per condition (1 - 5), delta vs the model's fp clips, condition UTMOS", "",
          "| model | condition | n | MOS [95%] | d vs fp | UTMOS |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['label']} | {r['n']} | {r['mos']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] | {r['d_fp']:+.2f} | {r['utmos']:.2f} |")
    md += ["", "Rank agreement of condition MOS with condition UTMOS (Spearman, per model): " +
           ", ".join(f"{m} {v:.2f}" for m, v in sorted(agree.items())), "",
           "## Part B: CMOS, candidate minus fp (-3 ... +3), same sentence", "",
           "| model | candidate | n | CMOS [95%] | same or better | sign test p |", "|---|---|---|---|---|---|"]
    for r in pair_rows:
        md.append(f"| {r['model']} | {r['label']} | {r['n']} | {r['cmos']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {100 * r['same_or_better']:.0f}% | {r['p_sign']:.2f} |")
    (out_dir / "listening_test_v2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def clips_first(clips, run):
    return next(c for c in clips.values() if c["run"] == run)


def groupby_model(clips):
    order, conds = [], defaultdict(list)
    for c in clips.values():
        if c["model"] not in order:
            order.append(c["model"])
        if c["run"] not in conds[c["model"]]:
            conds[c["model"]].append(c["run"])
    return [(m, conds[m]) for m in order]


if __name__ == "__main__":
    main()
