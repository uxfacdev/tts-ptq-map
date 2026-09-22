#!/usr/bin/env python
"""Where do the activation outliers live?"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

SRC = Path.home() / ".cache" / "supertonic3"
COMPONENTS = ("vector_estimator.onnx", "vocoder.onnx", "text_encoder.onnx",
              "duration_predictor.onnx")


def mode_internal(args) -> dict:
    from onnxruntime.quantization.calibrate import (CalibrationMethod,
                                                    create_calibrator)

    from lib.onnx_calib import FeedReader, capture_feeds

    texts = [l.strip() for l in
             (EXP / "data" / f"calib_{args.lang}.txt").read_text(
                 encoding="utf-8").splitlines() if l.strip()][: args.n]
    rec = capture_feeds(SRC, texts, args.lang, args.voice, args.steps,
                        cap=args.n)
    print("captured:", rec.report(), flush=True)

    out = {}
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    for comp in COMPONENTS:
        feeds = rec.feeds.get(comp, [])
        if not feeds:
            continue
        cal = create_calibrator(str(SRC / "onnx" / comp), None,
                                augmented_model_path=str(tmp / f"aug_{comp}"),
                                calibrate_method=CalibrationMethod.MinMax)
        cal.collect_data(FeedReader(feeds))
        data = cal.compute_data()
        d = getattr(data, "data", data)
        tbl = {}
        for k, v in d.items():
            pair = getattr(v, "range_value", v)
            lo = float(np.asarray(pair[0]).min())
            hi = float(np.asarray(pair[1]).max())
            tbl[k] = (lo, hi, hi - lo)
        widths = np.array([w for _, _, w in tbl.values()])
        med = float(np.median(widths))
        top = sorted(tbl.items(), key=lambda kv: -kv[1][2])[: args.top]
        print(f"\n=== {comp}: {len(tbl)} tensors, "
              f"median range width {med:.4f} ===")
        for k, (lo, hi, w) in top:
            print(f"  {w / med:9.1f}x med   [{lo:11.3f}, {hi:11.3f}]  {k}")
        out[comp] = {
            "n_tensors": len(tbl), "median_width": med,
            "max_width": float(widths.max()),
            "max_over_median": float(widths.max() / max(med, 1e-12)),
            "p99_over_median": float(
                np.percentile(widths, 99) / max(med, 1e-12)),
            "top": [{"tensor": k, "min": lo, "max": hi, "width": w,
                     "x_median": w / max(med, 1e-12)}
                    for k, (lo, hi, w) in top],
        }
    return out


def mode_steps(args) -> dict:
    import onnxruntime as ort
    from supertonic import TTS

    rows = []
    state = {"i": 0}
    orig = ort.InferenceSession.run

    def run(self, output_names, input_feed, run_options=None):
        if Path(getattr(self, "_model_path", "") or "").name ==\
                "vector_estimator.onnx":
            k = state["i"] % args.steps
            for n, v in input_feed.items():
                if isinstance(v, np.ndarray) and v.dtype.kind == "f":
                    rows.append((k, n, float(v.min()), float(v.max()),
                                 float(np.abs(v).max())))
            state["i"] += 1
        return orig(self, output_names, input_feed, run_options)

    ort.InferenceSession.run = run
    try:
        m = TTS(model_dir=str(SRC), auto_download=False)
        style = m.get_voice_style(args.voice)
        texts = [l.strip() for l in
                 (EXP / "data" / f"sentences_{args.lang}.txt").read_text(
                     encoding="utf-8").splitlines() if l.strip()][: args.n]
        for i, t in enumerate(texts):
            np.random.seed(90000 + i)
            m.synthesize(text=t, voice_style=style, total_steps=args.steps,
                         speed=1.0, lang=args.lang)
    finally:
        ort.InferenceSession.run = orig

    per = defaultdict(list)
    for k, n, mn, mx, am in rows:
        per[(n, k)].append((mn, mx, am))
    names = sorted({n for _, n, *_ in rows})
    out = {}
    print(f"\n{'input':<24} {'step':>4} {'min':>10} {'max':>10} {'absmax':>10}")
    for n in names:
        seq = []
        for k in range(args.steps):
            a = per.get((n, k))
            if not a:
                continue
            mn = min(x[0] for x in a)
            mx = max(x[1] for x in a)
            am = max(x[2] for x in a)
            seq.append(am)
            print(f"{n:<24} {k:>4} {mn:10.4f} {mx:10.4f} {am:10.4f}")
        if seq:
            out[n] = {"absmax_by_step": seq,
                      "ratio_max_over_min": max(seq) / max(min(seq), 1e-9)}
        print()
    print("Ratio of largest step-wise absmax to smallest - how much dynamic")
    print("range one static per-tensor scale has to waste:\n")
    for n, v in out.items():
        print(f"  {n:<24} ratio {v['ratio_max_over_min']:10.2f}x")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="internal", choices=["internal", "steps"])
    ap.add_argument("--lang", default="en")
    ap.add_argument("--voice", default="M1")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tmp", default="runs/.calib_tmp")
    args = ap.parse_args()

    out = mode_internal(args) if args.mode == "internal" else mode_steps(args)
    p = Path(args.out) / f"act_ranges_{args.mode}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
