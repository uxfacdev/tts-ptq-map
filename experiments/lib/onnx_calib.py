"""Static int8 quantization for the Supertonic ONNX graph."""
from __future__ import annotations

import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from lib.onnx_rtn import SUPERTONIC_COMPONENTS


class FeedRecorder:
    """Context manager that records input feeds per ONNX model path."""

    def __init__(self, cap: int = 32, seed: int = 20260826):
        self.cap = cap
        self.feeds: dict[str, list[dict]] = defaultdict(list)
        self.seen: dict[str, int] = defaultdict(int)
        self.rng = np.random.default_rng(seed)
        self._orig = None

    def __enter__(self):
        import onnxruntime as ort

        self._orig = ort.InferenceSession.run
        rec = self

        def run(self, output_names, input_feed, run_options=None):
            path = getattr(self, "_model_path", None) or ""
            key = Path(path).name
            if key:
                n = rec.seen[key]
                rec.seen[key] = n + 1
                snap = {k: np.array(v, copy=True)
                        for k, v in input_feed.items()
                        if isinstance(v, np.ndarray)}
                if len(snap) == len(input_feed):
                    if len(rec.feeds[key]) < rec.cap:
                        rec.feeds[key].append(snap)
                    else:
                        j = int(rec.rng.integers(0, n + 1))
                        if j < rec.cap:
                            rec.feeds[key][j] = snap
            return rec._orig(self, output_names, input_feed, run_options)

        ort.InferenceSession.run = run
        return self

    def __exit__(self, *exc):
        import onnxruntime as ort

        ort.InferenceSession.run = self._orig
        return False

    def report(self) -> dict:
        return {k: {"kept": len(v), "seen": self.seen[k]}
                for k, v in sorted(self.feeds.items())}


class FeedReader:
    """onnxruntime.quantization.CalibrationDataReader over recorded feeds."""

    def __init__(self, feeds: list[dict]):
        self._feeds = feeds
        self._it = iter(feeds)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = iter(self._feeds)


def harmonize_feeds(feeds: list[dict]) -> tuple[list[dict], dict]:
    """Crop every varying axis to its minimum across feeds."""
    if not feeds:
        return feeds, {}
    names = list(feeds[0])
    mins, note = {}, {}
    for n in names:
        shapes = [f[n].shape for f in feeds if n in f]
        if len({len(s) for s in shapes}) != 1:
            return feeds, {"harmonized": False,
                           "reason": f"rank differs across feeds for {n}"}
        m = tuple(min(s[i] for s in shapes) for i in range(len(shapes[0])))
        mins[n] = m
        if any(s != m for s in shapes):
            note[n] = {"cropped_to": list(m),
                       "from": sorted({tuple(int(x) for x in s)
                                       for s in shapes})[:4]}
    out = []
    for f in feeds:
        g = {}
        for n, v in f.items():
            m = mins.get(n)
            if m is None or v.shape == m:
                g[n] = v
            else:
                g[n] = v[tuple(slice(0, k) for k in m)].copy()
        out.append(g)
    return out, {"harmonized": True, "axes": note}


def capture_feeds(src_dir: Path, sentences: list[str], lang: str, voice: str,
                  steps: int, cap: int = 32, threads: int | None = None):
    """Synthesize calibration sentences with the fp model, recording feeds."""
    from supertonic import TTS

    model = TTS(model_dir=str(src_dir), auto_download=False,
                intra_op_num_threads=threads)
    style = model.get_voice_style(voice)
    with FeedRecorder(cap=cap) as rec:
        for i, text in enumerate(sentences):
            np.random.seed(90000 + i)
            model.synthesize(text=text, voice_style=style, total_steps=steps,
                             speed=1.0, lang=lang)
    return rec


def _install_percentile_histogram_guard():
    """ORT 1.29 HistogramCollector crashes ('Too many bins for data range') when a calibrated tensor's absolute values are nearly constant but not exactly constant: np.histogram(bins=2048) at calibrate.py:94"""
    import numpy as np
    from onnxruntime.quantization import calibrate as _oc
    if getattr(_oc.HistogramCollector, "_degenerate_range_guard", False):
        return
    _orig_abs = _oc.HistogramCollector.collect_absolute_value
    _orig_val = _oc.HistogramCollector.collect_value

    def _edges_collapse(lo, hi, n_bins, dtype):
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, n_bins + 1, endpoint=True, dtype=dtype)
        return bool(np.any(edges[:-1] >= edges[1:]))

    def _sanitize(collector, name_to_arr, symmetric_abs):
        out, fixed = {}, []
        for tensor, data in name_to_arr.items():
            arrs = data if isinstance(data, list) else [data]
            flat = np.concatenate([np.asarray(a).ravel() for a in arrs])
            if flat.size == 0:
                out[tensor] = data
                continue
            ab = np.abs(flat[np.isfinite(flat)])
            if ab.size == 0:
                out[tensor] = data
                continue
            amax = float(ab.max())
            lo, hi = (float(ab.min()), amax) if symmetric_abs else (-amax, amax)
            if not _edges_collapse(lo, hi, collector.num_bins, flat.dtype):
                out[tensor] = data
                continue
            a0 = np.array(np.asarray(arrs[0]), copy=True)
            a0.flat[0] = 0.0
            if a0.size > 1:
                a0.flat[1] = max(amax, 1e-6)
            fixed_list = [a0] + [np.asarray(a) for a in arrs[1:]]
            out[tensor] = fixed_list if isinstance(data, list) else fixed_list[0]
            fixed.append((tensor, amax))
        if fixed:
            print("[onnx_calib] widened degenerate calibration ranges:",
                  [(t, f"{mx:.3e}") for t, mx in fixed])
        return out

    _oc.HistogramCollector.collect_absolute_value = lambda self, d:\
        _orig_abs(self, _sanitize(self, d, True))
    _oc.HistogramCollector.collect_value = lambda self, d:\
        _orig_val(self, _sanitize(self, d, False))
    _oc.HistogramCollector._degenerate_range_guard = True


def build_stat8_dir(src_dir: Path, dst_dir: Path, components: list[str],
                    rec: FeedRecorder, method: str = "minmax",
                    per_channel: bool = True,
                    exclude_node_patterns: dict[str, list[str]] | None = None,
                    ) -> dict:
    """Mirror `src_dir` into `dst_dir`, statically quantizing `components`."""
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    cal = {"minmax": CalibrationMethod.MinMax,
           "entropy": CalibrationMethod.Entropy,
           "percentile": CalibrationMethod.Percentile}[method]
    modify = {SUPERTONIC_COMPONENTS[c] for c in components}
    reports = []
    for root, _dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        if ".cache" in rel_root.parts:
            continue
        (dst_dir / rel_root).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = str(rel_root / f) if str(rel_root) != "." else f
            s, d = src_dir / rel, dst_dir / rel
            feeds = rec.feeds.get(Path(rel).name, [])
            harmony = {}
            if feeds and method != "minmax":
                # MinMax tolerates ragged input; the histogram calibrators do not.
                feeds, harmony = harmonize_feeds(feeds)
            if rel in modify and feeds:
                t0 = time.time()
                excl = []
                pats = (exclude_node_patterns or {}).get(rel, [])
                if pats:
                    import onnx

                    g = onnx.load(str(s), load_external_data=False).graph
                    excl = [n.name for n in g.node
                            if any(p in n.name for p in pats)]
                extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
                if method == "percentile":
                    extra["CalibPercentile"] = 99.999
                    extra["CalibMovingAverage"] = False
                    extra["CalibTensorRangeSymmetric"] = False
                    _install_percentile_histogram_guard()
                quantize_static(
                    str(s), str(d), FeedReader(feeds),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    calibrate_method=cal,
                    nodes_to_exclude=excl,
                    extra_options=extra,
                )
                reports.append({"file": rel, "n_calib": len(feeds),
                                "method": method, "per_channel": per_channel,
                                "percentile_two_sided": method == "percentile",
                                "shape_harmonize": harmony,
                                "n_nodes_excluded": len(excl),
                                "exclude_patterns": pats,
                                "stat8_s": round(time.time() - t0, 1)})
            elif rel in modify:
                raise RuntimeError(
                    f"no calibration feeds recorded for {rel}; the capture run "
                    f"never invoked it. recorded: {sorted(rec.feeds)}")
            else:
                os.symlink(s, d)
    return {"mode": "ort_static_int8", "calib_method": method,
            "per_channel": per_channel, "capture": rec.report(),
            "files": reports}
