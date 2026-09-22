"""Activation-aware (SmoothQuant-style) weight-only W4 rescue for the Supertonic VOCODER."""
from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from lib.onnx_calib import capture_feeds
from lib.onnx_rtn import SUPERTONIC_COMPONENTS, WEIGHT_OPS, _rtn

EXP = Path(__file__).resolve().parents[1]
DEFAULT_VOICE = {"en": "M1", "ko": "F3"}  # mirrors runners/run_supertonic.py


def _weight_plan(node, init_dims: dict[str, list[int]]):
    """Layout plan for one weight-op node, or a skip reason."""
    w_name, w_idx = None, None
    for idx in (1, 0):
        if idx < len(node.input) and node.input[idx] in init_dims:
            w_name, w_idx = node.input[idx], idx
            break
    if w_name is None:
        return None, "no initializer weight"
    dims = init_dims[w_name]
    if len(dims) < 2:
        return None, "1-D weight"
    acts = [i for i in node.input if i not in init_dims]
    if len(acts) != 1:
        return None, f"expected 1 activation input, saw {len(acts)}"
    act = acts[0]
    attrs = {a.name: a for a in node.attribute}

    if node.op_type == "Conv":
        groups = attrs["group"].i if "group" in attrs else 1
        if groups == 1:
            return (w_name, act, 1, 1, dims[1], 0), None
        if groups == dims[0] and dims[1] == 1:  # depthwise: in ch c -> out ch c
            return (w_name, act, 0, 1, dims[0], 0), None
        return None, f"grouped Conv (group={groups}, dims={dims})"
    if node.op_type == "ConvTranspose":
        groups = attrs["group"].i if "group" in attrs else 1
        if groups == 1:  # weight (in, out, k...)
            return (w_name, act, 0, 1, dims[0], 1), None
        return None, f"grouped ConvTranspose (group={groups})"
    if node.op_type == "MatMul":
        if w_idx == 1 and len(dims) == 2:  # x @ W, W (in, out); act ch = last
            return (w_name, act, 0, -1, dims[0], 1), None
        return None, "MatMul weight not a 2-D input[1]"
    return None, f"unhandled op {node.op_type}"  # Gemm: none in this graph


def capture_conv_input_scales(
    lang: str,
    n_sentences: int,
    threads: int | None = None,
    *,
    src_dir: str | Path | None = None,
    component: str = "vocoder",
    voice: str | None = None,
    steps: int = 8,
    calib_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Per-input-channel activation absmax for each smoothable weight op."""
    src = Path(src_dir) if src_dir else Path.home() / ".cache" / "supertonic3"
    calib_p = Path(calib_path) if calib_path else EXP / "data" / f"calib_{lang}.txt"
    if calib_p.name.startswith("sentences_"):
        raise ValueError(f"eval set {calib_p.name} is forbidden as calibration input")
    sentences = [ln.strip() for ln in
                 calib_p.read_text(encoding="utf-8").splitlines()
                 if ln.strip()][:n_sentences]
    if not sentences:
        raise ValueError(f"no calibration sentences in {calib_p}")

    rel = SUPERTONIC_COMPONENTS[component]
    model = onnx.load(str(src / rel))
    init_dims = {i.name: list(i.dims) for i in model.graph.initializer}
    # act tensor -> (act_ch_axis, expected_C); first consuming node wins.
    want: dict[str, tuple[int, int]] = {}
    n_unsupported = 0
    for node in model.graph.node:
        if node.op_type not in WEIGHT_OPS:
            continue
        plan, reason = _weight_plan(node, init_dims)
        if plan is None:
            n_unsupported += 1
            print(f"[smooth] capture skip {node.op_type} {node.name}: {reason}")
            continue
        _w, act, _wa, act_ax, C, _rd = plan
        want.setdefault(act, (act_ax, C))

    # Promote the wanted internal tensors to graph outputs on a temp copy.
    inferred = onnx.shape_inference.infer_shapes(model)
    vi = {v.name: v for v in inferred.graph.value_info}
    existing = {o.name for o in model.graph.output} | {i.name for i in model.graph.input}
    for name in want:
        if name in existing:
            continue
        model.graph.output.append(vi[name] if name in vi
                                  else onnx.ValueInfoProto(name=name))

    print(f"[smooth] capturing feeds: {len(sentences)} sentences from "
          f"{calib_p.name}, component={component}")
    rec = capture_feeds(src, sentences, lang,
                        voice or DEFAULT_VOICE[lang], steps,
                        cap=n_sentences, threads=threads)
    feeds = rec.feeds.get(Path(rel).name, [])
    if not feeds:
        raise RuntimeError(f"no feeds recorded for {rel}; recorded: {sorted(rec.feeds)}")

    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as td:
        aug = Path(td) / "augmented.onnx"
        onnx.save(model, str(aug))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(aug), so,
                                    providers=["CPUExecutionProvider"])
        names = list(want)
        acc: dict[str, np.ndarray] = {}
        for feed in feeds:
            outs = sess.run(names, feed)
            for name, arr in zip(names, outs):
                ax, C = want[name]
                ax = ax % arr.ndim
                red = tuple(i for i in range(arr.ndim) if i != ax)
                mx = np.abs(arr.astype(np.float64)).max(axis=red)
                if mx.shape[0] != C:
                    raise RuntimeError(
                        f"{name}: channel axis {ax} has {mx.shape[0]} channels, "
                        f"consumer weight expects {C}")
                acc[name] = mx if name not in acc else np.maximum(acc[name], mx)

    print(f"[smooth] captured per-channel absmax for {len(acc)} tensors "
          f"over {len(feeds)} feeds ({n_unsupported} unsupported nodes)")
    return acc


def smooth_quantize_onnx_weights(
    in_path: str | Path,
    out_path: str | Path,
    *,
    alpha: float,
    bits: int,
    scheme: str,
    scales: dict[str, np.ndarray],
) -> dict:
    """Smooth-scale + RTN fake-quant the weight initializers of one ONNX file."""
    model = onnx.load(str(in_path))
    graph = model.graph
    init_map = {i.name: i for i in graph.initializer}
    init_dims = {n: list(i.dims) for n, i in init_map.items()}


    plans: dict[str, tuple] = {}  # weight -> (op, act, w_in_axis, C, rtn_ch_dim)
    skip_smooth: list[dict] = []
    for node in graph.node:
        if node.op_type not in WEIGHT_OPS:
            continue
        plan, reason = _weight_plan(node, init_dims)
        if plan is None:
            skip_smooth.append({"node": node.name, "op": node.op_type,
                                "reason": reason})
            continue
        w_name, act, w_ax, _act_ax, C, rtn_dim = plan
        plans.setdefault(w_name, (node.op_type, act, w_ax, C, rtn_dim))

    # Pass 2: quantize every weight the w4sim path would touch.
    n_smooth, n_plain, params_q = 0, 0, 0
    per_op: dict[str, int] = defaultdict(int)
    smoothed: list[dict] = []
    processed: set[str] = set()

    def _plain_targets():
        """(name, ch_dim) per lib/onnx_rtn.quantize_onnx_weights selection."""
        out = {}
        for node in graph.node:
            if node.op_type not in WEIGHT_OPS:
                continue
            for idx in (1, 0):
                if idx >= len(node.input):
                    continue
                name = node.input[idx]
                if name in init_map and name not in out and len(init_dims[name]) >= 2:
                    if node.op_type == "ConvTranspose":
                        cd = 1
                    elif node.op_type == "MatMul" and idx == 1:
                        cd = len(init_dims[name]) - 1
                    else:
                        cd = 0
                    out[name] = cd
                    break
        return out

    for name, cd in _plain_targets().items():
        init = init_map[name]
        arr = numpy_helper.to_array(init)
        if arr.dtype not in (np.float32, np.float16):
            continue
        plan = plans.get(name)
        act_max = scales.get(plan[1]) if plan else None
        if plan is not None and act_max is not None and len(act_max) == arr.shape[plan[2]]:
            op, _act, w_ax, C, rtn_dim = plan
            wf = arr.astype(np.float64)
            red = tuple(i for i in range(wf.ndim) if i != w_ax)
            w_max = np.abs(wf).max(axis=red)
            s = np.power(np.maximum(act_max, 1e-12), alpha)\
                / np.power(np.maximum(w_max, 1e-12), 1.0 - alpha)
            s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
            shape = [1] * wf.ndim
            shape[w_ax] = C
            sb = s.reshape(shape)
            q = _rtn((wf * sb).astype(arr.dtype), bits=bits, ch_dim=rtn_dim,
                     scheme=scheme)
            qarr = (q.astype(np.float64) / sb).astype(arr.dtype)
            n_smooth += 1
            smoothed.append({"weight": name, "op": op, "channels": int(C),
                             "w_in_axis": int(w_ax),
                             "s_min": float(s.min()), "s_max": float(s.max())})
        else:
            if plan is not None and act_max is not None:
                skip_smooth.append({"weight": name,
                                    "reason": f"stats len {len(act_max)} != "
                                              f"weight in-dim {arr.shape[plan[2]]}"})
            elif plan is not None:
                skip_smooth.append({"weight": name, "reason": "no activation stats"})
            qarr = _rtn(arr, bits=bits, ch_dim=cd, scheme=scheme)
            n_plain += 1
        init.CopyFrom(numpy_helper.from_array(qarr, name=name))
        processed.add(name)
        params_q += arr.size
        per_op[plans[name][0] if name in plans else "plain"] += arr.size

    onnx.save(model, str(out_path))
    if skip_smooth:
        print(f"[smooth] {len(skip_smooth)} tensors hard-skipped from smoothing "
              f"(plain RTN fallback): {skip_smooth}")
    return {
        "file": os.path.basename(str(in_path)),
        "mode": "smooth_rtn",
        "alpha": alpha,
        "bits": bits,
        "scheme": scheme,
        "n_tensors_smoothed": n_smooth,
        "n_tensors_plain_rtn": n_plain,
        "n_smooth_skipped": len(skip_smooth),
        "smooth_skipped": skip_smooth,
        "params_quantized": int(params_q),
        "params_by_op": {k: int(v) for k, v in per_op.items()},
        "smoothed": smoothed,
    }


def build_smooth_vocoder_variant(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    alpha: float,
    bits: int,
    scheme: str,
    scales: dict[str, np.ndarray],
    component: str = "vocoder",
    capture_meta: dict | None = None,
) -> dict:
    """Build a Supertonic model_dir with `component` smooth-scale-RTN'd."""
    import shutil

    src, dst = Path(src_dir), Path(dst_dir)
    modify = {SUPERTONIC_COMPONENTS[component]}
    if dst.exists():
        shutil.rmtree(dst)
    reports = []
    for root, _dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        if ".cache" in rel_root.parts:  # skip HF download metadata inside model_dir
            continue
        (dst / rel_root).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = str(rel_root / f) if str(rel_root) != "." else f
            s, d = src / rel, dst / rel
            if rel in modify:
                reports.append(smooth_quantize_onnx_weights(
                    s, d, alpha=alpha, bits=bits, scheme=scheme, scales=scales))
            else:
                os.symlink(s, d)
    return {"mode": "smooth_rtn", "alpha": alpha, "bits": bits,
            "scheme": scheme, "components": [component],
            "capture": capture_meta, "files": reports}
