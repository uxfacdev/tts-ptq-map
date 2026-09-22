"""Weight-only RTN fake quantization for ONNX models (Supertonic path)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# Ops whose (typically second) input is a weight worth quantizing.
WEIGHT_OPS = {"MatMul", "Gemm", "Conv", "ConvTranspose"}


def _rtn(w: np.ndarray, bits: int, ch_dim: int, scheme: str = "per_channel") -> np.ndarray:
    """Symmetric RTN fake-quant of one tensor; mirrors lib/rtn.py granularity."""
    qmax = 2 ** (bits - 1) - 1
    wm = np.moveaxis(w.astype(np.float64), ch_dim, 0)
    flat = wm.reshape(wm.shape[0], -1)

    if scheme == "per_tensor":
        scale = np.maximum(np.abs(flat).max(), 1e-12) / qmax
        q = np.clip(np.round(flat / scale), -qmax, qmax) * scale
    elif scheme == "per_channel":
        scale = np.maximum(np.abs(flat).max(axis=1, keepdims=True), 1e-12) / qmax
        q = np.clip(np.round(flat / scale), -qmax, qmax) * scale
    elif scheme.startswith("group:"):
        parts = scheme.split(":")
        gs = int(parts[1])
        n = flat.shape[1]
        pad = (gs - n % gs) % gs
        f = np.pad(flat, ((0, 0), (0, pad))) if pad else flat
        g = f.reshape(f.shape[0], -1, gs)
        scale = np.maximum(np.abs(g).max(axis=2, keepdims=True), 1e-12) / qmax
        if len(parts) > 2 and parts[2] == "2l":  # two-level scaling, see lib/rtn.py
            sup = scale.max(axis=1, keepdims=True) / 255.0
            scale = np.clip(np.round(scale / sup), 1, 255) * sup
        qg = np.clip(np.round(g / scale), -qmax, qmax) * scale
        q = qg.reshape(f.shape[0], -1)[:, :n]
    else:
        raise ValueError(f"unknown scheme: {scheme}")

    return np.moveaxis(q.reshape(wm.shape), 0, ch_dim).astype(w.dtype)


def quantize_onnx_weights(in_path: str | Path, out_path: str | Path, bits: int,
                          scheme: str = "per_channel") -> dict:
    """RTN-quantize weight initializers of one ONNX file; returns a report."""
    model = onnx.load(str(in_path))
    graph = model.graph
    init_map = {i.name: i for i in graph.initializer}

    # Collect (initializer_name, op_type, ch_dim) for weight inputs.
    targets = {}
    for node in graph.node:
        if node.op_type not in WEIGHT_OPS:
            continue
        for idx in (1, 0):
            if idx >= len(node.input):
                continue
            name = node.input[idx]
            if name in init_map and name not in targets:
                dims = list(init_map[name].dims)
                if len(dims) < 2:
                    continue  # skip 1-D (bias-like) tensors
                if node.op_type == "ConvTranspose":
                    ch_dim = 1  # (in, out, k)
                elif node.op_type == "MatMul" and idx == 1:
                    ch_dim = len(dims) - 1  # (in, out): out is last dim
                else:
                    ch_dim = 0
                targets[name] = (node.op_type, ch_dim)
                break

    n_q, params_q, total_bytes = 0, 0, 0
    per_op: dict[str, int] = {}
    for name, (op, ch_dim) in targets.items():
        init = init_map[name]
        arr = numpy_helper.to_array(init)
        if arr.dtype not in (np.float32, np.float16):
            continue
        qarr = _rtn(arr, bits=bits, ch_dim=ch_dim, scheme=scheme)
        init.CopyFrom(numpy_helper.from_array(qarr, name=name))
        n_q += 1
        params_q += arr.size
        total_bytes += arr.nbytes
        per_op[op] = per_op.get(op, 0) + arr.size

    onnx.save(model, str(out_path))
    return {
        "file": os.path.basename(str(in_path)),
        "bits": bits,
        "scheme": scheme,
        "n_tensors_quantized": n_q,
        "params_quantized": int(params_q),
        "params_by_op": {k: int(v) for k, v in per_op.items()},
    }


# Supertonic model components (relative to model_dir/onnx/).
SUPERTONIC_COMPONENTS = {
    "text_encoder": "onnx/text_encoder.onnx",
    "duration_predictor": "onnx/duration_predictor.onnx",
    "vector_estimator": "onnx/vector_estimator.onnx",  # flow-matching DiT core
    "vocoder": "onnx/vocoder.onnx",
}


def make_variant_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    bits: int,
    components: list[str] | None = None,
    scheme: str = "per_channel",
) -> dict:
    """Build a Supertonic model_dir with selected components RTN-quantized."""
    src, dst = Path(src_dir), Path(dst_dir)
    if components is None:
        components = list(SUPERTONIC_COMPONENTS)
    modify = {SUPERTONIC_COMPONENTS[c] for c in components}

    if dst.exists():
        shutil.rmtree(dst)
    reports = []
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        if ".cache" in rel_root.parts:  # skip HF download metadata inside model_dir
            continue
        (dst / rel_root).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = str(rel_root / f) if str(rel_root) != "." else f
            s, d = src / rel, dst / rel
            if rel in modify:
                reports.append(quantize_onnx_weights(s, d, bits=bits, scheme=scheme))
            else:
                os.symlink(s, d)
    return {"bits": bits, "scheme": scheme, "components": components,
            "files": reports}


def make_mixed_variant_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    bits_map: dict[str, int],
    scheme: str = "per_channel",
) -> dict:
    """Build a Supertonic model_dir with a PER-COMPONENT bit width."""
    src, dst = Path(src_dir), Path(dst_dir)
    rel_bits = {SUPERTONIC_COMPONENTS[c]: b for c, b in bits_map.items()}

    if dst.exists():
        shutil.rmtree(dst)
    reports = []
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        if ".cache" in rel_root.parts:
            continue
        (dst / rel_root).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = str(rel_root / f) if str(rel_root) != "." else f
            s_p, d_p = src / rel, dst / rel
            if rel in rel_bits:
                reports.append(
                    quantize_onnx_weights(s_p, d_p, bits=rel_bits[rel], scheme=scheme)
                )
            else:
                os.symlink(s_p, d_p)
    return {"mode": "mixed", "bits_map": bits_map, "scheme": scheme, "files": reports}
