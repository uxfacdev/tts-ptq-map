"""Simulated ACTIVATION quantization for ONNX models (Supertonic path)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from lib.onnx_rtn import SUPERTONIC_COMPONENTS, quantize_onnx_weights

ACT_OPS = ("Conv", "ConvTranspose", "MatMul", "Gemm")


def _tensor_ranks(model: onnx.ModelProto) -> dict[str, int]:
    ranks: dict[str, int] = {}
    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception:  # pragma: no cover - shape inference is best effort
        inferred = model
    for coll in (inferred.graph.input, inferred.graph.output, inferred.graph.value_info):
        for vi in coll:
            tt = vi.type.tensor_type
            if tt.HasField("shape"):
                ranks[vi.name] = len(tt.shape.dim)
    return ranks


def _reduce_axes(scheme: str, rank: int | None, op_type: str) -> list[int] | None:
    """Axes to reduce over (keepdims=1)."""
    if scheme == "per_tensor" or rank is None or rank < 2:
        return None
    if op_type in ("Conv", "ConvTranspose"):        # [N, C, L...]
        channel = 1
        if scheme == "per_channel":
            return [a for a in range(rank) if a != channel]
        if scheme == "per_token":                    # keep the time axes
            return [0, 1]
    else:                                            # MatMul / Gemm: [..., K]
        last = rank - 1
        if scheme == "per_channel":
            return [a for a in range(rank) if a != last]
        if scheme == "per_token":
            return [last]
    raise ValueError(f"unknown activation scheme: {scheme}")


def insert_act_fakequant(
    model: onnx.ModelProto,
    bits: int = 8,
    scheme: str = "per_tensor",
    ops: tuple[str, ...] = ACT_OPS,
    only_weight_ops: bool = True,
) -> dict:
    """Insert dynamic fake-quant subgraphs in front of activation inputs, in place."""
    g = model.graph
    qmax = float(2 ** (bits - 1) - 1)
    weights = {t.name for t in g.initializer}
    weights |= {n.output[0] for n in g.node if n.op_type == "Constant"}
    ranks = _tensor_ranks(model)
    opset = max([o.version for o in model.opset_import if o.domain in ("", "ai.onnx")] or [13])

    # shared constants
    def const(name, arr):
        t = numpy_helper.from_array(np.asarray(arr), name)
        g.initializer.append(t)
        return name
    c_qmax = const("actq_qmax", np.float32(qmax))
    c_nqmax = const("actq_nqmax", np.float32(-qmax))
    c_eps = const("actq_eps", np.float32(1e-8))

    new_nodes = []
    n_sites = 0
    fallback = []
    covered = []
    for node in list(g.node):
        if node.op_type not in ops:
            new_nodes.append(node)
            continue
        act_inputs = [(i, x) for i, x in enumerate(node.input) if x and x not in weights]
        has_weight = any(x in weights for x in node.input)
        if only_weight_ops and not has_weight:
            new_nodes.append(node)
            continue
        for i, x in act_inputs:
            rank = ranks.get(x)
            axes = _reduce_axes(scheme, rank, node.op_type)
            if scheme != "per_tensor" and axes is None:
                fallback.append(x)
            p = f"actq_{n_sites}_"
            n_sites += 1
            absx = p + "abs"
            new_nodes.append(helper.make_node("Abs", [x], [absx], name=p + "Abs"))
            amax = p + "amax"
            if axes is None:
                if opset >= 18:
                    new_nodes.append(helper.make_node("ReduceMax", [absx], [amax],
                                                      name=p + "ReduceMax", keepdims=1))
                else:
                    new_nodes.append(helper.make_node("ReduceMax", [absx], [amax],
                                                      name=p + "ReduceMax", keepdims=1))
            else:
                if opset >= 18:
                    ax = const(p + "axes", np.asarray(axes, dtype=np.int64))
                    new_nodes.append(helper.make_node("ReduceMax", [absx, ax], [amax],
                                                      name=p + "ReduceMax", keepdims=1))
                else:
                    new_nodes.append(helper.make_node("ReduceMax", [absx], [amax],
                                                      name=p + "ReduceMax", keepdims=1,
                                                      axes=axes))
            s_raw, s = p + "s_raw", p + "s"
            new_nodes.append(helper.make_node("Div", [amax, c_qmax], [s_raw], name=p + "Div_s"))
            new_nodes.append(helper.make_node("Max", [s_raw, c_eps], [s], name=p + "Max_s"))
            xs, xr, xc, xq = p + "xs", p + "xr", p + "xc", p + "xq"
            new_nodes.append(helper.make_node("Div", [x, s], [xs], name=p + "Div_x"))
            new_nodes.append(helper.make_node("Round", [xs], [xr], name=p + "Round"))
            new_nodes.append(helper.make_node("Clip", [xr, c_nqmax, c_qmax], [xc], name=p + "Clip"))
            new_nodes.append(helper.make_node("Mul", [xc, s], [xq], name=p + "Mul"))
            node.input[i] = xq
            covered.append(f"{node.op_type}:{node.name or x}")
        new_nodes.append(node)
    del g.node[:]
    g.node.extend(new_nodes)
    return {"bits": bits, "scheme": scheme, "only_weight_ops": only_weight_ops,
            "n_sites": n_sites, "n_rank_fallback_per_tensor": len(fallback),
            "rank_fallback_tensors": fallback[:20], "opset": opset,
            "covered_ops": {op: sum(c.startswith(op + ":") for c in covered) for op in ops}}


def quantize_onnx_activations(in_path: str | Path, out_path: str | Path, bits: int,
                              scheme: str, weight_bits: int | None = None,
                              weight_scheme: str = "per_channel",
                              only_weight_ops: bool = True) -> dict:
    """Write a copy of an ONNX file with activation fake-quant (and optional RTN weights)."""
    in_path, out_path = Path(in_path), Path(out_path)
    report = {"file": in_path.name}
    if weight_bits is not None:
        report["weights"] = quantize_onnx_weights(in_path, out_path, bits=weight_bits,
                                                  scheme=weight_scheme)
        model = onnx.load(str(out_path))
    else:
        model = onnx.load(str(in_path))
    report["activations"] = insert_act_fakequant(model, bits=bits, scheme=scheme,
                                                 only_weight_ops=only_weight_ops)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return report


def make_actq_variant_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    bits: int,
    scheme: str,
    components: list[str] | None = None,
    weight_bits: int | None = None,
    weight_scheme: str = "per_channel",
    only_weight_ops: bool = True,
) -> dict:
    """Supertonic model_dir variant with activation fake-quant on selected components."""
    src, dst = Path(src_dir), Path(dst_dir)
    if components is None:
        components = list(SUPERTONIC_COMPONENTS)
    modify = {SUPERTONIC_COMPONENTS[c] for c in components}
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
            s, d = src / rel, dst / rel
            if rel in modify:
                reports.append(quantize_onnx_activations(
                    s, d, bits=bits, scheme=scheme, weight_bits=weight_bits,
                    weight_scheme=weight_scheme, only_weight_ops=only_weight_ops))
            else:
                os.symlink(s, d)
    return {"mode": "act_fakequant", "act_bits": bits, "act_scheme": scheme,
            "weight_bits": weight_bits, "weight_scheme": weight_scheme,
            "only_weight_ops": only_weight_ops, "components": components,
            "files": reports}
