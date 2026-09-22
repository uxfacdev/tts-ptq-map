"""Real 4-bit weight-only ONNX variants."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from lib.onnx_rtn import SUPERTONIC_COMPONENTS


def rewrite_pointwise_conv(model: onnx.ModelProto) -> dict:
    """In place: every dense Conv with kernel 1, stride 1, no padding, group 1, input rank 3 ([N, C, L]) becomes Transpose-MatMul-(Add)-Transpose."""
    g = model.graph
    init = {t.name: t for t in g.initializer}
    new_nodes, moved, n_rw = [], 0, 0
    for n in g.node:
        if n.op_type != "Conv" or n.input[1] not in init:
            new_nodes.append(n); continue
        w = init[n.input[1]]
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        ks = list(attrs.get("kernel_shape", w.dims[2:]))
        ok = (len(w.dims) == 3 and ks == [1] and attrs.get("group", 1) == 1
              and all(p == 0 for p in attrs.get("pads", [0, 0]))
              and all(s == 1 for s in attrs.get("strides", [1]))
              and all(d == 1 for d in attrs.get("dilations", [1])))
        if not ok:
            new_nodes.append(n); continue
        W = numpy_helper.to_array(w)                       # [Cout, Cin, 1]
        Wt = np.ascontiguousarray(W[:, :, 0].T)            # [Cin, Cout]
        wt_name = n.input[1] + "_pw_T"
        g.initializer.append(numpy_helper.from_array(Wt, wt_name))
        base = n.name or n.output[0]
        t_in, mm_out, t_out = base + "_pw_in", base + "_pw_mm", n.output[0]
        new_nodes.append(helper.make_node("Transpose", [n.input[0]], [t_in], perm=[0, 2, 1], name=base + "_T1"))
        if len(n.input) > 2 and n.input[2] in init:
            new_nodes.append(helper.make_node("MatMul", [t_in, wt_name], [mm_out], name=base + "_MM"))
            b = numpy_helper.to_array(init[n.input[2]]).reshape(-1)
            b_name = n.input[2] + "_pw_b"
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(b), b_name))
            add_out = base + "_pw_add"
            new_nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out], name=base + "_Add"))
            last = add_out
        else:
            new_nodes.append(helper.make_node("MatMul", [t_in, wt_name], [mm_out], name=base + "_MM"))
            last = mm_out
        new_nodes.append(helper.make_node("Transpose", [last], [t_out], perm=[0, 2, 1], name=base + "_T2"))
        moved += int(np.prod(w.dims)); n_rw += 1
    del g.node[:]
    g.node.extend(new_nodes)
    # drop the now-unused Conv weights and biases
    used = {i for n in g.node for i in n.input}
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    return {"pointwise_convs_rewritten": n_rw, "params_moved_to_matmul": moved}


def _params(model: onnx.ModelProto) -> int:
    return sum(int(np.prod(t.dims)) for t in model.graph.initializer if t.data_type == 1)


def _size(path: Path) -> int:
    d = path.with_suffix(path.suffix + ".data")
    return path.stat().st_size + (d.stat().st_size if d.exists() else 0)


def quantize_nbits_file(src: Path, dst: Path, bits: int = 4, block_size: int = 128,
                        rewrite: bool = True, quantize: bool = True) -> dict:
    """One ONNX file: optional pointwise-Conv rewrite, optional MatMulNBits."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    t0 = time.time()
    model = onnx.load(str(src))
    p_total = _params(model)
    rep = {"file": src.name, "params_float_total": p_total}
    if rewrite:
        rep.update(rewrite_pointwise_conv(model))
    if quantize:
        q = MatMulNBitsQuantizer(model, bits=bits, block_size=block_size, is_symmetric=True)
        q.process()
        q.model.save_model_to_file(str(dst), True)
        m = onnx.load(str(dst), load_external_data=False)
    else:
        onnx.save(model, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=dst.name + ".data")
        m = onnx.load(str(dst), load_external_data=False)

    def attr(n, k):
        return next(a.i for a in n.attribute if a.name == k)
    p_nbits = sum(attr(n, "K") * attr(n, "N") for n in m.graph.node if n.op_type == "MatMulNBits")
    rep.update({"MatMulNBits": sum(1 for n in m.graph.node if n.op_type == "MatMulNBits"),
                "MatMul_left": sum(1 for n in m.graph.node if n.op_type == "MatMul"),
                "Conv_left_fp32": sum(1 for n in m.graph.node if n.op_type == "Conv"),
                "params_int4": p_nbits, "int4_fraction": round(p_nbits / max(p_total, 1), 4),
                "bytes": _size(dst), "bytes_fp32": _size(src), "build_s": round(time.time() - t0, 1)})
    return rep


def build_nbits_dir(src_dir: Path, dst_dir: Path, components: list[str], bits: int = 4,
                    block_size: int = 128, rewrite: bool = True, quantize: bool = True) -> dict:
    """Variant directory: the chosen components rewritten and quantized, the rest symlinked."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    modify = {SUPERTONIC_COMPONENTS[c] for c in components}
    reports = []
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        if ".cache" in rel_root.parts:
            continue
        (dst_dir / rel_root).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = str(rel_root / f) if str(rel_root) != "." else f
            s, d = src_dir / rel, dst_dir / rel
            if rel in modify:
                reports.append(quantize_nbits_file(s, d, bits, block_size, rewrite, quantize))
            else:
                os.symlink(s, d)
    mode = ("ort_matmulnbits_w%d_b%d" % (bits, block_size) if quantize else "fp32_rewritten") + ("_pwrewrite" if rewrite else "")
    return {"mode": mode, "bits": bits if quantize else 32, "block_size": block_size, "symmetric": True,
            "pointwise_rewrite": rewrite, "files": reports}
