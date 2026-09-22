"""Real int8 nn.Linear kernels via torchao, applied to a model root with an optional exclude regex (keep codecs / vocoders out), plus an in-place torch.compile of a module's forward."""
from __future__ import annotations

import re
import time

import torch


def torchao_config(mode: str):
    """int8dyn = W8A8 dynamic per-token; int8wo = int8 weight-only; int4wo = int4 weight-only, group 128, tinygemm packing."""
    from torchao.quantization import (Int4WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig,
                                      Int8WeightOnlyConfig)
    if mode == "int8dyn":
        return Int8DynamicActivationInt8WeightConfig()
    if mode == "int8wo":
        return Int8WeightOnlyConfig()
    if mode == "int4wo":
        return Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d")
    raise ValueError(mode)


def apply_torchao(root: torch.nn.Module, mode: str, exclude: str | None = None) -> dict:
    """mode "bf16": cast the root to bfloat16 and quantize nothing (the dtype control for the int4 rows, whose tinygemm kernel accepts bf16 only; models that run in fp32 are cast the same way before int4wo, """
    from torchao.quantization import quantize_
    pat = re.compile(exclude) if exclude else None
    names = {n for n, m in root.named_modules()
             if isinstance(m, torch.nn.Linear) and (pat is None or not pat.search(n))}
    n_par = sum(root.get_submodule(n).weight.numel() for n in names)
    dtype_before = str(next(root.parameters()).dtype)
    cast = False
    if mode in ("bf16", "int4wo") and any(root.get_submodule(n).weight.dtype != torch.bfloat16 for n in names):
        root.to(torch.bfloat16); cast = True
        print(f"[torchao] root cast {dtype_before} -> bfloat16 ({mode})")
    if mode == "bf16":
        return {"mode": "bf16", "exclude": exclude, "n_linear": len(names), "linear_params": n_par,
                "cast_to_bf16": cast, "dtype_before": dtype_before, "quantize_s": 0.0}
    cfg = torchao_config(mode)
    t0 = time.time()
    quantize_(root, cfg, filter_fn=lambda m, fqn: fqn in names)
    rep = {"mode": mode, "exclude": exclude, "n_linear": len(names), "linear_params": n_par,
           "cast_to_bf16": cast, "dtype_before": dtype_before,
           "quantize_s": round(time.time() - t0, 2), "torchao_version": __import__("torchao").__version__}
    print(f"[torchao] {mode}: {len(names)} Linear modules, {n_par/1e6:.1f}M params, {rep['quantize_s']}s"
          + (f" (excluding /{exclude}/)" if exclude else ""))
    return rep


def compile_forward(module: torch.nn.Module, label: str) -> None:
    """torch.compile the module's forward in place (dynamic shapes)."""
    module.forward = torch.compile(module.forward, dynamic=True)
    print(f"[compile] torch.compile(dynamic=True) on {label}.forward")
