"""Weight-only round-to-nearest (RTN) fake quantization for PyTorch models."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

QUANT_TYPES = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
)


def _out_channel_dim(module: nn.Module) -> int:
    if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
        return 1  # weight shape (in, out, k...)
    return 0  # Linear / Conv: (out, in, k...)


def _is_dense_general(module: nn.Module) -> bool:
    """Dia's DenseGeneral (dia/layers.py): a tensordot kernel with attributes in_shapes / out_features instead of an nn.Linear."""
    return (type(module).__name__ == "DenseGeneral" and hasattr(module, "in_shapes")
            and hasattr(module, "out_features") and isinstance(getattr(module, "weight", None), torch.Tensor))


def strip_weight_norm(module: nn.Module) -> bool:
    """Make `module.weight` a plain Parameter so an in-place write sticks."""
    if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
        torch.nn.utils.remove_weight_norm(module)
        return True
    if parametrize.is_parametrized(module, "weight"):
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
        return True
    return False

@torch.no_grad()
def rtn_quantize_tensor(
    w: torch.Tensor, bits: int, scheme: str = "per_channel", ch_dim: int = 0
) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    orig_dtype = w.dtype
    wf = w.float()

    if scheme == "per_tensor":
        scale = wf.abs().amax().clamp(min=1e-12) / qmax
        wq = (wf / scale).round().clamp(-qmax, qmax) * scale
    elif scheme == "per_channel":
        wm = wf.movedim(ch_dim, 0).contiguous()
        flat = wm.reshape(wm.shape[0], -1)
        scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
        qflat = (flat / scale).round().clamp(-qmax, qmax) * scale
        wq = qflat.reshape(wm.shape).movedim(0, ch_dim)
    elif scheme.startswith("group:"):
        parts = scheme.split(":")
        gs = int(parts[1])
        two_level = len(parts) > 2 and parts[2] == "2l"
        wm = wf.movedim(ch_dim, 0).contiguous()
        flat = wm.reshape(wm.shape[0], -1)
        n = flat.shape[1]
        pad = (gs - n % gs) % gs
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        g = flat.reshape(flat.shape[0], -1, gs)
        scale = g.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / qmax
        if two_level:
            sup = scale.amax(dim=1, keepdim=True) / 255.0
            scale = (scale / sup).round().clamp(1, 255) * sup
        qg = (g / scale).round().clamp(-qmax, qmax) * scale
        qflat = qg.reshape(flat.shape[0], -1)[:, :n]
        wq = qflat.reshape(wm.shape).movedim(0, ch_dim)
    else:
        raise ValueError(f"unknown scheme: {scheme}")

    return wq.to(orig_dtype)


@torch.no_grad()
def apply_rtn(
    model: nn.Module,
    bits: int,
    scheme: str = "per_channel",
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    quantize_embeddings: bool = False,
) -> dict:
    """Fake-quantize weights in place."""
    inc = [re.compile(p) for p in include] if include else None
    exc = [re.compile(p) for p in exclude] if exclude else []

    quantized, skipped, stripped = [], [], []
    total_params = 0
    quant_params = 0

    for name, module in model.named_modules():
        dense_general = _is_dense_general(module)
        is_target = isinstance(module, QUANT_TYPES) or dense_general or (
            quantize_embeddings and isinstance(module, nn.Embedding)
        )
        if not is_target:
            continue
        if strip_weight_norm(module):
            stripped.append(name)
        w = module.weight
        total_params += w.numel()
        if inc is not None and not any(p.search(name) for p in inc):
            skipped.append(name)
            continue
        if any(p.search(name) for p in exc):
            skipped.append(name)
            continue
        if dense_general:
            n_in = int(np.prod(module.in_shapes))
            w2 = w.data.reshape(n_in, -1)
            module.weight.data.copy_(
                rtn_quantize_tensor(w2, bits=bits, scheme=scheme, ch_dim=1).reshape(w.shape)
            )
            quantized.append(name)
            quant_params += w.numel()
            continue
        ch_dim = 0 if isinstance(module, nn.Embedding) else _out_channel_dim(module)
        module.weight.data.copy_(
            rtn_quantize_tensor(w.data, bits=bits, scheme=scheme, ch_dim=ch_dim)
        )
        quantized.append(name)
        quant_params += w.numel()

    return {
        "bits": bits,
        "scheme": scheme,
        "n_modules_quantized": len(quantized),
        "n_modules_skipped": len(skipped),
        "n_weight_norm_stripped": len(stripped),
        "weight_norm_stripped": stripped,
        "quant_params": quant_params,
        "total_quantizable_params": total_params,
        "quant_fraction": round(quant_params / max(total_params, 1), 4),
        "quantized_modules": quantized,
        "skipped_modules": skipped,
    }
