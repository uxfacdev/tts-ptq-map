"""SmoothQuant-style activation-aware weight-only RTN (calibration plan, target 2)."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from lib.rtn import QUANT_TYPES, _out_channel_dim, rtn_quantize_tensor, strip_weight_norm

CALIB_SEED_BASE = 91000

_EPS = 1e-8  # guards zero act/weight channels in the fp32 scale math


def _compile(patterns: Iterable[str] | None) -> list[re.Pattern] | None:
    return [re.compile(p) for p in patterns] if patterns else None


def _in_scope(name: str, inc, exc) -> bool:
    if inc is not None and not any(p.search(name) for p in inc):
        return False
    if exc and any(p.search(name) for p in exc):
        return False
    return True


@torch.no_grad()
def collect_act_scales(
    model: nn.Module,
    texts: list[str],
    *,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    num_step: int = 32,
    seed_base: int = CALIB_SEED_BASE,
    generate_kwargs: dict | None = None,
    generate_fn=None,
) -> dict[str, torch.Tensor]:
    """Run fp generations over `texts`, recording per-input-channel activation absmax for every in-scope nn.Linear."""
    inc, exc = _compile(include), _compile(exclude)
    stats: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    def make_hook(name: str, ch_axis: int):
        def hook(module, inputs):
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            ax = ch_axis % x.ndim
            red = tuple(i for i in range(x.ndim) if i != ax)
            v = x.detach().float().abs().amax(dim=red)
            prev = stats.get(name)
            stats[name] = v if prev is None else torch.maximum(prev, v)
            counts[name] = counts.get(name, 0) + 1
        return hook

    n_hooked = 0
    for name, module in model.named_modules():
        if not _in_scope(name, inc, exc):
            continue
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_pre_hook(make_hook(name, -1)))
            n_hooked += 1
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)) and module.groups == 1:
            # conv input is (N, C, ...): channel axis 1
            handles.append(module.register_forward_pre_hook(make_hook(name, 1)))
            n_hooked += 1

    was_training = model.training
    model.eval()
    try:
        for i, text in enumerate(texts):
            torch.manual_seed(seed_base + i)
            np.random.seed(seed_base + i)
            if generate_fn is not None:
                generate_fn(text, i)
            else:
                model.generate(text=text, num_step=num_step,
                               **(generate_kwargs or {}))
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    out = {k: v.detach().cpu() for k, v in stats.items()}
    if counts:
        cvals = sorted(counts.values())
        print(f"[smooth] act scales: {len(out)}/{n_hooked} hooked Linears saw "
              f"input over {len(texts)} texts "
              f"(calls/module min {cvals[0]} max {cvals[-1]})")
    else:
        print(f"[smooth] WARNING: {n_hooked} Linears hooked, none saw input")
    return out


@torch.no_grad()
def apply_smooth_rtn(
    model: nn.Module,
    act_scales: dict[str, torch.Tensor],
    *,
    alpha: float = 0.5,
    bits: int = 4,
    scheme: str = "per_channel",
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    n_calib_texts: int | None = None,
) -> dict:
    """Smooth-scale + RTN fake-quantize in-scope Linears in place."""
    inc, exc = _compile(include), _compile(exclude)
    quantized: dict[str, int] = {}  # name -> weight numel (smoothed)
    plain_rtn: dict[str, int] = {}  # name -> weight numel (plain fallback)
    skipped, no_stats = [], []
    total_params = 0
    quant_params = 0

    for name, module in model.named_modules():
        if not isinstance(module, QUANT_TYPES):
            continue
        strip_weight_norm(module)
        w = module.weight
        total_params += w.numel()
        if not _in_scope(name, inc, exc):
            skipped.append(name)
            continue
        smoothable = isinstance(module, nn.Linear) or (
            isinstance(module, (nn.Conv1d, nn.Conv2d)) and module.groups == 1)
        a = act_scales.get(name) if smoothable else None
        if a is None:
            ch_dim = _out_channel_dim(module)
            module.weight.data.copy_(
                rtn_quantize_tensor(w.data, bits=bits, scheme=scheme, ch_dim=ch_dim))
            if smoothable:
                no_stats.append(name)
            plain_rtn[name] = w.numel()
            quant_params += w.numel()
            continue

        orig_shape, orig_dtype = w.shape, w.dtype
        wf = w.data.float()               # Linear: (out, in); Conv: (out, in, k...)
        red = tuple(i for i in range(wf.ndim) if i != 1)
        w_max = wf.abs().amax(dim=red)    # per-input-channel, shape (in,)
        af = a.to(wf.device).float()
        assert af.shape == w_max.shape,\
            f"{name}: act stat {tuple(af.shape)} vs weight in-dim {tuple(w_max.shape)}"

        s = (af.clamp(min=_EPS) ** alpha) / (w_max.clamp(min=_EPS) ** (1.0 - alpha))
        s = torch.where(torch.isfinite(s) & (af > _EPS) & (w_max > _EPS),
                        s, torch.ones_like(s))
        s = s.clamp(min=_EPS)
        sb = s.reshape([1, -1] + [1] * (wf.ndim - 2))    # broadcast over in-dim

        wq = rtn_quantize_tensor(wf * sb, bits=bits, scheme=scheme, ch_dim=0) / sb
        wq = wq.to(orig_dtype)
        assert wq.shape == orig_shape and wq.dtype == orig_dtype
        module.weight.data.copy_(wq)
        quantized[name] = w.numel()
        quant_params += w.numel()

    return {
        "mode": "smooth_rtn",
        "bits": bits,
        "scheme": scheme,
        "alpha": alpha,
        "n_calib_texts": n_calib_texts,
        "n_modules_quantized": len(quantized) + len(plain_rtn),
        "n_modules_smoothed": len(quantized),
        "n_modules_plain_rtn": len(plain_rtn),
        "n_modules_skipped": len(skipped),
        "n_in_scope_no_stats": len(no_stats),
        "quant_params": quant_params,
        "smooth_params": sum(quantized.values()),
        "plain_rtn_params": sum(plain_rtn.values()),
        "total_quantizable_params": total_params,
        "quant_fraction": round(quant_params / max(total_params, 1), 4),
        "params_per_module": quantized,
        "quantized_modules": sorted(quantized) + sorted(plain_rtn),
        "plain_rtn_modules": sorted(plain_rtn),
        "skipped_modules": skipped,
        "in_scope_no_stats_modules": no_stats,
    }
