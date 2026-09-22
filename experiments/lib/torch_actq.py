"""Simulated dynamic ACTIVATION quantization for PyTorch models (Kokoro, OmniVoice)."""
from __future__ import annotations

import re
from typing import Iterable

import torch
import torch.nn as nn

from lib.rtn import QUANT_TYPES

SCHEMES = ("per_tensor", "per_channel", "per_token")
EPS = 1e-8


def _reduce_dims(scheme: str, x: torch.Tensor, module: nn.Module) -> list[int] | None:
    """Dims to reduce over (keepdim)."""
    rank = x.dim()
    if scheme == "per_tensor" or rank < 2:
        return None
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d)):
        if scheme == "per_channel":
            return [d for d in range(rank) if d != 1]
        if scheme == "per_token":
            return [0, 1]
    else:
        if scheme == "per_channel":
            return [d for d in range(rank) if d != rank - 1]
        if scheme == "per_token":
            return [rank - 1]
    raise ValueError(f"unknown activation scheme: {scheme}")


@torch.no_grad()
def fakequant_activation(x: torch.Tensor, bits: int, scheme: str, module: nn.Module) -> torch.Tensor:
    if not torch.is_floating_point(x):
        return x
    qmax = float(2 ** (bits - 1) - 1)
    xf = x.float()
    dims = _reduce_dims(scheme, xf, module)
    if dims is None:
        amax = xf.abs().amax()
    else:
        amax = xf.abs().amax(dim=dims, keepdim=True)
    s = torch.clamp(amax / qmax, min=EPS)
    xq = torch.clamp(torch.round(xf / s), -qmax, qmax) * s
    return xq.to(x.dtype)


class _ActQHook:
    __slots__ = ("bits", "scheme", "module", "n_calls")

    def __init__(self, bits: int, scheme: str, module: nn.Module):
        self.bits, self.scheme, self.module, self.n_calls = bits, scheme, module, 0

    def __call__(self, module: nn.Module, args: tuple):
        if not args:
            return None
        self.n_calls += 1
        x = args[0]
        if not torch.is_tensor(x):
            return None
        return (fakequant_activation(x, self.bits, self.scheme, self.module),) + tuple(args[1:])


def apply_act_fakequant(
    model: nn.Module,
    bits: int = 8,
    scheme: str = "per_tensor",
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
) -> dict:
    """Register input fake-quant hooks on weight-bearing modules."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown activation scheme: {scheme} (want one of {SCHEMES})")
    inc = [re.compile(p) for p in include] if include else None
    exc = [re.compile(p) for p in exclude] if exclude else []

    hooked, skipped, handles = [], [], []
    by_type: dict[str, int] = {}
    lstm_left = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.LSTM):
            lstm_left += 1
            continue
        if not isinstance(module, QUANT_TYPES):
            continue
        if inc is not None and not any(p.search(name) for p in inc):
            skipped.append(name)
            continue
        if any(p.search(name) for p in exc):
            skipped.append(name)
            continue
        h = module.register_forward_pre_hook(_ActQHook(bits, scheme, module))
        handles.append(h)
        hooked.append(name)
        by_type[type(module).__name__] = by_type.get(type(module).__name__, 0) + 1

    return {
        "mode": "torch_act_fakequant",
        "act_bits": bits,
        "act_scheme": scheme,
        "n_sites": len(hooked),
        "n_skipped": len(skipped),
        "sites_by_type": by_type,
        "lstm_modules_not_hooked": lstm_left,
        "hooked_modules": hooked,
        "skipped_modules": skipped,
        "_handles": handles,
    }


def remove_act_fakequant(report: dict) -> None:
    for h in report.get("_handles", []):
        h.remove()
    report["_handles"] = []


def add_act_args(ap) -> None:
    ap.add_argument("--act-scheme", default="none", choices=["none", *SCHEMES],
                    help="simulated dynamic activation quantization on every weight-bearing module of the "
                         "model's synthesis path, on top of whatever --quant did to the weights "
                         "(per_tensor = what the real dynamic int8 paths do; per_channel / per_token are "
                         "the finer alternatives). Lane 8, 2026-09-16.")
    ap.add_argument("--act-bits", type=int, default=8, help="--act-scheme: activation bits")


def apply_act_roots(roots: dict, args) -> dict | None:
    """Hook every root in `roots` ({name: (module, include, exclude)} or {name: module})."""
    if getattr(args, "act_scheme", "none") == "none":
        return None
    per_root, handles = {}, []
    for name, spec in roots.items():
        mod, inc, exc = (spec if isinstance(spec, tuple) else (spec, None, None))
        r = apply_act_fakequant(mod, bits=args.act_bits, scheme=args.act_scheme, include=inc, exclude=exc)
        handles += r.pop("_handles")
        per_root[name] = {k: v for k, v in r.items() if k not in ("hooked_modules", "skipped_modules")}
        per_root[name]["hooked_modules_head"] = r["hooked_modules"][:20]
    rep = {"mode": "torch_act_fakequant", "act_bits": args.act_bits, "act_scheme": args.act_scheme,
           "n_sites": sum(v["n_sites"] for v in per_root.values()), "per_root": per_root}
    print(f"[actq] a{args.act_bits} {args.act_scheme} on {list(roots)} -> {rep['n_sites']} sites")
    return rep
