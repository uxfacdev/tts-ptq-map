"""Calibrated weight-only PTQ on one component of any torch runner: the hard cases of the map - Kyutai's depth transformer and F5-TTS's vocoder - under the two calibration methods the paper already uses """
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn

from lib.rtn import QUANT_TYPES, apply_rtn, strip_weight_norm
from lib.smooth_rtn import apply_smooth_rtn, collect_act_scales

EXP = Path(__file__).resolve().parents[1]
GPTQ_CALIB_SEED = 92000
METHODS = ("smooth", "gptq")


def load_calib_texts(n: int = 64, langs: Iterable[str] = ("en",)) -> list[str]:
    texts = []
    for lang in langs:
        lines = (EXP / "data" / f"calib_{lang}.txt").read_text(encoding="utf-8").splitlines()
        texts += [t for t in lines[:n] if t.strip()]
    eval_set = set()
    for lang in ("en", "ko"):
        eval_set |= set((EXP / "data" / f"sentences_{lang}.txt").read_text(encoding="utf-8").splitlines())
    assert not (set(texts) & eval_set), "calibration text overlaps the evaluation set"
    return texts


def _in_scope(name: str, inc, exc) -> bool:
    if inc is not None and not any(p.search(name) for p in inc):
        return False
    if exc is not None and any(p.search(name) for p in exc):
        return False
    return True


def add_calib_args(ap) -> None:
    ap.add_argument("--calib-method", default=None, choices=list(METHODS),
                    help="lane 10: calibrated PTQ (--quant w4/w8 --scope X) instead of plain RTN")
    ap.add_argument("--calib-n", type=int, default=64, help="calibration sentences from data/calib_en.txt")
    ap.add_argument("--smooth-alpha", type=float, default=0.5)


def calibrated_quantize(root: nn.Module, *, method: str, bits: int, scheme: str,
                        include: Iterable[str] | None, exclude: Iterable[str] | None,
                        generate_fn: Callable[[str, int], None], texts: list[str],
                        alpha: float = 0.5) -> dict:
    """Quantize the in-scope modules of `root` with calibration; returns a report in the apply_rtn shape plus method fields."""
    t0 = time.time()
    if method == "smooth":
        scales = collect_act_scales(root, texts, include=include, exclude=exclude, generate_fn=generate_fn)
        r = apply_smooth_rtn(root, scales, alpha=alpha, bits=bits, scheme=scheme,
                             include=include, exclude=exclude, n_calib_texts=len(texts))
        r = {k: v for k, v in r.items() if k not in ("params_per_module", "plain_rtn_modules", "in_scope_no_stats_modules")}
        r.update({"method": "smooth", "alpha": alpha, "library": "lib/smooth_rtn.py (AWQ-style scaling, no clip search)"})
    elif method == "gptq":
        r = _gptq(root, bits=bits, scheme=scheme, include=include, exclude=exclude, generate_fn=generate_fn, texts=texts)
    else:
        raise ValueError(method)
    r.update({"bits": bits, "scheme": scheme, "n_calib_texts": len(texts), "calibration_seconds": round(time.time() - t0, 1)})
    return r


def _gptq(root, *, bits, scheme, include, exclude, generate_fn, texts) -> dict:
    from gptqmodel.quantization import GPTQ, QuantizeConfig
    inc = [re.compile(p) for p in include] if include else None
    exc = [re.compile(p) for p in exclude] if exclude else None
    if scheme == "per_channel":
        group = -1
    elif scheme.startswith("group:"):
        group = int(scheme.split(":")[1])
    else:
        raise ValueError(f"gptq supports per_channel or group:N, not {scheme}")
    linears = [(n, m) for n, m in root.named_modules() if isinstance(m, nn.Linear) and _in_scope(n, inc, exc)]
    for _, lin in linears:
        strip_weight_norm(lin)
    tasks, hooks = {}, []
    for name, lin in linears:
        # act_group_aware defaults to True in 7.3.5 and refuses group_size -1 (per-channel)
        g = GPTQ(lin, qcfg=QuantizeConfig(bits=bits, group_size=group, sym=True, desc_act=False, act_group_aware=False))
        g.quantizer.configure(perchannel=True)
        tasks[name] = g

    def make_hook(n):
        def hook(_m, inp, _o):
            tasks[n].add_batch(inp[0].detach(), torch.empty(0))
        return hook
    for name, lin in linears:
        hooks.append(lin.register_forward_hook(make_hook(name)))
    print(f"[gptq] Hessian capture over {len(texts)} generations ({len(linears)} Linears) ...", flush=True)
    with torch.no_grad():
        for i, text in enumerate(texts):
            torch.manual_seed(GPTQ_CALIB_SEED + i)
            np.random.seed(GPTQ_CALIB_SEED + i)
            generate_fn(text, i)
    for h in hooks:
        h.remove()
    losses, dead = {}, []
    for name, g in tasks.items():
        if getattr(g, "nsamples", 0) == 0:
            dead.append(name); g.free(); continue
        *_, loss, _damp = g.fasterquant(blocksize=128, percdamp=0.01, group_size=group, actorder=False, static_groups=False)
        losses[name] = round(float(loss), 6)
        g.free()
    torch.cuda.empty_cache()
    rest = [n for n, m in root.named_modules() if isinstance(m, QUANT_TYPES) and _in_scope(n, inc, exc)
            and (not isinstance(m, nn.Linear) or n in dead)]
    plain = apply_rtn(root, bits=bits, scheme=scheme, include=[f"^{re.escape(n)}$" for n in rest], exclude=None) if rest else None
    q_params = sum(m.weight.numel() for n, m in linears if n in losses) + (plain["quant_params"] if plain else 0)
    lv = sorted(losses.values())
    if not lv:
        raise ValueError(f"gptq: no nn.Linear in scope {include}; use --calib-method smooth for convolutional components")
    print(f"[gptq] {len(losses)} Linears quantized; loss median {lv[len(lv)//2]:.5f} max {lv[-1]:.5f}; "
          f"plain RTN on {len(rest)} other in-scope modules ({len(dead)} Linears saw no input)", flush=True)
    return {"method": "gptq", "library": "gptqmodel 7.3.5 per-layer GPTQ (fasterquant)", "desc_act": False, "sym": True,
            "group_size": group, "n_linears_gptq": len(losses), "n_plain_rtn": len(rest), "no_input_linears": dead,
            "loss_median": lv[len(lv)//2] if lv else None, "loss_max": lv[-1] if lv else None,
            "n_modules_quantized": len(losses) + (plain["n_modules_quantized"] if plain else 0),
            "quant_params": int(q_params),
            "quantized_modules": list(losses) + (plain["quantized_modules"] if plain else []),
            "per_layer_loss": losses}
