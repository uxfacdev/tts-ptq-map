"""GPTQ / AWQ calibration of the OmniVoice LM backbone (GPU box, in Docker)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))


def load_calib_texts(n_en: int, n_ko: int) -> list[str]:
    en = (EXP / "data" / "calib_en.txt").read_text(encoding="utf-8").splitlines()
    ko = (EXP / "data" / "calib_ko.txt").read_text(encoding="utf-8").splitlines()
    eval_set = set(
        (EXP / "data" / "sentences_en.txt").read_text(encoding="utf-8").splitlines()
    ) | set(
        (EXP / "data" / "sentences_ko.txt").read_text(encoding="utf-8").splitlines()
    )
    texts = [t for t in en[:n_en] if t.strip()] + [t for t in ko[:n_ko] if t.strip()]
    overlap = set(texts) & eval_set
    assert not overlap, f"calibration text overlaps the evaluation set: {len(overlap)} lines"
    print(f"[calib] {len(texts)} calibration sentences ({n_en} EN + {n_ko} KO, FLORES dev)")
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["gptq", "awq"])
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--n-en", type=int, default=64)
    ap.add_argument("--n-ko", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from omnivoice import OmniVoice

    sys.path.insert(0, str(EXP / "runners"))
    from run_omnivoice import detect_lm_prefix

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    texts = load_calib_texts(args.n_en, args.n_ko)

    print("[load] OmniVoice on cuda ...")
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda",
                                      dtype=torch.float16)
    lm_prefix = detect_lm_prefix(model)
    lm = model
    for part in lm_prefix.split("."):
        if part:
            lm = getattr(lm, part)
    n_lm = sum(p.numel() for p in lm.parameters())
    print(f"[load] LM backbone at '{lm_prefix}': {n_lm/1e6:.1f}M params")

    t0 = time.time()
    if args.method == "gptq":
        report = run_gptq(model, lm, texts, args)
    else:
        report = run_awq(model, lm_prefix, texts, args)
    calib_s = time.time() - t0

    import safetensors.torch as st
    sd = {f"{lm_prefix}.{k}" if lm_prefix else k: v.to(torch.float16).contiguous().cpu()
          for k, v in lm.state_dict().items()}
    st.save_file(sd, str(outdir / "lm_calibrated.safetensors"))

    report.update({
        "method": args.method, "bits": args.bits, "group_size": args.group_size,
        "lm_prefix": lm_prefix, "lm_params": n_lm,
        "n_calib_sentences": len(texts), "seq_len": args.seq_len,
        "calibration_seconds": round(calib_s, 1),
        "tensors_written": len(sd),
        "output_format": "dequantized fp16 state_dict (simulated-quant "
                         "methodology, matches lib/rtn.py)",
    })
    (outdir / "calibration_report.json").write_text(json.dumps(report, indent=1))
    print(f"\n[done] {calib_s:.0f}s -> {outdir}")
    print(f"       {len(sd)} tensors. Next: sync back, then\n"
          f"       run_omnivoice.py --load-quant-dir {outdir} --device <same as baseline>")


GPTQ_CALIB_SEED = 92000  # distinct: eval 88000, onnx-calib 90000, smooth 91000


def run_gptq(model, lm, texts, args) -> dict:
    """Per-layer GPTQ via gptqmodel 7.3.5."""
    import numpy as np
    import torch
    import torch.nn as nn
    from gptqmodel.quantization import GPTQ, QuantizeConfig

    targets = [(n, m) for n, m in lm.named_modules() if isinstance(m, nn.Linear)]
    tasks: dict[str, object] = {}
    hooks = []
    for name, lin in targets:
        g = GPTQ(lin, qcfg=QuantizeConfig(bits=args.bits,
                                          group_size=args.group_size,
                                          sym=True, desc_act=False))
        g.quantizer.configure(perchannel=True)
        tasks[name] = g

    def make_hook(n):
        def hook(_mod, inp, _out):
            tasks[n].add_batch(inp[0].detach(), torch.empty(0))
        return hook

    for name, lin in targets:
        hooks.append(lin.register_forward_hook(make_hook(name)))
    print(f"[gptq] Hessian capture over {len(texts)} generations "
          f"({len(targets)} Linears) ...")
    with torch.no_grad():
        for i, text in enumerate(texts):
            torch.manual_seed(GPTQ_CALIB_SEED + i)
            np.random.seed(GPTQ_CALIB_SEED + i)
            model.generate(text=text, num_step=4)
    for h in hooks:
        h.remove()

    losses, dead = {}, []
    t0 = time.time()
    for name, g in tasks.items():
        if getattr(g, "nsamples", 0) == 0:
            dead.append(name)
            g.free()
            continue
        _scale, _zero, _gidx, _dur, loss, _damp = g.fasterquant(
            blocksize=128, percdamp=0.01, group_size=args.group_size,
            actorder=False, static_groups=False)
        losses[name] = round(float(loss), 6)
        g.free()
    torch.cuda.empty_cache()
    assert not dead, f"{len(dead)} Linears saw no calibration input: {dead[:5]}"
    lv = sorted(losses.values())
    print(f"[gptq] {len(losses)} Linears quantized in {time.time() - t0:.0f}s; "
          f"loss median {lv[len(lv) // 2]:.5f} max {lv[-1]:.5f}")
    return {"library": "gptqmodel 7.3.5 per-layer GPTQ (fasterquant)",
            "desc_act": False, "sym": True, "calib_num_step": 4,
            "n_linears": len(losses),
            "loss_median": lv[len(lv) // 2], "loss_max": lv[-1],
            "per_layer_loss": losses}


def run_awq(model, lm_prefix, texts, args) -> dict:
    """Activation-aware weight scaling (AWQ/SmoothQuant-style) + group RTN, via the in-repo lib/smooth_rtn.py."""
    import re

    from lib.smooth_rtn import apply_smooth_rtn, collect_act_scales

    inc = [f"^{re.escape(lm_prefix)}\\."] if lm_prefix else None
    scales = collect_act_scales(model, texts, include=inc, num_step=4)
    report = apply_smooth_rtn(model, scales, alpha=0.5, bits=args.bits,
                              scheme=f"group:{args.group_size}", include=inc,
                              n_calib_texts=len(texts))
    report["library"] = "lib/smooth_rtn.py (AWQ-style scaling, no clip search)"
    report["alpha"] = 0.5
    return {k: v for k, v in report.items()
            if k not in ("quantized_modules", "skipped_modules",
                         "params_per_module", "plain_rtn_modules",
                         "in_scope_no_stats_modules")}


if __name__ == "__main__":
    main()
