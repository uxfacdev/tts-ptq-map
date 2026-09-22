"""VoxCPM-0.5B (OpenBMB, Apache-2.0; voxcpm 2.0.3, architecture "voxcpm") runner: the second blind test of the staged procedure."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.rtn import apply_rtn  # noqa: E402
from lib.torchao_util import apply_torchao, compile_forward  # noqa: E402
from lib.calib_ptq import add_calib_args, calibrated_quantize, load_calib_texts  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 77000
MODEL_ID = "openbmb/VoxCPM-0.5B"
SCOPES = {
    "lm": [r"^base_lm\."],
    "reslm": [r"^residual_lm\."],
    "encoder": [r"^feat_encoder\."],
    "dit": [r"^feat_decoder\."],
    "vae": [r"^audio_vae\.decoder\."],
    "proj": [r"^(fsq_layer|enc_to_lm_proj|lm_to_dit_proj|res_to_dit_proj|stop_proj|stop_head)\."],
}
SCOPES["all"] = [p for k in ("lm", "reslm", "encoder", "dit", "vae", "proj") for p in SCOPES[k]]
COMPONENTS = {"base_lm": "base_lm", "residual_lm": "residual_lm", "feat_encoder": "feat_encoder",
              "feat_decoder": "feat_decoder", "audio_vae.decoder": "audio_vae.decoder"}


def quantize(tm, scope: str, bits: int, scheme: str) -> dict:
    r = apply_rtn(tm, bits=bits, scheme=scheme, include=SCOPES[scope], exclude=None)
    r.update({"scope": scope, "bits": bits, "scheme": scheme})
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", default="en", choices=["en"])
    ap.add_argument("--quant", default="none", choices=["none", "w8", "w6", "w4", "mixed"])
    ap.add_argument("--scheme", default="per_channel")
    ap.add_argument("--scope", default="all", choices=list(SCOPES))
    ap.add_argument("--mixed-spec", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--torchao", default="none", choices=["none", "int8dyn", "int8wo", "int4wo", "bf16"],
                    help="real kernels (torchao) on the text-semantic LM only; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--cfg-value", type=float, default=2.0)
    ap.add_argument("--num-step", type=int, default=10, help="local DiT inference timesteps")
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--calib-spec", default=None,
                    help="lane 10b: with --quant mixed, the scopes to calibrate, comma list of scope or scope=method "
                         "(method defaults to --calib-method), e.g. dit=gptq,vae=smooth")
    add_calib_args(ap)
    args = ap.parse_args()

    from voxcpm import VoxCPM

    t0 = time.time()
    model = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False, optimize=False, device=args.device)
    tm = model.tts_model
    load_s = time.time() - t0
    n_all = {k: sum(p.numel() for p in tm.get_submodule(v).parameters()) for k, v in COMPONENTS.items()}

    quant_report = None

    def gen_fn(text, i):
        with torch.inference_mode():
            model.generate(text=text, cfg_value=args.cfg_value, inference_timesteps=args.num_step,
                           max_len=args.max_len, normalize=False, denoise=False, retry_badcase=False)

    def quantize_any(sc: str, bits: int) -> dict:
        calib_scopes = ({args.scope: args.calib_method} if args.calib_method else {})
        if args.calib_spec:
            calib_scopes = {kv.split("=")[0]: (kv.split("=")[1] if "=" in kv else args.calib_method) for kv in args.calib_spec.split(",")}
        if sc in calib_scopes and calib_scopes[sc]:
            r = calibrated_quantize(tm, method=calib_scopes[sc], bits=bits, scheme=args.scheme, include=SCOPES[sc],
                                    exclude=None, generate_fn=gen_fn, texts=load_calib_texts(args.calib_n), alpha=args.smooth_alpha)
            r.pop("per_layer_loss", None)
            r.update({"scope": sc, "n_weight_norm_stripped": r.get("n_weight_norm_stripped", 0)})
            return r
        return quantize(tm, sc, bits, args.scheme)

    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            parts.append(quantize_any(sc, int(b)))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p.get("n_weight_norm_stripped", 0) for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k not in ("quantized_modules", "skipped_modules")} for p in parts},
        }
    elif args.quant != "none":
        quant_report = quantize_any(args.scope, int(args.quant[1]))
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} -> "
              f"{quant_report['n_modules_quantized']} modules, {quant_report['quant_params']/1e6:.1f}M params")
    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")
        torchao_report = apply_torchao(tm.base_lm, args.torchao, exclude=None)
    if args.compile != "none":
        compile_forward(tm.base_lm, "base_lm")

    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    sr = tm.sample_rate
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        torch.manual_seed(args.seed_base + i)
        with UttTimer() as t, torch.inference_mode():
            waveform = model.generate(text=row["text"], cfg_value=args.cfg_value, inference_timesteps=args.num_step,
                                      max_len=args.max_len, normalize=False, denoise=False, retry_badcase=False)
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, sr)
        utts.append({"id": row["id"], "text": row["text"], "lang": "en", "gen_s": round(t.dt, 3),
                     "audio_s": round(len(waveform) / sr, 3), "rtf": round(t.dt / max(len(waveform) / sr, 1e-9), 3)})
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "model": "voxcpm-0.5b", "model_id": MODEL_ID, "runner": "run_voxcpm", "lang": "en",
        "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": str(tm.config.dtype), "sample_rate": sr, "cfg_value": args.cfg_value,
        "num_step": args.num_step, "max_len": args.max_len, "retry_badcase": False, "prompt": None,
        "calib_method": args.calib_method, "calib_spec": args.calib_spec, "calib_n": args.calib_n if args.calib_method else None,
        "load_s": round(load_s, 2), "seed_base": args.seed_base, "component_params": n_all,
        "torchao_report": torchao_report, "compile": args.compile,
        "quant_report": {k: v for k, v in quant_report.items() if k not in ("quantized_modules", "skipped_modules")} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
