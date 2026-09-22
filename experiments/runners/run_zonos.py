"""Zonos v0.1 (transformer, 1.6B, Apache-2.0) runner: an autoregressive LM over DAC codec tokens (descript/dac_44khz, 9 codebooks) with the DAC decoder rendering the waveform - the LM-over-codec-tokens c"""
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
from lib.rtn import apply_rtn
from lib.torch_actq import add_act_args, apply_act_roots  # noqa: E402
from lib.torchao_util import apply_torchao, compile_forward  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 88000
MODEL_ID = "Zyphra/Zonos-v0.1-transformer"
REF_CLIP = None  # resolved at runtime from the f5_tts package
# scope -> (root, include, exclude); root "model" or "dac"
SCOPES = {
    "lm": [("model", [r"^backbone"], None)],
    "heads": [("model", [r"^heads"], None)],
    "cond": [("model", [r"^prefix_conditioner"], None)],
    "nocodec": [("model", None, [r"^spk_clone_model"])],
    "nolm": [("model", None, [r"^backbone", r"^spk_clone_model"]), ("dac", [r"^decoder", r"^quantizer"], None)],
    "codec": [("dac", [r"^decoder", r"^quantizer"], None)],
    "all": [("model", None, [r"^spk_clone_model"]), ("dac", [r"^decoder", r"^quantizer"], None)],
}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


def quantize(model, dac, scope: str, bits: int, scheme: str) -> dict:
    subs = {}
    for root, inc, exc in SCOPES[scope]:
        target = model if root == "model" else dac
        subs[root] = apply_rtn(target, bits=bits, scheme=scheme, include=inc, exclude=exc)
    return {
        "scope": scope, "bits": bits, "scheme": scheme,
        "n_modules_quantized": sum(r["n_modules_quantized"] for r in subs.values()),
        "quant_params": sum(r["quant_params"] for r in subs.values()),
        "n_weight_norm_stripped": sum(r.get("n_weight_norm_stripped", 0) for r in subs.values()),
        "quantized_modules": [f"{root}:{m}" for root, r in subs.items() for m in r["quantized_modules"]],
        "per_root": {k: _slim(r) for k, r in subs.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", default="en", choices=["en"])
    ap.add_argument("--quant", default="none", choices=["none", "w8", "w6", "w4", "mixed"])
    ap.add_argument("--scheme", default="per_channel")
    ap.add_argument("--scope", default="all", choices=list(SCOPES))
    ap.add_argument("--mixed-spec", default=None, help="--quant mixed: e.g. nocodec=4,codec=8")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--torchao", default="none", choices=["none", "int8dyn", "int8wo", "int4wo", "bf16"],
                    help="real int8 nn.Linear kernels (torchao) on the LM; codec / vocoder untouched; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"],
                    help="torch.compile the LM forward in place (where the runner supports it)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--ref-clip", default=REF_CLIP,
                    help="reference WAV for the speaker embedding (default: f5_tts basic_ref_en.wav)")
    add_act_args(ap)
    args = ap.parse_args()

    from zonos.conditioning import make_cond_dict
    from zonos.model import Zonos

    ref_clip = args.ref_clip
    if ref_clip is None:
        from importlib.resources import files
        ref_clip = str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav"))
    t0 = time.time()
    model = Zonos.from_pretrained(MODEL_ID, device=args.device)
    model.requires_grad_(False).eval()
    ref_np, sr = sf.read(ref_clip, dtype="float32", always_2d=True)      # [T, C]
    wav = torch.from_numpy(ref_np.T.copy())                               # [C, T]
    from zonos.speaker_cloning import SpeakerEmbeddingLDA
    model.spk_clone_model = SpeakerEmbeddingLDA(device="cpu")
    speaker = model.make_speaker_embedding(wav, sr)   # before quantization, once
    load_s = time.time() - t0
    dac = model.autoencoder.dac
    out_sr = int(model.autoencoder.sampling_rate)

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            if sc not in SCOPES:
                ap.error(f"unknown scope in --mixed-spec: {sc}")
            parts.append(quantize(model, dac, sc, int(b), args.scheme))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p["n_weight_norm_stripped"] for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k != "quantized_modules"} for p in parts},
        }
    elif args.quant != "none":
        quant_report = quantize(model, dac, args.scope, int(args.quant[1]), args.scheme)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params, weight-norm stripped on "
              f"{quant_report['n_weight_norm_stripped']}")

    max_new_tokens = int(86 * args.max_seconds)
    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")
        torchao_report = apply_torchao(model, args.torchao, exclude='^autoencoder')
    if args.compile != "none":
        print("[compile] not applied: Zonos compiles its own decode step")
    act_report = apply_act_roots({"model": (model, None, [r"^spk_clone_model"]), "dac": (dac, [r"^decoder", r"^quantizer"], None)}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        torch.manual_seed(args.seed_base + i)
        cond = model.prepare_conditioning(make_cond_dict(text=row["text"], speaker=speaker,
                                                         language="en-us"))
        with UttTimer() as t, torch.no_grad():
            codes = model.generate(cond, max_new_tokens=max_new_tokens, cfg_scale=args.cfg_scale,
                                   progress_bar=False)
            waveform = model.autoencoder.decode(codes)[0, 0].float().cpu().numpy()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, out_sr)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / out_sr, 3),
            "rtf": round(t.dt / max(len(waveform) / out_sr, 1e-9), 3),
            "n_codes": int(codes.shape[-1]),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": "zonos-v0.1-transformer", "model_id": MODEL_ID, "runner": "run_zonos",
        "lang": "en", "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": "bfloat16/fp32 (Zonos default)", "sample_rate": out_sr,
        "cfg_scale": args.cfg_scale, "max_new_tokens": max_new_tokens,
        "ref_clip": ref_clip, "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "torchao_report": torchao_report, "compile": args.compile,
        "quant_report": {k: v for k, v in quant_report.items() if k != "quantized_modules"} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
