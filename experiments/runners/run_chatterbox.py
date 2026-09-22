"""Chatterbox (ResembleAI/chatterbox, MIT; chatterbox-tts 0.1.7) runner for the blind test of the staged procedure."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.rtn import apply_rtn  # noqa: E402
from lib.torchao_util import apply_torchao, compile_forward  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 99000
SR = 24000
SCOPES = {
    "lm": [r"^t3\.tfmr"],
    "lm_heads": [r"^t3\.(speech_head|text_head|cond_enc)"],
    "t3": [r"^t3\."],
    "flow": [r"^s3gen\.flow"],
    "vocoder": [r"^s3gen\.mel2wav"],
    "s3gen": [r"^s3gen\.(flow|mel2wav)"],
    "all": [r"^t3\.", r"^s3gen\.(flow|mel2wav)"],
}


def as_root(model) -> torch.nn.Module:
    """ChatterboxTTS is a plain object; expose its networks under one nn.Module so the scope regexes (t3.*, s3gen.*) apply."""
    root = torch.nn.Module()
    root.t3, root.s3gen = model.t3, model.s3gen
    return root


def quantize(model, scope: str, bits: int, scheme: str) -> dict:
    r = apply_rtn(as_root(model), bits=bits, scheme=scheme, include=SCOPES[scope], exclude=None)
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
                    help="real kernels (torchao) on the T3 backbone only; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--cfg-weight", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=1000)
    args = ap.parse_args()

    from chatterbox.tts import ChatterboxTTS, T3Cond, drop_invalid_tokens, punc_norm

    t0 = time.time()
    model = ChatterboxTTS.from_pretrained(device=args.device)
    load_s = time.time() - t0
    n_all = {n: sum(p.numel() for p in m.parameters()) for n, m in
             [("t3", model.t3), ("s3gen.flow", model.s3gen.flow), ("s3gen.mel2wav", model.s3gen.mel2wav)]}

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            parts.append(quantize(model, sc, int(b), args.scheme))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p.get("n_weight_norm_stripped", 0) for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k not in ("quantized_modules", "skipped_modules")} for p in parts},
        }
    elif args.quant != "none":
        quant_report = quantize(model, args.scope, int(args.quant[1]), args.scheme)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} -> "
              f"{quant_report['n_modules_quantized']} modules, {quant_report['quant_params']/1e6:.1f}M params")
    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")
        torchao_report = apply_torchao(model.t3.tfmr, args.torchao, exclude=None)
    if args.compile != "none":
        compile_forward(model.t3.tfmr, "t3.tfmr")

    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    sot, eot = model.t3.hp.start_text_token, model.t3.hp.stop_text_token
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        text = punc_norm(row["text"])
        text_tokens = model.tokenizer.text_to_tokens(text).to(args.device)
        if args.cfg_weight > 0.0:
            text_tokens = torch.cat([text_tokens, text_tokens], dim=0)
        text_tokens = F.pad(F.pad(text_tokens, (1, 0), value=sot), (0, 1), value=eot)
        torch.manual_seed(args.seed_base + i)
        with UttTimer() as t, torch.inference_mode():
            speech_tokens = model.t3.inference(t3_cond=model.conds.t3, text_tokens=text_tokens,
                                               max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                               cfg_weight=args.cfg_weight, repetition_penalty=1.2, min_p=0.05, top_p=1.0)
            speech_tokens = drop_invalid_tokens(speech_tokens[0])
            speech_tokens = speech_tokens[speech_tokens < 6561].to(args.device)
            wav, _ = model.s3gen.inference(speech_tokens=speech_tokens, ref_dict=model.conds.gen)
            waveform = wav.squeeze(0).float().cpu().numpy()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, SR)
        utts.append({"id": row["id"], "text": row["text"], "lang": "en", "gen_s": round(t.dt, 3),
                     "audio_s": round(len(waveform) / SR, 3), "rtf": round(t.dt / max(len(waveform) / SR, 1e-9), 3),
                     "n_tokens": int(speech_tokens.numel())})
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']}, {utts[-1]['n_tokens']} tokens)")

    write_run_meta(outdir, {
        "model": "chatterbox", "model_id": "ResembleAI/chatterbox", "runner": "run_chatterbox", "lang": "en",
        "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": "float32", "sample_rate": SR, "temperature": args.temperature,
        "cfg_weight": args.cfg_weight, "max_new_tokens": args.max_new_tokens, "load_s": round(load_s, 2),
        "seed_base": args.seed_base, "component_params": n_all, "watermark": False,
        "torchao_report": torchao_report, "compile": args.compile,
        "quant_report": {k: v for k, v in quant_report.items() if k not in ("quantized_modules", "skipped_modules")} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
