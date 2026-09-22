"""Dia 1.6B (Nari Labs, Apache-2.0) runner: an encoder-decoder transformer whose autoregressive decoder emits DAC 44 kHz codec tokens (9 codebooks), rendered by the DAC decoder - the second autoregressiv"""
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
from lib.torch_actq import add_act_args, apply_act_roots  # noqa: E402 (lane 8)  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 88000
MODEL_ID = "nari-labs/Dia-1.6B-0626"
PROMPT_TEXT = "Some call me nature, others call me mother nature."
SCOPES = {
    "encoder": [("model", [r"^encoder"], None)],
    "lm": [("model", [r"^decoder"], None)],
    "nocodec": [("model", None, None)],
    "nolm": [("model", None, [r"^decoder"]), ("dac", [r"^decoder", r"^quantizer"], None)],
    "codec": [("dac", [r"^decoder", r"^quantizer"], None)],
    "all": [("model", None, None), ("dac", [r"^decoder", r"^quantizer"], None)],
}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


def quantize(net, dac, scope: str, bits: int, scheme: str) -> dict:
    subs = {}
    for root, inc, exc in SCOPES[scope]:
        target = net if root == "model" else dac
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
    ap.add_argument("--mixed-spec", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--cfg-scale", type=float, default=3.0)
    ap.add_argument("--temperature", type=float, default=1.2)
    ap.add_argument("--max-tokens", type=int, default=1500, help="DAC frames at 86 Hz (1500 = ~17 s)")
    ap.add_argument("--compile", action="store_true", help="use_torch_compile for the decoder step")
    ap.add_argument("--ref-clip", default=None)
    ap.add_argument("--no-prompt", action="store_true", help="no audio prompt (voice sampled per seed)")
    add_act_args(ap)
    args = ap.parse_args()

    from dia.model import DEFAULT_SAMPLE_RATE, Dia

    t0 = time.time()
    model = Dia.from_pretrained(MODEL_ID, compute_dtype="float16", device=torch.device(args.device))
    net, dac = model.model, model.dac_model
    net.eval(); dac.eval()

    prompt = None
    ref_clip = args.ref_clip
    if not args.no_prompt:
        if ref_clip is None:
            from importlib.resources import files
            ref_clip = str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav"))
        ref_np, sr = sf.read(ref_clip, dtype="float32", always_2d=True)
        wav = torch.from_numpy(ref_np.T.copy()).mean(dim=0, keepdim=True)  # mono [1, T]
        if sr != DEFAULT_SAMPLE_RATE:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, DEFAULT_SAMPLE_RATE)
        with torch.no_grad():
            prompt = model._encode(wav.to(args.device))   # DAC frames, once, before quantization
    load_s = time.time() - t0

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            if sc not in SCOPES:
                ap.error(f"unknown scope in --mixed-spec: {sc}")
            parts.append(quantize(net, dac, sc, int(b), args.scheme))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p["n_weight_norm_stripped"] for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k != "quantized_modules"} for p in parts},
        }
    elif args.quant != "none":
        quant_report = quantize(net, dac, args.scope, int(args.quant[1]), args.scheme)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params, weight-norm stripped on "
              f"{quant_report['n_weight_norm_stripped']}")

    act_report = apply_act_roots({"model": net, "dac": (dac, [r"^decoder", r"^quantizer"], None)}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        torch.manual_seed(args.seed_base + i)
        text = (f"[S1] {PROMPT_TEXT} [S1] {row['text']}" if prompt is not None else f"[S1] {row['text']}")
        with UttTimer() as t, torch.no_grad():
            audio = model.generate(text, audio_prompt=prompt, max_tokens=args.max_tokens,
                                   cfg_scale=args.cfg_scale, temperature=args.temperature,
                                   top_p=0.95, use_torch_compile=args.compile, verbose=False)
        waveform = np.asarray(audio, dtype=np.float32).squeeze()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, DEFAULT_SAMPLE_RATE)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / DEFAULT_SAMPLE_RATE, 3),
            "rtf": round(t.dt / max(len(waveform) / DEFAULT_SAMPLE_RATE, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": "dia-1.6b-0626", "model_id": MODEL_ID, "runner": "run_dia",
        "lang": "en", "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": "float16", "sample_rate": DEFAULT_SAMPLE_RATE,
        "cfg_scale": args.cfg_scale, "temperature": args.temperature, "max_tokens": args.max_tokens,
        "audio_prompt": ref_clip, "prompt_text": PROMPT_TEXT if prompt is not None else None,
        "compile": args.compile, "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "quant_report": {k: v for k, v in quant_report.items() if k != "quantized_modules"} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
