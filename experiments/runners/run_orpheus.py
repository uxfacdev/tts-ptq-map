"""Orpheus 3B (canopylabs/orpheus-3b-0.1-ft, Apache-2.0) runner: a Llama-3.2-3B fine-tune that emits SNAC 24 kHz codec tokens (7 per frame, three hierarchical codebooks), rendered by the SNAC decoder - a"""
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
MODEL_ID = "canopylabs/orpheus-3b-0.1-ft"
SNAC_ID = "hubertsiuzdak/snac_24khz"
SR = 24000
START, END_TOKENS = 128259, [128009, 128260, 128261, 128257]
AUDIO_START, AUDIO_EOS, AUDIO_BASE = 128257, 128258, 128266
SCOPES = {
    "lm": [("lm", [r"^model\."], None)],
    "lm_head": [("lm", [r"^lm_head"], None)],
    "nocodec": [("lm", None, None)],
    "codec": [("snac", [r"^decoder", r"^quantizer"], None)],
    "all": [("lm", None, None), ("snac", [r"^decoder", r"^quantizer"], None)],
}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


def quantize(lm, snac, scope: str, bits: int, scheme: str) -> dict:
    subs = {}
    for root, inc, exc in SCOPES[scope]:
        target = lm if root == "lm" else snac
        subs[root] = apply_rtn(target, bits=bits, scheme=scheme, include=inc, exclude=exc)
    return {
        "scope": scope, "bits": bits, "scheme": scheme,
        "n_modules_quantized": sum(r["n_modules_quantized"] for r in subs.values()),
        "quant_params": sum(r["quant_params"] for r in subs.values()),
        "n_weight_norm_stripped": sum(r.get("n_weight_norm_stripped", 0) for r in subs.values()),
        "quantized_modules": [f"{root}:{m}" for root, r in subs.items() for m in r["quantized_modules"]],
        "per_root": {k: _slim(r) for k, r in subs.items()},
    }


def tokens_to_codes(ids: list[int]) -> tuple[list[int], list[int], list[int]] | None:
    """Audio token ids (after the last AUDIO_START, before AUDIO_EOS) -> SNAC layers."""
    if AUDIO_START in ids:
        ids = ids[len(ids) - 1 - ids[::-1].index(AUDIO_START) + 1:]
    if AUDIO_EOS in ids:
        ids = ids[:ids.index(AUDIO_EOS)]
    n = len(ids) - len(ids) % 7
    if n < 7:
        return None
    codes = [ids[i] - AUDIO_BASE - (i % 7) * 4096 for i in range(n)]
    if min(codes) < 0 or max(codes) > 4096:
        codes = [min(max(c, 0), 4095) for c in codes]
    l0, l1, l2 = [], [], []
    for f in range(0, n, 7):
        fr = codes[f:f + 7]
        l0.append(fr[0]); l1 += [fr[1], fr[4]]; l2 += [fr[2], fr[3], fr[5], fr[6]]
    return l0, l1, l2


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
                    help="real int8 / int4 nn.Linear kernels (torchao) on the LM; codec / vocoder untouched; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"],
                    help="torch.compile the LM forward in place (where the runner supports it)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--voice", default="tara")
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    add_act_args(ap)
    args = ap.parse_args()

    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    lm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(args.device).eval()
    snac = SNAC.from_pretrained(SNAC_ID).eval().to(args.device)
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
            parts.append(quantize(lm, snac, sc, int(b), args.scheme))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p["n_weight_norm_stripped"] for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k != "quantized_modules"} for p in parts},
        }
    elif args.quant != "none":
        quant_report = quantize(lm, snac, args.scope, int(args.quant[1]), args.scheme)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params, weight-norm stripped on "
              f"{quant_report['n_weight_norm_stripped']}")

    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")
        torchao_report = apply_torchao(lm, args.torchao, exclude=None)
    if args.compile != "none":
        compile_forward(lm, "llama")
    act_report = apply_act_roots({"lm": lm, "snac": (snac, [r"^decoder", r"^quantizer"], None)}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        text_ids = tok(f"{args.voice}: {row['text']}", return_tensors="pt").input_ids[0].tolist()
        ids = torch.tensor([[START] + text_ids + END_TOKENS], device=args.device)
        torch.manual_seed(args.seed_base + i)
        with UttTimer() as t, torch.no_grad():
            out = lm.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens,
                              do_sample=True, temperature=args.temperature, top_p=args.top_p,
                              repetition_penalty=args.repetition_penalty, eos_token_id=AUDIO_EOS,
                              pad_token_id=tok.pad_token_id or AUDIO_EOS)
            gen = out[0, ids.shape[1]:].tolist()
            layers = tokens_to_codes(gen)
            if layers is None:
                waveform = np.zeros(SR // 10, dtype=np.float32)
                n_codes = 0
            else:
                codes = [torch.tensor(l, device=args.device).unsqueeze(0) for l in layers]
                waveform = snac.decode(codes).squeeze().float().cpu().numpy()
                n_codes = len(layers[0])
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, SR)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / SR, 3),
            "rtf": round(t.dt / max(len(waveform) / SR, 1e-9), 3),
            "n_frames": n_codes, "n_tokens": len(gen),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']}, {len(gen)} tokens)")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": "orpheus-3b-0.1-ft", "model_id": MODEL_ID, "codec": SNAC_ID, "runner": "run_orpheus",
        "lang": "en", "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": "bfloat16", "sample_rate": SR, "voice": args.voice,
        "temperature": args.temperature, "top_p": args.top_p, "repetition_penalty": args.repetition_penalty,
        "max_new_tokens": args.max_new_tokens, "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "torchao_report": torchao_report, "compile": args.compile,
        "quant_report": {k: v for k, v in quant_report.items() if k != "quantized_modules"} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
