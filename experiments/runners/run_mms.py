"""MMS-TTS runner (Meta Massively Multilingual Speech TTS = one VITS model per language, via transformers' VitsModel)."""
from __future__ import annotations

import argparse
import json
import re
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
MODEL_IDS = {"en": "facebook/mms-tts-eng", "ko": "facebook/mms-tts-kor"}
TRAIN_ONLY = [r"^posterior_encoder"]
SCOPES = {
    "all": (None, None),
    "text_encoder": ([r"^text_encoder"], None),
    "flow": ([r"^flow"], None),
    "duration": ([r"^duration_predictor"], None),
    "decoder": ([r"^decoder"], None),
    "nodecoder": (None, [r"^decoder"]),
}


def _slim(report: dict) -> dict:
    return {k: v for k, v in report.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", default="en", choices=sorted(MODEL_IDS))
    ap.add_argument("--quant", default="none", choices=["none", "w8", "w6", "w4", "mixed"])
    ap.add_argument("--scheme", default="per_channel",
                    help="per_channel | per_tensor | group:128 etc.")
    ap.add_argument("--scope", default="all", choices=list(SCOPES))
    ap.add_argument("--mixed-spec", default=None,
                    help="--quant mixed: decoder=<bits>,rest=<bits>, e.g. decoder=8,rest=4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    add_act_args(ap)
    args = ap.parse_args()

    from transformers import VitsModel, VitsTokenizer

    model_id = MODEL_IDS[args.lang]
    t0 = time.time()
    tok = VitsTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).to(args.device).eval()
    load_s = time.time() - t0
    sr = int(model.config.sampling_rate)

    romanize = None
    if args.lang == "ko" or getattr(tok, "is_uroman", False):
        import uroman
        ur = uroman.Uroman()
        lcode = "kor" if args.lang == "ko" else None
        romanize = lambda s: ur.romanize_string(s, lcode=lcode)  # noqa: E731
    spell_digits = None
    if args.lang == "en":
        try:
            from num2words import num2words
            spell_digits = lambda s: re.sub(  # noqa: E731
                r"\d+(?:[.,]\d+)?",
                lambda m: num2words(float(m.group(0).replace(",", "")))
                if "." in m.group(0) else num2words(int(m.group(0).replace(",", ""))),
                s)
        except ImportError:
            spell_digits = None

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec decoder=<bits>,rest=<bits>")
        spec = dict(kv.split("=") for kv in args.mixed_spec.split(","))
        subs = {
            "decoder": apply_rtn(model, bits=int(spec["decoder"]), scheme=args.scheme,
                                 include=[r"^decoder"]),
            "rest": apply_rtn(model, bits=int(spec["rest"]), scheme=args.scheme,
                              exclude=[r"^decoder"] + TRAIN_ONLY),
        }
        quant_report = {
            "mode": "mixed", "spec": spec, "scheme": args.scheme,
            "n_modules_quantized": sum(r["n_modules_quantized"] for r in subs.values()),
            "quant_params": sum(r["quant_params"] for r in subs.values()),
            "total_quantizable_params": max(r["total_quantizable_params"] for r in subs.values()),
            "n_weight_norm_stripped": sum(r.get("n_weight_norm_stripped", 0) for r in subs.values()),
            "quantized_modules": [m for r in subs.values() for m in r["quantized_modules"]],
            "per_scope": {k: _slim(r) for k, r in subs.items()},
        }
        quant_report["quant_fraction"] = round(
            quant_report["quant_params"] / max(quant_report["total_quantizable_params"], 1), 4)
    elif args.quant != "none":
        inc, exc = SCOPES[args.scope]
        quant_report = apply_rtn(model, bits=int(args.quant[1]), scheme=args.scheme,
                                 include=inc, exclude=(exc or []) + TRAIN_ONLY)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params "
              f"({quant_report.get('quant_fraction', 0)*100:.1f}% of quantizable), "
              f"weight-norm stripped on {quant_report.get('n_weight_norm_stripped', 0)}")

    act_report = apply_act_roots({"model": model}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        text = row["text"]
        if spell_digits:
            text = spell_digits(text)
        if romanize:
            text = romanize(text)
        inputs = tok(text, return_tensors="pt").to(args.device)
        torch.manual_seed(args.seed_base + i)
        with UttTimer() as t, torch.no_grad():
            waveform = model(**inputs).waveform[0].float().cpu().numpy()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, sr)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": args.lang,
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / sr, 3),
            "rtf": round(t.dt / max(len(waveform) / sr, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": f"mms-tts-{args.lang}", "model_id": model_id, "runner": "run_mms",
        "lang": args.lang, "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": "float32", "sample_rate": sr,
        "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "romanized": bool(romanize), "digits_spelled": bool(spell_digits),
        "quant_report": _slim(quant_report) if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
