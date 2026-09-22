"""Kokoro-82M runner (feedforward reference model; English only)."""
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
from lib.torch_actq import apply_act_fakequant  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SAMPLE_RATE = 24000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--quant", default="none",
                    choices=["none", "w8", "w6", "w4", "dyn8"])
    ap.add_argument("--scheme", default="per_channel")
    ap.add_argument("--scope", default="all",
                    choices=["all", "nodecoder", "decoder", "predictor", "text"],
                    help="dyn8: all | nodecoder (keeps the 53M conv decoder fp32). "
                         "RTN (w8/w6/w4): all | decoder (ISTFTNet generator only) | "
                         "nodecoder (everything but the decoder) | predictor "
                         "(prosody predictor: F0/N convs, LSTMs, duration) | text "
                         "(bert + bert_encoder + text_encoder)")
    ap.add_argument("--act-scheme", default="none",
                    choices=["none", "per_tensor", "per_channel", "per_token"],
                    help="simulated dynamic activation quantization (lib/torch_actq) on "
                         "top of whatever --quant did to the weights: none | per_tensor "
                         "(= torch dynamic / ORT dyn8 scaling) | per_channel | per_token. "
                         "--quant none + --act-scheme X is A8 alone; --quant w8 + X is W8A8; "
                         "--quant w4 --scheme group:128 + X is W4A8.")
    ap.add_argument("--act-bits", type=int, default=8)
    ap.add_argument("--act-scope", default=None, choices=["all", "nodecoder", "decoder", "predictor", "text"],
                    help="which modules get activation fake-quant (default: same as --scope)")
    ap.add_argument("--device", default="cpu", help="cpu is the deployment story for 82M")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from kokoro import KPipeline

    t0 = time.time()
    pipe = KPipeline(lang_code="a", device=args.device)  # 'a' = American English
    load_s = time.time() - t0

    rtn_scopes = {
        "all": (None, None),
        "decoder": ([r"^decoder"], None),
        "nodecoder": (None, [r"^decoder"]),
        "predictor": ([r"^predictor"], None),
        "text": ([r"^bert", r"^bert_encoder", r"^text_encoder"], None),
    }
    if args.act_scheme != "none" and args.quant == "dyn8":
        ap.error("--act-scheme is a simulation; it does not compose with the real dyn8 path")
    quant_report = None
    if args.quant == "dyn8":
        import collections

        import torch.ao.quantization as taq
        import torch.nn as nn

        torch.backends.quantized.engine = "qnnpack"
        qmodel = pipe.model
        if args.scope == "nodecoder":
            dec = qmodel.decoder
            qmodel.decoder = nn.Module()      # hide from the converter
            taq.quantize_dynamic(qmodel, {nn.Linear, nn.LSTM},
                                 dtype=torch.qint8, inplace=True)
            qmodel.decoder = dec              # fp32 decoder, quantized rest
        else:
            taq.quantize_dynamic(qmodel, {nn.Linear, nn.LSTM},
                                 dtype=torch.qint8, inplace=True)
        for m in qmodel.modules():
            if (m.__class__.__name__ == "LSTM"
                    and "quantized" in m.__class__.__module__):
                m.flatten_parameters = lambda: None
        def bucket():
            q, fp = collections.Counter(), collections.Counter()
            for m in qmodel.modules():
                name = type(m).__name__
                if name not in ("Linear", "LSTM", "Conv1d", "ConvTranspose1d"):
                    continue
                (q if "quantized" in type(m).__module__ else fp)[name] += 1
            return dict(q), dict(fp)

        qcount, fp_left = bucket()
        quant_report = {
            "mode": "torch_dynamic_int8", "scope": args.scope,
            "quantized_modules": qcount, "fp_modules_remaining": fp_left,
            "note": "torch dynamic quant covers Linear/LSTM only; convs stay "
                    "fp32 by construction (coverage limit, not a choice)",
        }
        print(f"[quant] dyn8 scope={args.scope} -> {qcount}, fp left {fp_left}")
    elif args.quant != "none":
        bits = int(args.quant[1])
        inc, exc = rtn_scopes[args.scope]
        quant_report = apply_rtn(pipe.model, bits=bits, scheme=args.scheme,
                                 include=inc, exclude=exc)
        print(f"[quant] weight-norm stripped on "
              f"{quant_report.get('n_weight_norm_stripped', 0)} modules")
        print(f"[quant] {args.quant} -> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params")

    act_report = None
    act_scope = args.act_scope or args.scope
    if args.act_scheme != "none":
        inc, exc = rtn_scopes[act_scope]
        act_report = apply_act_fakequant(pipe.model, bits=args.act_bits,
                                         scheme=args.act_scheme, include=inc, exclude=exc)
        print(f"[actq] a{args.act_bits} {args.act_scheme} scope={act_scope} -> "
              f"{act_report['n_sites']} sites {act_report['sites_by_type']}, "
              f"{act_report['lstm_modules_not_hooked']} LSTMs not hooked")

    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        with UttTimer() as t:
            chunks = [audio for _gs, _ps, audio in pipe(row["text"], voice=args.voice)]
        waveform = np.concatenate(
            [c.detach().cpu().numpy() if torch.is_tensor(c) else np.asarray(c) for c in chunks]
        ).squeeze()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, SAMPLE_RATE)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / SAMPLE_RATE, 3),
            "rtf": round(t.dt / max(len(waveform) / SAMPLE_RATE, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    actq = args.act_scheme != "none"
    write_run_meta(outdir, {
        "model": "kokoro-82m", "runner": "run_kokoro", "lang": "en",
        "voice": args.voice,
        # Supertonic's a8sim convention: quant=a8sim, scheme=act:<s>[+w<b>:<scheme>]
        "quant": "a8sim" if actq else args.quant,
        "scheme": ((f"act:{args.act_scheme}"
                    + ("" if args.quant == "none" else f"+{args.quant}:{args.scheme}"))
                   if actq else None if args.quant in ("none", "dyn8") else args.scheme),
        "scope": (act_scope if actq and args.quant == "none"
                  else args.scope if args.quant != "none" else None),
        "act_scheme": args.act_scheme if actq else None,
        "act_bits": args.act_bits if actq else None,
        "act_scope": act_scope if actq else None,
        "act_weights": (args.quant if actq else None),
        "act_weight_scope": (args.scope if actq and args.quant != "none" else None),
        "device": args.device, "sample_rate": SAMPLE_RATE,
        "load_s": round(load_s, 2),
    }, utts)
    if quant_report is not None:
        slim = {k: v for k, v in quant_report.items()
                if k not in ("skipped_modules",)} if args.quant == "dyn8" else {
            k: v for k, v in quant_report.items()
            if k not in ("quantized_modules", "skipped_modules")}
        with open(outdir / "quant_report.json", "w") as f:
            json.dump(slim, f, indent=1)
    if act_report is not None:
        slim = {k: v for k, v in act_report.items() if k not in ("_handles", "skipped_modules")}
        with open(outdir / "actq_report.json", "w") as f:
            json.dump(slim, f, indent=1)


if __name__ == "__main__":
    main()
