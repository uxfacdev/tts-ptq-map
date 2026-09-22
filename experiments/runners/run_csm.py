"""Sesame CSM-1B (Apache-2.0, gated HF repo) runner via transformers' native CsmForConditionalGeneration: a Llama-3.2-1B backbone predicts the first Mimi codebook, a small depth decoder predicts the rema"""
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
MODEL_ID = "sesame/csm-1b"
CODEC = [r"^codec_model\.(decoder|decoder_transformer|upsample|quantizer)(\.|$)"]   # Mimi synthesis path
SCOPES = {
    "all": (None, [r"^codec_model\.(encoder|encoder_transformer|downsample)(\.|$)"]),   # analysis path is synthesis-inert
    "lm": ([r"^backbone_model"], None),
    "depth": ([r"^depth_decoder"], None),
    "codec": (CODEC, None),
    "nocodec": (None, [r"^codec_model"]),
}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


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
                    help="real int8 nn.Linear kernels (torchao) on the LM; codec / vocoder untouched; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"],
                    help="torch.compile the LM forward in place (where the runner supports it)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--resume", action="store_true",
                    help="skip utterances already in <outdir>/utts_partial.jsonl (relaunch after a CUDA assert)")
    add_act_args(ap)
    args = ap.parse_args()

    from transformers import AutoProcessor, CsmForConditionalGeneration

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = CsmForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(args.device).eval()
    load_s = time.time() - t0
    sr = int(model.config.codec_config.sampling_rate) if hasattr(model.config, "codec_config") else 24000

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            inc, exc = SCOPES[sc]
            r = apply_rtn(model, bits=int(b), scheme=args.scheme, include=inc, exclude=exc)
            r["scope"] = sc; parts.append(r)
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p.get("n_weight_norm_stripped", 0) for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: _slim(p) for p in parts},
        }
    elif args.quant != "none":
        inc, exc = SCOPES[args.scope]
        quant_report = apply_rtn(model, bits=int(args.quant[1]), scheme=args.scheme, include=inc, exclude=exc)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params, weight-norm stripped on "
              f"{quant_report.get('n_weight_norm_stripped', 0)}")

    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")
        torchao_report = apply_torchao(model, args.torchao, exclude='^codec_model')
    if args.compile != "none":
        compile_forward(model.backbone_model, "backbone"); compile_forward(model.depth_decoder, "depth_decoder")
    act_report = apply_act_roots({"model": (model, None, [r"^codec_model\.(encoder|encoder_transformer|downsample)(\.|$)"])}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    n_peak_scaled = 0
    partial = outdir / "utts_partial.jsonl"
    done_ids = {}
    if args.resume and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line); done_ids[rec["id"]] = rec
        print(f"[resume] {len(done_ids)} utterances already generated")
        n_peak_scaled = sum(1 for r in done_ids.values() if r.get("peak_scaled"))
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        if row["id"] in done_ids:
            utts.append(done_ids[row["id"]]); continue
        conversation = [{"role": "0", "content": [{"type": "text", "text": row["text"]}]}]
        inputs = processor.apply_chat_template(conversation, tokenize=True, return_dict=True).to(args.device)
        torch.manual_seed(args.seed_base + i)
        gen_error = None
        with UttTimer() as t, torch.no_grad():
            try:
                audio = model.generate(**inputs, output_audio=True, max_new_tokens=args.max_new_tokens)
            except Exception as e:  # noqa: BLE001 - a collapsed model can emit codes the codec cannot decode
                gen_error = f"{type(e).__name__}: {str(e)[:120]}"
                audio = torch.zeros(1, int(0.5 * sr))
                print(f"  [gen_error] {row['id']}: {gen_error} -> 0.5 s silence")
        wav = audio[0] if isinstance(audio, (list, tuple)) else audio
        waveform = wav.detach().float().cpu().numpy().squeeze()
        peak = float(np.abs(waveform).max()) if waveform.size else 0.0
        if peak > 0.95:                      # sampled voices can exceed full scale; keep PCM16 unclipped
            waveform = waveform * (0.95 / peak); n_peak_scaled += 1
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, sr)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / sr, 3),
            "rtf": round(t.dt / max(len(waveform) / sr, 1e-9), 3),
            "gen_error": gen_error, "peak_scaled": peak > 0.95,
        })
        with partial.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(utts[-1], ensure_ascii=False) + "\n")
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": "csm-1b", "model_id": MODEL_ID, "runner": "run_csm",
        "lang": "en", "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": "bfloat16", "sample_rate": sr,
        "max_new_tokens": args.max_new_tokens, "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "n_peak_scaled": n_peak_scaled, "peak_scale_target": 0.95,
        "torchao_report": torchao_report, "compile": args.compile,
        "quant_report": _slim(quant_report) if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
