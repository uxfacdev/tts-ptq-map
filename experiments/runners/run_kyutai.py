"""Kyutai TTS 1.6B (kyutai/tts-1.6b-en_fr, CC-BY 4.0) runner via the `moshi` package: a delayed-streams transformer (main transformer + per-frame depth transformer) over Mimi codec tokens (32 codebooks a"""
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
from lib.calib_ptq import add_calib_args, calibrated_quantize, load_calib_texts  # noqa: E402
from lib.torchao_util import apply_torchao, compile_forward  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 88000
VOICE = "expresso/ex03-ex01_happy_001_channel1_334s.wav"
SCOPES = {
    "lm": [("lm", [r"^transformer"], None)],
    "depformer": [("lm", [r"^depformer"], None)],
    "heads": [("lm", [r"^linears", r"^text_linear"], None)],
    "nocodec": [("lm", None, None)],
    "nodepformer": [("lm", None, [r"^depformer"]), ("mimi", [r"^decoder", r"^quantizer"], None)],
    "codec": [("mimi", [r"^decoder", r"^quantizer"], None)],
    "all": [("lm", None, None), ("mimi", [r"^decoder", r"^quantizer"], None)],
}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


def quantize(lm, mimi, scope, bits, scheme) -> dict:
    subs = {}
    for root, inc, exc in SCOPES[scope]:
        subs[root] = apply_rtn(lm if root == "lm" else mimi, bits=bits, scheme=scheme, include=inc, exclude=exc)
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
    ap.add_argument("--no-cuda-graph", action="store_true",
                    help="run moshi without its CUDA graphs (forced whenever --torchao is set: graph capture fails on torchao tensors)")
    ap.add_argument("--torchao", default="none", choices=["none", "int8dyn", "int8wo", "int4wo", "bf16"],
                    help="real int8 nn.Linear kernels (torchao) on the LM; codec / vocoder untouched; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"],
                    help="torch.compile the LM forward in place (where the runner supports it)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--voice", default=VOICE)
    ap.add_argument("--cfg-coef", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=0.6)
    add_act_args(ap)
    add_calib_args(ap)
    args = ap.parse_args()


    no_graph = args.no_cuda_graph or args.torchao != "none" or args.calib_method is not None
    if no_graph:
        import os
        os.environ["NO_CUDA_GRAPH"] = "1"      # read by moshi.utils.compile at call time
        print("[moshi] CUDA graphs disabled")
    from moshi.models.loaders import CheckpointInfo
    from moshi.models.tts import DEFAULT_DSM_TTS_REPO, TTSModel

    t0 = time.time()
    info = CheckpointInfo.from_hf_repo(DEFAULT_DSM_TTS_REPO)
    tts = TTSModel.from_checkpoint_info(info, n_q=32, temp=args.temp, device=torch.device(args.device))
    voice_path = tts.get_voice_path(args.voice)
    cond = tts.make_condition_attributes([voice_path], cfg_coef=args.cfg_coef)
    load_s = time.time() - t0
    lm, mimi = tts.lm, tts.mimi
    sr = int(mimi.sample_rate)

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            if sc not in SCOPES:
                ap.error(f"unknown scope in --mixed-spec: {sc}")
            parts.append(quantize(lm, mimi, sc, int(b), args.scheme))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p["n_weight_norm_stripped"] for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k != "quantized_modules"} for p in parts},
        }
    elif args.quant != "none" and args.calib_method is not None:
        (root, inc, exc), = SCOPES[args.scope]   # one-root scopes only (depformer, lm, heads, codec)
        texts = load_calib_texts(args.calib_n)

        def gen_fn(text, i):
            entries = tts.prepare_script([text], padding_between=1)
            with torch.no_grad():
                tts.generate([entries], [cond])
        quant_report = calibrated_quantize(lm if root == "lm" else mimi, method=args.calib_method, bits=int(args.quant[1]),
                                           scheme=args.scheme, include=inc, exclude=exc, generate_fn=gen_fn,
                                           texts=texts, alpha=args.smooth_alpha)
        quant_report.update({"scope": args.scope, "n_weight_norm_stripped": quant_report.get("n_weight_norm_stripped", 0)})
    elif args.quant != "none":
        quant_report = quantize(lm, mimi, args.scope, int(args.quant[1]), args.scheme)
    if quant_report:
        print(f"[quant] {args.quant} {args.calib_method or 'rtn'} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params, weight-norm stripped on "
              f"{quant_report['n_weight_norm_stripped']}")

    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")

        torchao_report = apply_torchao(lm, args.torchao, exclude=(r"in_proj" if args.torchao == "int4wo" else None))
    if args.compile != "none":
        print("[compile] not applied: moshi drives the LM through its own step functions")
    act_report = apply_act_roots({"lm": lm, "mimi": (mimi, [r"^decoder", r"^quantizer"], None)}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        entries = tts.prepare_script([row["text"]], padding_between=1)
        torch.manual_seed(args.seed_base + i)
        with UttTimer() as t, torch.no_grad():
            result = tts.generate([entries], [cond])
            pcms = []
            with mimi.streaming(1):
                for frame in result.frames[tts.delay_steps:]:
                    if (frame == -1).any():
                        continue
                    pcm = mimi.decode(frame[:, 1:, :]).cpu().numpy()
                    pcms.append(np.clip(pcm[0, 0], -1, 1))
            waveform = np.concatenate(pcms, axis=-1) if pcms else np.zeros(sr // 10, dtype=np.float32)
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform.astype(np.float32), sr)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / sr, 3),
            "rtf": round(t.dt / max(len(waveform) / sr, 1e-9), 3),
            "n_frames": len(pcms),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": "kyutai-tts-1.6b-en_fr", "model_id": DEFAULT_DSM_TTS_REPO, "runner": "run_kyutai",
        "lang": "en", "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "sample_rate": sr, "voice": args.voice, "cfg_coef": args.cfg_coef,
        "temp": args.temp, "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "cuda_graph": not no_graph, "torchao_report": torchao_report, "compile": args.compile,
        "calib_method": args.calib_method, "calib_n": args.calib_n if args.calib_method else None,
        "quant_report": {k: v for k, v in quant_report.items() if k not in ("quantized_modules", "per_layer_loss")} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
