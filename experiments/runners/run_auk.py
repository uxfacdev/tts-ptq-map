"""AuK 1.5B runner: a third blind test of the staged procedure, on a class the map does not cover."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.rtn import apply_rtn  # noqa: E402
from lib.torchao_util import apply_torchao, compile_forward  # noqa: E402
from lib.calib_ptq import add_calib_args, calibrated_quantize, load_calib_texts  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 66000
AUK_ROOT = Path(os.environ.get("AUK_ROOT", "/work/third_party/AuK"))
CKPT = {"base": AUK_ROOT / "ckpts/AuK/auk_base.safetensors",
        "flash": AUK_ROOT / "ckpts/AuK-Flash/auk_flash.safetensors"}
QWEN = AUK_ROOT / "ckpts/Qwen2.5-Omni-3B"
REF_WAV = AUK_ROOT / "assets/demo-input-audio/zero-shot-tts/ref.wav"
REF_TEXT = ("As he sat in his bench gazing calmly at the rector's shrewd, harsh face, his mind wound itself in and "
            "out of the curious questions proposed to it.")   # Joyce, A Portrait of the Artist as a Young Man
INSTRUCT_VOICE = ("A calm adult male narrator with a clear, neutral American accent, medium pitch, "
                  "steady pace and a warm, natural tone, reading a news sentence.")
LM_HEAD = r"^model\.text_encoder\..*lm_head"

SCOPES = {
    "encoder": [r"^model\.text_encoder\."],
    "enc_lm": [r"^model\.text_encoder\.(?!.*audio_tower)"],
    "enc_audio": [r"^model\.text_encoder\..*audio_tower"],
    "dit": [r"^model\.transformer\."],
    "dit_double": [r"^model\.transformer\.transformer_blocks\."],
    "dit_single": [r"^model\.transformer\.single_transformer_blocks\."],
    "attn": [r"^model\.transformer\..*\.attn\."],
    "ffn": [r"^model\.transformer\..*\.ff(_c|_x)?\."],
    "dit_io": [r"^model\.transformer\.(txt_proj|audio_embed|time_embed|proj_out|norm_out)"],
    "vae": [r"^vae\."],
    "vae_dec": [r"^vae\.(conv_pre|ups|resblocks|conv_post|activation_post)"],
    "vae_enc": [r"^vae\.(audio_encoder|flow)"],
}
SCOPES["all"] = SCOPES["encoder"] + SCOPES["dit"] + SCOPES["vae"]
COMPONENTS = {"encoder": "model.text_encoder", "dit": "model.transformer", "vae": "vae"}


class AukRoot(nn.Module):
    """One module tree over the two roots AukInfer keeps apart, so scopes are plain regexes."""

    def __init__(self, engine):
        super().__init__()
        self.model = engine.model
        self.vae = engine.vae_model


def _shim_torchaudio() -> None:
    """torchaudio 2.13 dropped its I/O front end (info/load/save); AuK uses all three."""
    import types
    import torchaudio

    def _info(path):
        i = sf.info(str(path))
        return types.SimpleNamespace(num_frames=i.frames, sample_rate=i.samplerate, num_channels=i.channels)

    def _load(path, *a, **k):
        d, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(d.T.copy()), sr

    def _save(path, wav, sr, *a, **k):
        sf.write(str(path), wav.detach().cpu().numpy().T, sr)
    torchaudio.info, torchaudio.load, torchaudio.save = _info, _load, _save


def n_params(m: nn.Module, exclude_lm_head: bool = True) -> int:
    return sum(p.numel() for n, p in m.named_parameters() if not (exclude_lm_head and "lm_head" in n))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", default="en", choices=["en", "ko"])
    ap.add_argument("--variant", default="base", choices=["base", "flash"])
    ap.add_argument("--mode", default="zeroshot", choices=["zeroshot", "instruct"])
    ap.add_argument("--nfe", type=int, default=32, help="ODE steps (base only; flash is pinned to 4)")
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--sway", type=float, default=-1.0)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="autocast dtype")
    ap.add_argument("--quant", default="none", choices=["none", "w8", "w6", "w4", "mixed"])
    ap.add_argument("--scheme", default="per_channel")
    ap.add_argument("--scope", default="all", choices=list(SCOPES))
    ap.add_argument("--mixed-spec", default=None)
    ap.add_argument("--calib-spec", default=None,
                    help="with --quant mixed: scopes to calibrate, comma list of scope or scope=method")
    add_calib_args(ap)
    ap.add_argument("--torchao", default="none", choices=["none", "int8dyn", "int8wo", "int4wo", "bf16"],
                    help="real kernels (torchao) on the encoder text LM only; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "dit"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--cps", type=float, default=None,
                    help="override the duration rule: gen_seconds = chars / cps")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    _shim_torchaudio()
    from auk.infer.infer_auk import AukInfer, get_gen_duration

    ckpt = CKPT[args.variant]
    t0 = time.time()
    engine = AukInfer(config_path=str(ckpt.parent / "config.yaml"), ckpt_path=str(ckpt),
                      device=args.device, dtype=args.dtype, qwen_path=str(QWEN))
    load_s = time.time() - t0
    root = AukRoot(engine)
    n_all = {k: n_params(root.get_submodule(v)) for k, v in COMPONENTS.items()}
    n_all["lm_head_excluded"] = sum(p.numel() for n, p in root.model.text_encoder.named_parameters() if "lm_head" in n)
    print(f"[load] {load_s:.1f}s; params M: " + ", ".join(f"{k}={v/1e6:.0f}" for k, v in n_all.items()))

    if args.mode == "zeroshot":
        if not REF_TEXT and args.cps is None:
            ap.error("REF_TEXT is empty: set AUK_REF_TEXT or use --cps")
        ref_s = sf.info(str(REF_WAV)).duration

    def messages_for(text: str) -> tuple[list, str | None]:
        if args.mode == "zeroshot":
            instr = f'Say the following with the same voice: "{text}"'
            return ([{"role": "user", "content": [{"type": "text", "text": instr},
                                                  {"type": "audio", "audio": str(REF_WAV)}]}], str(REF_WAV))
        instr = f'Generate speech based on the following description: "{INSTRUCT_VOICE}". The content to speak is: "{text}".'
        return ([{"role": "user", "content": [{"type": "text", "text": instr}]}], None)

    def duration_for(text: str) -> float:
        if args.cps is not None:
            return max(1.0, len(text) / args.cps)
        if args.mode == "zeroshot":
            return max(1.0, get_gen_duration(audio=str(REF_WAV), ref_text=REF_TEXT, gen_text=text))
        return max(1.0, len(text) / 17.0)   # instruct: no reference; median of the map's fp runs

    def generate(text: str, seed: int) -> np.ndarray:
        msgs, audio = messages_for(text)
        torch.manual_seed(seed)
        with torch.inference_mode():
            wav, sr = engine.generate(msgs, audio=audio, gen_seconds=duration_for(text), nfe=args.nfe,
                                      cfg_strength=args.cfg, sway_sampling_coef=args.sway, seed=seed)
        return wav.reshape(-1).numpy().astype(np.float32), sr

    def gen_fn(text, i):   # calibration driver: the exact inference path, calibration seeds
        generate(text, 92000 + i)

    def quantize_any(sc: str, bits: int) -> dict:
        calib_scopes = ({args.scope: args.calib_method} if args.calib_method else {})
        if args.calib_spec:
            calib_scopes = {kv.split("=")[0]: (kv.split("=")[1] if "=" in kv else args.calib_method)
                            for kv in args.calib_spec.split(",")}
        if sc in calib_scopes and calib_scopes[sc]:
            r = calibrated_quantize(root, method=calib_scopes[sc], bits=bits, scheme=args.scheme, include=SCOPES[sc],
                                    exclude=[LM_HEAD], generate_fn=gen_fn, texts=load_calib_texts(args.calib_n),
                                    alpha=args.smooth_alpha)
            r.pop("per_layer_loss", None)
        else:
            r = apply_rtn(root, bits=bits, scheme=args.scheme, include=SCOPES[sc], exclude=[LM_HEAD])
        r.update({"scope": sc, "bits": bits, "scheme": args.scheme})
        return r

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = [quantize_any(kv.split("=")[0], int(kv.split("=")[1])) for kv in args.mixed_spec.split(",")]
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p.get("n_weight_norm_stripped", 0) for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k not in ("quantized_modules", "skipped_modules")}
                          for p in parts},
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
        torchao_report = apply_torchao(root.model.text_encoder, args.torchao, exclude="lm_head|audio_tower")
    if args.compile != "none":
        compile_forward(root.model.transformer, "transformer")

    rows = load_sentences(args.sentences, args.limit)
    if not args.no_warmup and rows:
        generate(rows[0]["text"], 1)   # kernels, processor caches; not recorded

    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(rows):
        with UttTimer() as t:
            wav, sr = generate(row["text"], args.seed_base + i)
        sf.write(str(outdir / "wav" / f"{row['id']}.wav"), wav, sr)
        utts.append({"id": row["id"], "text": row["text"], "lang": args.lang, "gen_s": round(t.dt, 3),
                     "audio_s": round(len(wav) / sr, 3), "rtf": round(t.dt / max(len(wav) / sr, 1e-9), 3)})
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})", flush=True)

    write_run_meta(outdir, {
        "model": "auk-1.5b" if args.variant == "base" else "auk-flash", "model_id": f"tencent/AuK{'-Flash' if args.variant == 'flash' else ''}",
        "runner": "run_auk", "lang": args.lang, "variant": args.variant, "mode": args.mode,
        "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": args.device, "dtype": args.dtype, "sample_rate": sr,
        "num_step": 4 if args.variant == "flash" else args.nfe, "cfg": 0.0 if args.variant == "flash" else args.cfg,
        "sway": args.sway, "duration_rule": (f"chars/{args.cps}" if args.cps else
                                             ("ref_seconds x byte ratio (upstream get_gen_duration)" if args.mode == "zeroshot" else "chars/17")),
        "ref": "upstream assets/demo-input-audio/zero-shot-tts/ref.wav" if args.mode == "zeroshot" else None,
        "ref_text": REF_TEXT if args.mode == "zeroshot" else None, "instruct_voice": INSTRUCT_VOICE if args.mode == "instruct" else None,
        "calib_method": args.calib_method, "calib_spec": args.calib_spec, "calib_n": args.calib_n if args.calib_method else None,
        "load_s": round(load_s, 2), "seed_base": args.seed_base, "component_params": n_all,
        "torchao_report": torchao_report, "compile": args.compile, "warmup": not args.no_warmup,
        "quant_report": {k: v for k, v in quant_report.items() if k not in ("quantized_modules", "skipped_modules")} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
