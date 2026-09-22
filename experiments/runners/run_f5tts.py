"""F5-TTS runner: synthesize the sentence set under a quant config."""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.rtn import apply_rtn
from lib.torch_actq import add_act_args, apply_act_roots  # noqa: E402
from lib.calib_ptq import add_calib_args, calibrated_quantize, load_calib_texts  # noqa: E402
from lib.torchao_util import apply_torchao, compile_forward  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

SEED_BASE = 55000
REF_TEXT = "Some call me nature, others call me mother nature."

SCOPE_PATTERNS = {
    "dit": [r"transformer_blocks\."],
    "attn": [r"transformer_blocks\.\d+\.attn\."],
    "ffn": [r"transformer_blocks\.\d+\.ff\."],
    "text_embed": [r"text_embed\."],
}


def quiet(*_a, **_k):
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", default="en", choices=["en"])
    ap.add_argument("--steps", type=int, default=32, help="NFE steps")
    ap.add_argument("--quant", default="none",
                    choices=["none", "w8", "w6", "w4", "mixed"])
    ap.add_argument("--scheme", default="per_channel",
                    help="per_channel | per_tensor | group:128")
    ap.add_argument("--scope", default="all",
                    choices=["all", "dit", "attn", "ffn", "text_embed",
                             "vocoder"])
    ap.add_argument("--mixed-spec", default=None,
                    help="--quant mixed: comma list scope=bits over "
                         "{model,vocoder}, e.g. model=4,vocoder=8 "
                         "(model = whole DiT incl. embeddings)")
    ap.add_argument("--device", default="cuda",
                    help="cuda | cpu. Compare only against an fp baseline "
                         "generated on the SAME device.")
    ap.add_argument("--torchao", default="none", choices=["none", "int8dyn", "int8wo", "int4wo", "bf16"],
                    help="real int8 nn.Linear kernels (torchao) on the LM; codec / vocoder untouched; exclusive with --quant")
    ap.add_argument("--compile", default="none", choices=["none", "lm"],
                    help="torch.compile the LM forward in place (where the runner supports it)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    add_act_args(ap)
    add_calib_args(ap)
    args = ap.parse_args()

    import torch
    import torchaudio

    def _sf_load(path, *a, **k):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    def _sf_save(path, src, sample_rate, *a, **k):
        arr = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
        if arr.ndim == 2:
            arr = arr.T
        sf.write(str(path), arr, sample_rate)

    torchaudio.load = _sf_load
    torchaudio.save = _sf_save

    from f5_tts.api import F5TTS

    t0 = time.time()
    f5 = F5TTS(model="F5TTS_v1_Base", device=args.device)
    load_s = time.time() - t0
    sample_rate = f5.target_sample_rate
    ref_file = str(files("f5_tts").joinpath(
        "infer/examples/basic/basic_ref_en.wav"))

    def apply_scoped(bits: int, scheme: str, scope: str) -> dict:
        """Apply RTN to the right root(s); merge reports for meta."""
        reports = {}
        if scope in ("all", "dit", "attn", "ffn", "text_embed"):
            inc = None if scope == "all" else SCOPE_PATTERNS[scope]
            reports["ema_model"] = apply_rtn(f5.ema_model, bits=bits,
                                             scheme=scheme, include=inc)
        if scope in ("all", "vocoder"):
            reports["vocoder"] = apply_rtn(f5.vocoder, bits=bits,
                                           scheme=scheme)
        merged = {
            "mode": f"w{bits}", "scheme": scheme, "scope": scope,
            "n_modules_quantized": sum(r["n_modules_quantized"]
                                       for r in reports.values()),
            "quant_params": sum(r["quant_params"] for r in reports.values()),
            "total_quantizable_params": sum(r["total_quantizable_params"]
                                            for r in reports.values()),
            "quantized_modules": [f"{root}:{m}" for root, r in reports.items()
                                  for m in r["quantized_modules"]],
        }
        merged["quant_fraction"] = round(
            merged["quant_params"]
            / max(merged["total_quantizable_params"], 1), 4)
        return merged

    quant_report = None
    mixed_spec = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        mixed_spec = {}
        for part in args.mixed_spec.split(","):
            sc, b = part.split("=")
            if sc not in ("model", "vocoder"):
                ap.error(f"unknown scope in --mixed-spec: {sc}")
            mixed_spec[sc] = int(b)
        subs = {}
        if "model" in mixed_spec:
            subs["ema_model"] = apply_rtn(f5.ema_model,
                                          bits=mixed_spec["model"],
                                          scheme=args.scheme)
        if "vocoder" in mixed_spec:
            subs["vocoder"] = apply_rtn(f5.vocoder,
                                        bits=mixed_spec["vocoder"],
                                        scheme=args.scheme)
        quant_report = {
            "mode": "mixed", "spec": mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(r["n_modules_quantized"]
                                       for r in subs.values()),
            "quant_params": sum(r["quant_params"] for r in subs.values()),
            "quantized_modules": [f"{root}:{m}" for root, r in subs.items()
                                  for m in r["quantized_modules"]],
        }
        print(f"[quant] mixed {mixed_spec} -> "
              f"{quant_report['n_modules_quantized']} modules")
    elif args.quant != "none" and args.calib_method is not None:

        bits = int(args.quant[1])
        root = f5.vocoder if args.scope == "vocoder" else f5.ema_model
        inc = None if args.scope in ("all", "vocoder") else SCOPE_PATTERNS[args.scope]
        assert args.scope != "all", "--calib-method takes one root: vocoder or a DiT scope"
        texts = load_calib_texts(args.calib_n)

        def gen_fn(text, i):
            f5.infer(ref_file, REF_TEXT, text, nfe_step=args.steps, seed=91000 + i, show_info=quiet)
        quant_report = calibrated_quantize(root, method=args.calib_method, bits=bits, scheme=args.scheme,
                                           include=inc, exclude=None, generate_fn=gen_fn, texts=texts,
                                           alpha=args.smooth_alpha)
        quant_report.update({"mode": f"w{bits}", "scope": args.scope,
                             "quantized_modules": [f"{'vocoder' if args.scope == 'vocoder' else 'ema_model'}:{m}"
                                                   for m in quant_report["quantized_modules"]]})
        quant_report.pop("per_layer_loss", None)
        print(f"[quant] {args.quant} {args.calib_method} scope={args.scope} scheme={args.scheme} -> "
              f"{quant_report['n_modules_quantized']} modules, {quant_report['quant_params']/1e6:.1f}M params")
    elif args.quant != "none":
        bits = int(args.quant[1])
        quant_report = apply_scoped(bits, args.scheme, args.scope)
        print(f"[quant] {args.quant} scope={args.scope} "
              f"scheme={args.scheme} -> "
              f"{quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params "
              f"({quant_report['quant_fraction']*100:.1f}% of quantizable)")

    torchao_report = None
    if args.torchao != "none":
        if args.quant != "none":
            ap.error("--torchao is a real-kernel path; do not combine with --quant")
        f5.ema_model.to(torch.float32)
        print("[load] F5 DiT cast to float32 for the torchao path")
        torchao_report = apply_torchao(f5.ema_model, args.torchao, exclude=None)
    if args.compile != "none":
        compile_forward(f5.ema_model.transformer, "dit")
    act_report = apply_act_roots({"ema_model": f5.ema_model, "vocoder": f5.vocoder}, args)
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        with UttTimer() as t:
            wav, sr, _spec = f5.infer(
                ref_file, REF_TEXT, row["text"], nfe_step=args.steps,
                seed=args.seed_base + i, show_info=quiet)
        waveform = np.asarray(wav).squeeze()
        sf.write(str(outdir / "wav" / f"{row['id']}.wav"), waveform, sr)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": args.lang,
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / sr, 3),
            "rtf": round(t.dt / max(len(waveform) / sr, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in "
              f"{utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "torchao_report": torchao_report, "compile": args.compile,
        "model": "f5tts-v1-base-335m", "runner": "run_f5tts",
        "lang": args.lang, "mode": "ref-clone", "ref": "pkg:basic_ref_en",
        "num_step": args.steps, "quant": args.quant,
        "calib_method": args.calib_method, "calib_n": args.calib_n if args.calib_method else None,
        "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed"
                 else args.scope,
        "mixed_spec": mixed_spec,
        "device": args.device, "dtype": ("float32" if args.torchao != "none" else str(next(f5.ema_model.parameters()).dtype).replace("torch.", "")),
        "sample_rate": sample_rate, "load_s": round(load_s, 2),
        "seed_base": args.seed_base,
    }, utts)
    if quant_report is not None:
        slim = {k: v for k, v in quant_report.items()
                if k != "quantized_modules"}
        with open(outdir / "quant_report.json", "w") as f:
            json.dump({**slim,
                       "quantized_modules":
                           quant_report["quantized_modules"][:50],
                       "n_quantized_total":
                           len(quant_report["quantized_modules"])}, f,
                      indent=1)


if __name__ == "__main__":
    main()
