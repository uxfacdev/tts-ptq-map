"""OmniVoice runner: synthesize the sentence set under a quant config."""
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
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402
from lib.smooth_rtn import apply_smooth_rtn, collect_act_scales  # noqa: E402
from lib.torch_actq import apply_act_fakequant  # noqa: E402

SEED_BASE = 88000
SCOPES = {
    "all": None,
    "lm": None,
    "head": None,
    "proj": r"^audio_heads(\.|$)",
    "codec": r"^audio_tokenizer\.(acoustic_decoder|fc2|quantizer)(\.|$)",
}
SAMPLE_RATE = 24000
OMNIVOICE_REPO = "k2-fsa/OmniVoice"


def detect_lm_prefix(model: torch.nn.Module) -> str:
    """Find the qualified-name prefix of the Qwen LM backbone."""
    cands = {}
    for name, mod in model.named_modules():
        cls = type(mod).__name__.lower()
        if "qwen" in cls or cls in ("llamamodel", "qwen3model", "qwen2model"):
            cands[name] = cls
    if cands:
        return min(cands, key=len)
    # Fallback: largest direct child by param count that contains attention.
    best, best_n = "", -1
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters())
        if n > best_n:
            best, best_n = name, n
    return best


def hf_model_rev(repo_id: str) -> str:
    """Short snapshot rev of the cached HF model, for act-scale cache keying."""
    try:
        from huggingface_hub import constants
        ref = (Path(constants.HF_HUB_CACHE)
               / f"models--{repo_id.replace('/', '--')}" / "refs" / "main")
        return ref.read_text().strip()[:8]
    except Exception:
        return "unknown"


def load_calib_texts(n_per_file: int) -> list[str]:
    """First n lines each of data/calib_{en,ko}.txt (FLORES dev)."""
    texts = []
    for fname in ("calib_en.txt", "calib_ko.txt"):
        lines = [t.strip() for t in
                 (EXP / "data" / fname).read_text(encoding="utf-8").splitlines()
                 if t.strip()]
        texts += lines[:n_per_file]
    return texts


def get_or_collect_act_scales(model, args, inc, exc) -> tuple[dict, str]:
    """Load cached smooth act scales, or collect them now on the fp model."""
    calib_dir = EXP / "runs" / "calib"
    rev = hf_model_rev(OMNIVOICE_REPO)
    cache = calib_dir / (f"smooth_act_scales_v2_{args.scope}_ns{args.num_step}"
                         f"_n{args.smooth_calib_n}_{rev}.pt")
    if cache.exists():
        blob = torch.load(cache, map_location="cpu", weights_only=True)
        print(f"[smooth] reusing cached act scales: {cache} "
              f"({len(blob['scales'])} modules)")
        return blob["scales"], str(cache)
    texts = load_calib_texts(args.smooth_calib_n)
    t0 = time.time()
    scales = collect_act_scales(model, texts, include=inc, exclude=exc,
                                num_step=args.num_step)
    calib_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"scales": scales,
                "meta": {"scope": args.scope, "num_step": args.num_step,
                         "calib_n_per_file": args.smooth_calib_n,
                         "n_texts": len(texts), "model_rev": rev,
                         "device": args.device}}, cache)
    print(f"[smooth] collected act scales over {len(texts)} calib texts "
          f"in {time.time() - t0:.1f}s -> {cache}")
    return scales, str(cache)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", required=True, choices=["en", "ko"])
    ap.add_argument("--num-step", type=int, default=32)
    ap.add_argument("--quant", default="none",
                    choices=["none", "w8", "w6", "w4", "mixed",
                             "w4smooth", "w8smooth"])
    ap.add_argument("--smooth-alpha", type=float, default=0.5,
                    help="w{4,8}smooth: SmoothQuant migration strength alpha in "
                         "s = act_max^alpha / w_max^(1-alpha); sweep 0.25/0.5/0.75")
    ap.add_argument("--smooth-calib-n", type=int, default=64,
                    help="w{4,8}smooth: calibration sentences taken from EACH of "
                         "data/calib_en.txt and data/calib_ko.txt (FLORES dev)")
    ap.add_argument("--mixed-spec", default=None,
                    help="--quant mixed: comma list scope=bits over "
                         "{lm,head,proj,codec}, e.g. lm=4,head=8")
    ap.add_argument("--scheme", default="per_channel",
                    help="per_channel | per_tensor | group:128 etc.")
    ap.add_argument("--scope", default="all", choices=list(SCOPES))
    ap.add_argument("--device", default="mps",
                    help="mps | cpu | cuda. NOTE: a condition generated on one "
                         "device must be compared only against an fp baseline "
                         "generated on the SAME device - kernels and numerics "
                         "differ, so cross-device deltas are not quantization "
                         "effects.")
    ap.add_argument("--load-quant-dir", default=None,
                    help="directory of calibrated (GPTQ/AWQ) weights produced by "
                         "gpu/calibrate.py, loaded over the LM backbone after "
                         "from_pretrained. Mutually exclusive with --quant.")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"],
                    help="model dtype: auto = fp16, or bf16 whenever --torchao is set")
    ap.add_argument("--torchao", default="none", choices=["none", "int8dyn", "int8wo", "int4wo"],
                    help="real nn.Linear kernels via torchao (CUDA): int8dyn = "
                         "Int8DynamicActivationInt8Weight (W8A8 dynamic per-token), int8wo = "
                         "Int8WeightOnly, int4wo = Int4WeightOnly group 128 (tinygemm packing; lane 3, "
                         "2026-09-16). Applied after from_pretrained; exclusive with --quant.")
    ap.add_argument("--compile", default="none", choices=["none", "lm"],
                    help="torch.compile the LM backbone (dynamic shapes); torchao's int8 kernels are meant to be compiled")
    ap.add_argument("--torchao-scope", default="lm", choices=["lm", "all"],
                    help="which nn.Linear modules torchao converts: the LM backbone only, or every Linear")
    ap.add_argument("--act-scheme", default="none",
                    choices=["none", "per_tensor", "per_channel", "per_token"],
                    help="simulated dynamic activation quantization (lib/torch_actq) on "
                         "top of whatever --quant did to the weights: per_tensor (= torch "
                         "dynamic / ORT dyn8 scaling) | per_channel | per_token. "
                         "--quant none + X is A8 alone; --quant w8 + X is W8A8; --quant "
                         "mixed --mixed-spec lm=4,head=8 --scheme group:128 + X is W4A8.")
    ap.add_argument("--act-bits", type=int, default=8)
    ap.add_argument("--act-scope", default=None, choices=list(SCOPES),
                    help="which modules get activation fake-quant (default: same as --scope)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE,
                    help="per-utterance latent seed base (seed = base + utt index); "
                         "non-default values are for the multi-seed variance study")
    args = ap.parse_args()

    if args.load_quant_dir and args.quant != "none":
        ap.error("--load-quant-dir replaces RTN; do not also pass --quant")
    if args.torchao != "none" and (args.quant != "none" or args.load_quant_dir):
        ap.error("--torchao is a real-kernel path; do not combine with --quant / --load-quant-dir")

    from omnivoice import OmniVoice

    t0 = time.time()
    dtype = torch.bfloat16 if (args.dtype == "bf16" or (args.dtype == "auto" and args.torchao != "none")) else torch.float16
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice", device_map=args.device, dtype=dtype
    )
    print(f"[load] OmniVoice in {dtype}")
    load_s = time.time() - t0

    calib_report = None
    if args.load_quant_dir:
        import safetensors.torch as st
        qdir = Path(args.load_quant_dir)
        meta_p = qdir / "calibration_report.json"
        calib_report = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        sd = {}
        for f in sorted(qdir.glob("*.safetensors")):
            sd.update(st.load_file(str(f)))
        if not sd:
            ap.error(f"no .safetensors found in {qdir}")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        loaded = len(sd)
        print(f"[calib] loaded {loaded} tensors from {qdir} "
              f"({len(missing)} missing, {len(unexpected)} unexpected)")
        if unexpected:
            ap.error(f"{len(unexpected)} unexpected keys - wrong checkpoint layout? "
                     f"first few: {unexpected[:3]}")
        if loaded == 0:
            ap.error("checkpoint applied nothing")
        calib_report = {**(calib_report or {}), "tensors_loaded": loaded,
                        "missing_keys": len(missing)}

    def scope_filters(scope: str, lm_prefix: str):
        if scope == "all":
            return None, None
        if scope == "lm":
            return [f"^{lm_prefix}"], None
        if scope == "head":
            return None, [f"^{lm_prefix}"]  # everything except the LM backbone
        return [SCOPES[scope]], None      # proj / codec: explicit include regex

    mixed_spec = None
    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        mixed_spec = {}
        for part in args.mixed_spec.split(","):
            sc, b = part.split("=")
            if sc not in SCOPES or sc == "all":
                ap.error(f"unknown scope in --mixed-spec: {sc}")
            mixed_spec[sc] = int(b)
        lm_prefix = detect_lm_prefix(model)
        sub_reports = {}
        for sc, bits in mixed_spec.items():
            inc, exc = scope_filters(sc, lm_prefix)
            r = apply_rtn(model, bits=bits, scheme=args.scheme, include=inc, exclude=exc)
            sub_reports[sc] = r
            print(f"[quant] mixed {sc}=w{bits} -> {r['n_modules_quantized']} modules, "
                  f"{r['quant_params']/1e6:.1f}M params")
        quant_report = {
            "mode": "mixed", "spec": mixed_spec, "scheme": args.scheme,
            "lm_prefix": lm_prefix,
            "n_modules_quantized": sum(r["n_modules_quantized"] for r in sub_reports.values()),
            "quant_params": sum(r["quant_params"] for r in sub_reports.values()),
            "total_quantizable_params": max(r["total_quantizable_params"] for r in sub_reports.values()),
            "quantized_modules": [m for r in sub_reports.values() for m in r["quantized_modules"]],
            "per_scope": {k: {kk: vv for kk, vv in r.items()
                              if kk not in ("quantized_modules", "skipped_modules")}
                          for k, r in sub_reports.items()},
        }
        quant_report["quant_fraction"] = round(
            quant_report["quant_params"] / max(quant_report["total_quantizable_params"], 1), 4)
    elif args.quant in ("w4smooth", "w8smooth"):
        bits = int(args.quant[1])
        lm_prefix = detect_lm_prefix(model)
        inc, exc = scope_filters(args.scope, lm_prefix)
        act_scales, act_scales_cache = get_or_collect_act_scales(
            model, args, inc, exc)
        quant_report = apply_smooth_rtn(
            model, act_scales, alpha=args.smooth_alpha, bits=bits,
            scheme=args.scheme, include=inc, exclude=exc,
            n_calib_texts=2 * args.smooth_calib_n)
        quant_report["lm_prefix"] = lm_prefix
        quant_report["act_scales_cache"] = act_scales_cache
        print(f"[quant] {args.quant} alpha={args.smooth_alpha} "
              f"scope={args.scope} -> "
              f"{quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params "
              f"({quant_report['quant_fraction']*100:.1f}% of quantizable, "
              f"{quant_report['n_in_scope_no_stats']} in-scope w/o stats)")
    elif args.quant != "none":
        bits = int(args.quant[1])
        lm_prefix = detect_lm_prefix(model)
        inc, exc = scope_filters(args.scope, lm_prefix)
        quant_report = apply_rtn(model, bits=bits, scheme=args.scheme,
                                 include=inc, exclude=exc)
        quant_report["lm_prefix"] = lm_prefix
        print(f"[quant] {args.quant} scope={args.scope} -> "
              f"{quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params "
              f"({quant_report['quant_fraction']*100:.1f}% of quantizable)")

    act_report = None
    act_scope = args.act_scope or args.scope
    if args.act_scheme != "none":
        if args.torchao != "none":
            ap.error("--act-scheme is a simulation; it does not compose with torchao kernels")
        lm_prefix = detect_lm_prefix(model)
        inc, exc = scope_filters(act_scope, lm_prefix)
        act_report = apply_act_fakequant(model, bits=args.act_bits, scheme=args.act_scheme,
                                         include=inc, exclude=exc)
        act_report["lm_prefix"] = lm_prefix
        print(f"[actq] a{args.act_bits} {args.act_scheme} scope={act_scope} -> "
              f"{act_report['n_sites']} sites {act_report['sites_by_type']}")

    torchao_report = None
    if args.torchao != "none":
        from torchao.quantization import quantize_
        from lib.torchao_util import torchao_config
        lm_prefix = detect_lm_prefix(model)
        target = model.get_submodule(lm_prefix) if args.torchao_scope == "lm" else model
        n_lin = sum(1 for m in target.modules() if isinstance(m, torch.nn.Linear))
        n_par = sum(m.weight.numel() for m in target.modules() if isinstance(m, torch.nn.Linear))
        cfg = torchao_config(args.torchao)
        t0 = time.time()
        quantize_(target, cfg)
        torchao_report = {"mode": args.torchao, "scope": args.torchao_scope, "lm_prefix": lm_prefix,
                          "n_linear": n_lin, "linear_params": n_par, "quantize_s": round(time.time() - t0, 2),
                          "torchao_version": __import__("torchao").__version__}
        print(f"[torchao] {args.torchao} on {args.torchao_scope} ({lm_prefix}): {n_lin} Linear modules, "
              f"{n_par/1e6:.1f}M params, {torchao_report['quantize_s']}s")
    if args.compile != "none":
        lm_prefix = detect_lm_prefix(model)
        parent_name, _, child = lm_prefix.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, torch.compile(getattr(parent, child), dynamic=True))
        print(f"[compile] torch.compile(dynamic=True) on {lm_prefix}")
    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        torch.manual_seed(args.seed_base + i)
        np.random.seed(args.seed_base + i)
        with UttTimer() as t:
            audio = model.generate(text=row["text"], num_step=args.num_step)
        waveform = audio[0]
        if hasattr(waveform, "detach"):
            waveform = waveform.detach().cpu().numpy()
        waveform = np.asarray(waveform).squeeze()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, SAMPLE_RATE)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": args.lang,
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / SAMPLE_RATE, 3),
            "rtf": round(t.dt / max(len(waveform) / SAMPLE_RATE, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    meta_cfg = {

        "compile": args.compile, "dtype": str(dtype).replace("torch.", ""), "torchao_report": torchao_report,
        "model": "omnivoice-0.6b", "runner": "run_omnivoice",
        "lang": args.lang, "mode": "auto", "num_step": args.num_step,
        "quant": ("calibrated" if args.load_quant_dir else args.quant),
        "quant_dir": args.load_quant_dir,
        "calibration": calib_report,
        "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "mixed_spec": mixed_spec,
        "device": args.device,
        "sample_rate": SAMPLE_RATE, "load_s": round(load_s, 2),
        "seed_base": args.seed_base,
    }
    if args.quant in ("w4smooth", "w8smooth"):
        meta_cfg.update({
            "smooth_alpha": args.smooth_alpha,
            "smooth_calib_n": args.smooth_calib_n,
            "act_scales_cache": quant_report["act_scales_cache"],
        })
    if act_report is not None:
        # Supertonic's a8sim convention: quant=a8sim, scheme=act:<s>[+<wq>:<scheme>]
        wq = args.quant if args.quant != "mixed" else f"mixed[{args.mixed_spec}]"
        meta_cfg.update({
            "quant": "a8sim",
            "scheme": f"act:{args.act_scheme}" + ("" if args.quant == "none" else f"+{wq}:{args.scheme}"),
            "scope": act_scope if args.quant == "none" else meta_cfg["scope"],
            "act_scheme": args.act_scheme, "act_bits": args.act_bits, "act_scope": act_scope,
            "act_weights": args.quant, "act_weight_scope": meta_cfg["scope"] if args.quant != "none" else None,
        })
    write_run_meta(outdir, meta_cfg, utts)
    if quant_report is not None:
        slim = {k: v for k, v in quant_report.items()
                if k not in ("quantized_modules", "skipped_modules",
                             "params_per_module", "in_scope_no_stats_modules")}
        with open(outdir / "quant_report.json", "w") as f:
            json.dump({**slim,
                       "quantized_modules": quant_report["quantized_modules"][:50],
                       "n_quantized_total": len(quant_report["quantized_modules"])},
                      f, indent=1)
    if act_report is not None:
        slim = {k: v for k, v in act_report.items() if k not in ("_handles", "skipped_modules")}
        slim["hooked_modules"] = act_report["hooked_modules"][:50]
        with open(outdir / "actq_report.json", "w") as f:
            json.dump(slim, f, indent=1)


if __name__ == "__main__":
    main()
