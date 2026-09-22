"""Supertonic V3 runner: synthesize the sentence set under a quant config."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.onnx_rtn import (  # noqa: E402
    SUPERTONIC_COMPONENTS,
    make_mixed_variant_dir,
    make_variant_dir,
)
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

DEFAULT_VOICE = {"en": "M1", "ko": "F3"}
SEED_BASE = 77000


def build_dyn8_dir(src_dir: Path, dst_dir: Path, components: list[str],
                   op_types: list[str] | None = None) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    import shutil

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    modify = {SUPERTONIC_COMPONENTS[c] for c in components}
    reports = []
    kw = {"op_types_to_quantize": op_types} if op_types else {}
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        if ".cache" in rel_root.parts:  # skip HF download metadata inside model_dir
            continue
        (dst_dir / rel_root).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = str(rel_root / f) if str(rel_root) != "." else f
            s, d = src_dir / rel, dst_dir / rel
            if rel in modify:
                t0 = time.time()
                quantize_dynamic(str(s), str(d), weight_type=QuantType.QInt8, **kw)
                reports.append({"file": rel, "dyn8_s": round(time.time() - t0, 1)})
            else:
                os.symlink(s, d)
    return {"mode": "ort_dynamic_int8", "files": reports,
            "op_types_to_quantize": op_types}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lang", required=True, choices=["en", "ko"])
    ap.add_argument("--voice", default=None)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--quant", default="none",
                    choices=["none", "w8sim", "w6sim", "w4sim", "dyn8", "dyn8mm", "w4nbits", "w4nbitsraw", "fp32rw",
                             "stat8", "mixed", "w4smooth", "a8sim"])
    ap.add_argument("--act-scheme", default="per_tensor",
                    choices=["per_tensor", "per_channel", "per_token"],
                    help="--quant a8sim: dynamic activation-scale granularity "
                         "(per_tensor = what ORT dyn8 does; per_channel / per_token "
                         "are what no real ORT path offers). See lib/onnx_actq.py")
    ap.add_argument("--act-bits", type=int, default=8, help="--quant a8sim: activation bits")
    ap.add_argument("--act-weights", default="none", choices=["none", "w8", "w6", "w4"],
                    help="--quant a8sim: also RTN-quantize weights (per --scheme), e.g. w8 -> W8A8")
    ap.add_argument("--act-cover", default="weight-ops", choices=["weight-ops", "all"],
                    help="--quant a8sim: weight-ops mirrors ORT dyn8 coverage (ops with a "
                         "weight input only); all also covers activation x activation MatMuls")
    ap.add_argument("--calib-sentences", default=None,
                    help="--quant stat8: text file of calibration sentences "
                         "(default data/calib_<lang>.txt, FLORES dev)")
    ap.add_argument("--calib-method", default="minmax",
                    choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--calib-n", type=int, default=32,
                    help="--quant stat8: sentences to synthesize for capture")
    ap.add_argument("--calib-cap", type=int, default=32,
                    help="--quant stat8: feeds kept per ONNX component")
    ap.add_argument("--smooth-alpha", type=float, default=0.5,
                    help="--quant w4smooth: activation-vs-weight balance in "
                         "s_c = act_max_c**alpha / w_max_c**(1-alpha)")
    ap.add_argument("--smooth-calib-n", type=int, default=16,
                    help="--quant w4smooth: sentences from data/calib_<lang>.txt "
                         "synthesized to capture per-channel activation absmax")
    ap.add_argument("--scheme", default="per_channel",
                    help="per_channel | per_tensor | group:N (sim quant only)")
    ap.add_argument("--bits-map", default=None,
                    help="--quant mixed: comma list component=bits, e.g. "
                         "vocoder=8,vector_estimator=4,text_encoder=4,duration_predictor=4")
    ap.add_argument("--components", default=None,
                    help="comma list of {text_encoder,duration_predictor,vector_estimator,vocoder}; default all")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--variant-cache", default=str(EXP / "runs" / "supertonic_variants"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE,
                    help="per-utterance latent seed base (seed = base + utt index); "
                         "non-default values are for the multi-seed variance study")
    args = ap.parse_args()

    from supertonic import TTS

    voice = args.voice or DEFAULT_VOICE[args.lang]
    components = (
        args.components.split(",") if args.components else list(SUPERTONIC_COMPONENTS)
    )

    if args.quant == "w4smooth" and components != ["vocoder"]:
        ap.error("--quant w4smooth is a vocoder rescue probe; "
                 "requires --components vocoder")

    bits_map = None
    if args.quant == "mixed":
        if not args.bits_map:
            ap.error("--quant mixed requires --bits-map")
        bits_map = {}
        for part in args.bits_map.split(","):
            c, b = part.split("=")
            if c not in SUPERTONIC_COMPONENTS:
                ap.error(f"unknown component in --bits-map: {c}")
            bits_map[c] = int(b)

    src_dir = Path.home() / ".cache" / "supertonic3"
    quant_report = None
    if args.quant == "none":
        model_dir = None
    else:
        tag = args.quant + ("" if args.components is None else "_" + "-".join(components))
        if args.quant == "mixed":
            tag += "_" + "-".join(f"{c}{b}" for c, b in sorted(bits_map.items()))
        if args.quant == "stat8":
            tag += f"_{args.calib_method}_n{args.calib_n}"
        if args.quant == "w4smooth":
            # alpha in the tag so the alpha sweep caches separate variants
            tag += f"_a{args.smooth_alpha:g}_n{args.smooth_calib_n}"
        if args.quant == "a8sim":
            tag = (f"a{args.act_bits}sim_{args.act_scheme}"
                   + ("" if args.act_weights == "none" else f"_{args.act_weights}")
                   + ("" if args.act_cover == "weight-ops" else "_allops")
                   + ("" if args.components is None else "_" + "-".join(components)))
        if args.quant not in ("dyn8", "dyn8mm", "stat8", "w4nbits", "w4nbitsraw", "fp32rw") and args.scheme != "per_channel":
            tag += "_" + args.scheme.replace(":", "")
        vdir = Path(args.variant_cache) / tag
        done_marker = vdir / ".complete"
        if vdir.exists() and not done_marker.exists():
            import shutil as _sh
            print(f"[variant] discarding incomplete {vdir}")
            _sh.rmtree(vdir)
        if not done_marker.exists():
            print(f"[variant] building {vdir} ...")
            if args.quant == "dyn8":
                quant_report = build_dyn8_dir(src_dir, vdir, components)
            elif args.quant in ("w4nbits", "w4nbitsraw", "fp32rw"):
                from lib.onnx_nbits import build_nbits_dir
                quant_report = build_nbits_dir(src_dir, vdir, components,
                                               rewrite=args.quant != "w4nbitsraw",
                                               quantize=args.quant != "fp32rw")
            elif args.quant == "dyn8mm":
                quant_report = build_dyn8_dir(src_dir, vdir, components,
                                              op_types=["MatMul"])
            elif args.quant == "stat8":
                from lib.onnx_calib import build_stat8_dir, capture_feeds

                calib_p = Path(args.calib_sentences
                               or EXP / "data" / f"calib_{args.lang}.txt")
                calib = [ln.strip() for ln in
                         calib_p.read_text(encoding="utf-8").splitlines()
                         if ln.strip()][: args.calib_n]
                print(f"[calib] capturing feeds from {len(calib)} sentences "
                      f"({calib_p.name}), steps={args.steps}")
                rec = capture_feeds(src_dir, calib, args.lang, voice,
                                    args.steps, cap=args.calib_cap,
                                    threads=args.threads)
                print(f"[calib] {rec.report()}")
                quant_report = build_stat8_dir(src_dir, vdir, components, rec,
                                               method=args.calib_method)
            elif args.quant == "w4smooth":
                from lib.onnx_smooth import (build_smooth_vocoder_variant,
                                             capture_conv_input_scales)

                smooth_calib = EXP / "data" / f"calib_{args.lang}.txt"
                scales = capture_conv_input_scales(
                    args.lang, args.smooth_calib_n, args.threads,
                    voice=voice, steps=args.steps, calib_path=smooth_calib)
                quant_report = build_smooth_vocoder_variant(
                    src_dir, vdir, alpha=args.smooth_alpha, bits=4,
                    scheme=args.scheme, scales=scales,
                    capture_meta={"calib_set": f"data/calib_{args.lang}.txt",
                                  "n_sentences": args.smooth_calib_n,
                                  "steps": args.steps})
            elif args.quant == "mixed":
                quant_report = make_mixed_variant_dir(src_dir, vdir, bits_map=bits_map,
                                                      scheme=args.scheme)
            elif args.quant == "a8sim":
                from lib.onnx_actq import make_actq_variant_dir

                wb = None if args.act_weights == "none" else int(args.act_weights[1])
                quant_report = make_actq_variant_dir(
                    src_dir, vdir, bits=args.act_bits, scheme=args.act_scheme,
                    components=components, weight_bits=wb, weight_scheme=args.scheme,
                    only_weight_ops=(args.act_cover == "weight-ops"))
            else:
                bits = int(args.quant[1])
                quant_report = make_variant_dir(src_dir, vdir, bits=bits,
                                                components=components, scheme=args.scheme)
            with open(vdir / "quant_report.json", "w") as f:
                json.dump(quant_report, f, indent=1)
            done_marker.write_text("ok\n")
        model_dir = vdir

    t0 = time.time()
    model = (
        TTS(model_dir=str(model_dir), auto_download=False,
            intra_op_num_threads=args.threads)
        if model_dir
        else TTS(auto_download=True, intra_op_num_threads=args.threads)
    )
    load_s = time.time() - t0
    style = model.get_voice_style(voice)

    outdir = Path(args.outdir)
    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    utts = []
    for i, row in enumerate(load_sentences(args.sentences, args.limit)):
        np.random.seed(args.seed_base + i)
        with UttTimer() as t:
            wav, _dur = model.synthesize(
                text=row["text"], voice_style=style,
                total_steps=args.steps, speed=1.0, lang=args.lang,
            )
        waveform = np.asarray(wav).squeeze()
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, model.sample_rate)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": args.lang,
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / model.sample_rate, 3),
            "rtf": round(t.dt / max(len(waveform) / model.sample_rate, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    if quant_report is not None:
        with open(outdir / "quant_report.json", "w") as f:
            json.dump(quant_report, f, indent=1)

    write_run_meta(outdir, {
        "model": "supertonic-3", "runner": "run_supertonic",
        "lang": args.lang, "voice": voice, "steps": args.steps,
        "quant": args.quant, "components": components if args.quant != "none" else None,
        "scheme": ((f"act:{args.act_scheme}"
                    + ("" if args.act_weights == "none" else f"+{args.act_weights}:{args.scheme}"))
                   if args.quant == "a8sim" else
                   args.scheme if args.quant not in ("none", "dyn8", "dyn8mm", "stat8", "w4nbits", "w4nbitsraw", "fp32rw") else None),
        "calib_method": args.calib_method if args.quant == "stat8" else None,
        "calib_n": args.calib_n if args.quant == "stat8" else None,
        "calib_set": (str(args.calib_sentences or f"data/calib_{args.lang}.txt")
                      if args.quant == "stat8"
                      else f"data/calib_{args.lang}.txt"
                      if args.quant == "w4smooth" else None),
        "smooth_alpha": args.smooth_alpha if args.quant == "w4smooth" else None,
        "smooth_calib_n": args.smooth_calib_n if args.quant == "w4smooth" else None,
        "bits_map": bits_map,
        "act_scheme": args.act_scheme if args.quant == "a8sim" else None,
        "act_bits": args.act_bits if args.quant == "a8sim" else None,
        "act_weights": args.act_weights if args.quant == "a8sim" else None,
        "act_cover": args.act_cover if args.quant == "a8sim" else None,
        "sample_rate": model.sample_rate, "load_s": round(load_s, 2),
        "threads": args.threads, "seed_base": args.seed_base,
    }, utts)


if __name__ == "__main__":
    main()
