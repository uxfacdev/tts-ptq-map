#!/usr/bin/env python
"""Per-component ACTIVATION statistics vs measured 4-bit damage."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.rtn import QUANT_TYPES, strip_weight_norm  # noqa: E402

RES = EXP / "results"
CALIB = EXP / "data" / "calib_en.txt"


class Recorder:
    """Forward pre-hooks on QUANT_TYPES modules matching a scope."""

    def __init__(self, root: nn.Module, include=None, exclude=None):
        inc = [re.compile(p) for p in include] if include else None
        exc = [re.compile(p) for p in exclude] if exclude else []
        self.stats: dict[str, dict] = {}
        self.handles = []
        for name, m in root.named_modules():
            if not isinstance(m, QUANT_TYPES):
                continue
            if inc is not None and not any(p.search(name) for p in inc):
                continue
            if any(p.search(name) for p in exc):
                continue
            strip_weight_norm(m)
            self.handles.append(m.register_forward_pre_hook(self._hook(name, m)))

    def _hook(self, name, m):
        conv = isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d))

        def fn(_mod, inputs):
            x = inputs[0]
            if not torch.is_tensor(x) or x.numel() == 0:
                return
            x = x.detach().float()
            ch_dim = 1 if conv else x.dim() - 1
            xm = x.movedim(ch_dim, 0).reshape(x.shape[ch_dim], -1)
            per_ch = xm.abs().amax(dim=1)
            s = self.stats.setdefault(name, {"width": 0.0, "sumsq": 0.0, "n": 0, "per_ch": None})
            s["width"] = max(s["width"], float(per_ch.max()))
            s["sumsq"] += float((x * x).sum()); s["n"] += x.numel()
            s["per_ch"] = per_ch.cpu() if s["per_ch"] is None else torch.maximum(s["per_ch"], per_ch.cpu())
        return fn

    def close(self):
        for h in self.handles:
            h.remove()

    def summary(self) -> dict:
        widths, crests, ratios = [], [], []
        for s in self.stats.values():
            if s["n"] == 0 or s["width"] == 0:
                continue
            rms = math.sqrt(s["sumsq"] / s["n"]) or 1e-12
            widths.append(s["width"]); crests.append(s["width"] / rms)
            pc = s["per_ch"]
            med = float(pc.median()) or 1e-12
            ratios.append(float(pc.max()) / med)
        if not widths:
            return {}
        w = np.array(widths); c = np.array(crests); r = np.array(ratios)
        return {"n_modules_seen": len(w),
                "act_crest_med": float(np.median(c)), "act_crest_p95": float(np.percentile(c, 95)),
                "chan_ratio_med": float(np.median(r)), "chan_ratio_p95": float(np.percentile(r, 95)),
                "chan_ratio_max": float(r.max()),
                "width_max_over_median": float(w.max() / max(np.median(w), 1e-12))}


def shim_torchaudio():
    """torchaudio 2.11 routes load/save through torchcodec, absent in the container (same shim as runners/run_f5tts.py)."""
    import soundfile as sf
    import torchaudio

    def _load(path, *a, **k):
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(y.T.copy()), sr

    def _save(path, tensor, sr, *a, **k):
        sf.write(str(path), tensor.detach().cpu().numpy().T, sr)
    torchaudio.load = _load
    torchaudio.save = _save


def sentences(n):
    return [ln.strip() for ln in CALIB.read_text(encoding="utf-8").splitlines() if ln.strip()][:n]


ROWS = []


def record(model, comp, run_pc, summary):
    row = {"model": model, "component": comp, "run_pc": run_pc}
    row.update(summary)
    ROWS.append(row)
    print(f"  {model:11s} {comp:14s} " + " ".join(f"{k}={v:.2f}" for k, v in summary.items() if isinstance(v, float)))


def run_model(tag, root_scopes, synth):
    """root_scopes: list of (comp, run_pc, root, include, exclude); synth(): runs the calibration sentences."""
    recs = [(comp, run_pc, Recorder(root, inc, exc)) for comp, run_pc, root, inc, exc in root_scopes]
    with torch.no_grad():
        synth()
    for comp, run_pc, rec in recs:
        rec.close(); record(tag, comp, run_pc, rec.summary())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", default="kokoro,mms,f5,omnivoice,zonos")
    args = ap.parse_args()
    texts = sentences(args.n); dev = args.device
    want = set(args.models.split(","))

    if "kokoro" in want:
        print("[kokoro]")
        from kokoro import KPipeline
        pipe = KPipeline(lang_code="a", device="cpu"); kk = pipe.model
        run_model("kokoro", [("text", "kokoro_en_w4_text_r6k", kk, [r"^bert", r"^bert_encoder", r"^text_encoder"], None),
                             ("predictor", "kokoro_en_w4_predictor_r6k", kk, [r"^predictor"], None),
                             ("decoder", "kokoro_en_w4_decoder_r6k", kk, [r"^decoder"], None)],
                  lambda: [list(pipe(t, voice="af_heart")) for t in texts])
        del pipe, kk

    if "mms" in want:
        print("[mms-tts-eng]")
        from transformers import VitsModel, VitsTokenizer
        tok = VitsTokenizer.from_pretrained("facebook/mms-tts-eng")
        mm = VitsModel.from_pretrained("facebook/mms-tts-eng").to(dev).eval()

        def synth_mms():
            for i, t in enumerate(texts):
                torch.manual_seed(88000 + i); mm(**tok(t, return_tensors="pt").to(dev))
        run_model("mms_en", [("text_encoder", "mms_en_w4_text_encoder", mm, [r"^text_encoder"], None),
                             ("flow", "mms_en_w4_flow", mm, [r"^flow"], None),
                             ("duration", "mms_en_w4_duration", mm, [r"^duration_predictor"], None),
                             ("decoder", "mms_en_w4_decoder", mm, [r"^decoder"], None)], synth_mms)
        del mm

    if "f5" in want:
        print("[f5-tts]")
        shim_torchaudio()
        from importlib.resources import files
        from f5_tts.api import F5TTS
        f5 = F5TTS(model="F5TTS_v1_Base", device=dev)
        ref = str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav"))
        ref_text = "Some call me nature, others call me mother nature."

        def synth_f5():
            for i, t in enumerate(texts):
                f5.infer(ref_file=ref, ref_text=ref_text, gen_text=t, nfe_step=32, seed=88000 + i, show_info=lambda *a, **k: None)
        dit, voc = f5.ema_model, f5.vocoder
        run_model("f5", [("attn", "f5_en_w4_attn_nfe32", dit, [r"attn"], None),
                         ("ffn", "f5_en_w4_ffn_nfe32", dit, [r"ff"], None),
                         ("text_embed", "f5_en_w4_textembed_nfe32", dit, [r"text_embed"], None),
                         ("dit", "f5_en_w4_dit_nfe32", dit, [r"transformer_blocks"], None),
                         ("vocoder", "f5_en_w4_vocoder_nfe32", voc, None, None)], synth_f5)
        del f5, dit, voc

    if "omnivoice" in want:
        print("[omnivoice]")
        from omnivoice import OmniVoice
        ov = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=dev, dtype=torch.float16)

        def synth_ov():
            for i, t in enumerate(texts):
                torch.manual_seed(88000 + i); ov.generate(text=t, num_step=32)
        run_model("omnivoice", [("lm", "omnivoice_en_w4_lm_nfe32_cuda", ov, [r"^llm"], None),
                                ("token_head", "omnivoice_en_w4_proj_nfe32_cuda", ov, [r"^audio_heads"], None),
                                ("codec_decoder", "omnivoice_en_w4_codec_nfe32_cuda", ov, [r"^audio_tokenizer\.(acoustic_decoder|fc2|quantizer)(\.|$)"], None)], synth_ov)
        del ov

    if "zonos" in want:
        print("[zonos]")
        import soundfile as sf
        from importlib.resources import files
        from zonos.conditioning import make_cond_dict
        from zonos.model import Zonos
        from zonos.speaker_cloning import SpeakerEmbeddingLDA
        zn = Zonos.from_pretrained("Zyphra/Zonos-v0.1-transformer", device=dev)
        zn.requires_grad_(False).eval()
        ref_np, sr = sf.read(str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav")), dtype="float32", always_2d=True)
        zn.spk_clone_model = SpeakerEmbeddingLDA(device="cpu")
        spk = zn.make_speaker_embedding(torch.from_numpy(ref_np.T.copy()), sr)

        def synth_zn():
            for i, t in enumerate(texts):
                torch.manual_seed(88000 + i)
                cond = zn.prepare_conditioning(make_cond_dict(text=t, speaker=spk, language="en-us"))
                codes = zn.generate(cond, max_new_tokens=86 * 20, cfg_scale=2.0, progress_bar=False)
                zn.autoencoder.decode(codes)
        run_model("zonos", [("lm", "zonos_en_w4_lm", zn, [r"^backbone"], None),
                            ("heads", "zonos_en_w4_heads", zn, [r"^heads"], None),
                            ("cond", "zonos_en_w4_cond", zn, [r"^prefix_conditioner"], None),
                            ("codec_decoder", "zonos_en_w4_codec", zn.autoencoder.dac, [r"^decoder", r"^quantizer"], None)], synth_zn)
        del zn

    prev = RES / "act_stats.csv"
    if prev.exists():
        done = {r["model"] for r in ROWS}
        for r in csv.DictReader(open(prev)):
            if r["model"] not in done and r["model"] != "supertonic":
                ROWS.append({k: (float(v) if k not in ("model", "component", "run_pc", "source") and v not in ("", None) else v)
                             for k, v in r.items()})
    ws = {(r["model"], r["component"]): r for r in csv.DictReader(open(RES / "weight_stats.csv"))}
    ci = {r["run"]: r for r in csv.DictReader(open(RES / "ci_lv3.csv"))}

    try:
        ar = json.load(open(RES / "act_ranges_internal.json"))
        for comp, key, run in (("vector_estimator", "vector_estimator.onnx", "supertonic_en_w4sim_vector_estimator_nfe8"),
                               ("vocoder", "vocoder.onnx", "supertonic_en_w4sim_vocoder_nfe8"),
                               ("text_encoder", "text_encoder.onnx", "supertonic_en_w4sim_text_encoder_nfe8")):
            if key in ar:
                ROWS.append({"model": "supertonic", "component": comp, "run_pc": run,
                             "width_max_over_median": float(ar[key]["max_over_median"]),
                             "n_modules_seen": int(ar[key]["n_tensors"]), "source": "ORT calibrator, internal tensors"})
    except FileNotFoundError:
        pass
    for r in ROWS:
        w = ws.get((r["model"], r["component"]), {})
        for k in ("rel_err_pc", "rel_err_g128", "crest_p95", "params"):
            r[k] = float(w[k]) if w.get(k) not in (None, "") else None
        c = ci.get(r["run_pc"], {})
        r["d_pc"] = float(c["d_utmos"]) if c.get("d_utmos") not in (None, "") else None
        if r.get("rel_err_pc") is not None and r.get("act_crest_p95") is not None:
            r["err_x_crest"] = r["rel_err_pc"] * r["act_crest_p95"]
        if r.get("rel_err_pc") is not None and r.get("chan_ratio_p95") is not None:
            r["err_x_chan"] = r["rel_err_pc"] * r["chan_ratio_p95"]
    keys = ["model", "component", "params", "n_modules_seen", "act_crest_med", "act_crest_p95", "chan_ratio_med",
            "chan_ratio_p95", "chan_ratio_max", "width_max_over_median", "rel_err_pc", "err_x_crest", "err_x_chan", "d_pc", "run_pc", "source"]
    with open(RES / "act_stats.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in ROWS:
            wr.writerow({k: r.get(k) for k in keys})

    def spearman(xs, ys):
        if len(xs) < 4:
            return float("nan")
        rx = np.argsort(np.argsort(xs)); ry = np.argsort(np.argsort(ys))
        return float(np.corrcoef(rx, ry)[0, 1])

    lines = ["# Activation statistics vs measured 4-bit damage", "",
             f"{len(ROWS)} component cells; calibration = first {args.n} sentences of data/calib_en.txt "
             "(test-disjoint). Spearman rank correlation with the measured per-channel dUTMOS "
             "(a damage predictor correlates negatively):", "", "| statistic | cells | Spearman vs dUTMOS |", "|---|---|---|"]
    for k in ("act_crest_med", "act_crest_p95", "chan_ratio_med", "chan_ratio_p95", "chan_ratio_max",
              "width_max_over_median", "rel_err_pc", "err_x_crest", "err_x_chan"):
        pts = [(r[k], r["d_pc"]) for r in ROWS if r.get(k) is not None and r.get("d_pc") is not None]
        if len(pts) >= 4:
            lines.append(f"| {k} | {len(pts)} | {spearman(np.array([p[0] for p in pts]), np.array([p[1] for p in pts])):+.2f} |")
    lines += ["", "| model | component | act crest p95 | chan ratio p95 | chan ratio max | width max/med | rel err pc | dUTMOS pc |", "|---|---|---|---|---|---|---|---|"]
    f2 = lambda v, nd=2: "" if v is None else f"{v:.{nd}f}"
    for r in sorted(ROWS, key=lambda r: r.get("d_pc") if r.get("d_pc") is not None else 0):
        lines.append(f"| {r['model']} | {r['component']} | {f2(r.get('act_crest_p95'))} | {f2(r.get('chan_ratio_p95'))} | "
                     f"{f2(r.get('chan_ratio_max'), 1)} | {f2(r.get('width_max_over_median'), 1)} | {f2(r.get('rel_err_pc'), 3)} | {f2(r.get('d_pc'))} |")
    (RES / "act_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:18]))
    print(f"wrote {RES/'act_stats.csv'} and .md")


if __name__ == "__main__":
    main()
