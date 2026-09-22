#!/usr/bin/env python
"""Per-component weight statistics vs measured 4-bit damage."""
from __future__ import annotations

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
from lib.rtn import QUANT_TYPES, _out_channel_dim, rtn_quantize_tensor, strip_weight_norm  # noqa: E402

RES = EXP / "results"
BITS = 4


# --------------------------------------------------------------------------- stats
def tensor_stats(w: torch.Tensor, ch_dim: int) -> dict:
    """Quantization errors and per-channel outlier statistics of one weight."""
    w = w.detach().float().cpu()
    out = {}
    sq = float((w * w).sum())
    for scheme, key in (("per_tensor", "pt"), ("per_channel", "pc"), ("group:128", "g128")):
        q = rtn_quantize_tensor(w, bits=BITS, scheme=scheme, ch_dim=ch_dim)
        out["err_" + key] = float(((w - q) ** 2).sum())
    out["sq"] = sq
    wm = w.movedim(ch_dim, 0).reshape(w.shape[ch_dim], -1)
    rms = wm.pow(2).mean(dim=1).sqrt().clamp(min=1e-12)
    crest = wm.abs().amax(dim=1) / rms
    centered = wm - wm.mean(dim=1, keepdim=True)
    var = centered.pow(2).mean(dim=1).clamp(min=1e-24)
    kurt = centered.pow(4).mean(dim=1) / (var * var) - 3.0
    out["crest"] = crest.numpy()
    out["kurt"] = kurt.numpy()
    out["numel"] = w.numel()
    return out


def summarize(parts: list[dict]) -> dict:
    if not parts:
        return {}
    sq = sum(p["sq"] for p in parts)
    res = {}
    for key in ("pt", "pc", "g128"):
        res["rel_err_" + key] = math.sqrt(sum(p["err_" + key] for p in parts) / max(sq, 1e-30))
    res["rescue_ratio"] = res["rel_err_g128"] / max(res["rel_err_pc"], 1e-12)
    crest = np.concatenate([p["crest"] for p in parts]); kurt = np.concatenate([p["kurt"] for p in parts])
    res["crest_med"] = float(np.median(crest)); res["crest_p95"] = float(np.percentile(crest, 95))
    res["kurt_med"] = float(np.median(kurt)); res["kurt_p95"] = float(np.percentile(kurt, 95))
    res["params"] = int(sum(p["numel"] for p in parts)); res["n_modules"] = len(parts)
    return res


def torch_component(model: nn.Module, include=None, exclude=None) -> dict:
    inc = [re.compile(p) for p in include] if include else None
    exc = [re.compile(p) for p in exclude] if exclude else []
    parts = []
    for name, m in model.named_modules():
        if not isinstance(m, QUANT_TYPES):
            continue
        if inc is not None and not any(p.search(name) for p in inc):
            continue
        if any(p.search(name) for p in exc):
            continue
        strip_weight_norm(m)
        parts.append(tensor_stats(m.weight, _out_channel_dim(m)))
    return summarize(parts)


def onnx_component(path: Path) -> dict:
    import onnx
    from onnx import numpy_helper
    from lib.onnx_rtn import WEIGHT_OPS
    m = onnx.load(str(path))
    inits = {t.name: t for t in m.graph.initializer}
    parts = []
    for node in m.graph.node:
        if node.op_type not in WEIGHT_OPS:
            continue
        wname = node.input[1] if len(node.input) > 1 else None
        if wname not in inits:
            continue
        w = torch.from_numpy(numpy_helper.to_array(inits[wname]).astype(np.float32))
        if w.ndim < 2:
            continue
        ch_dim = 1 if node.op_type in ("MatMul",) else (1 if node.op_type == "ConvTranspose" else 0)
        parts.append(tensor_stats(w, ch_dim))
    return summarize(parts)


CELLS: list[tuple[str, str, str, str | None]] = []


def measured(run: str | None):
    if not run:
        return None
    ci = measured.ci
    r = ci.get(run)
    if not r or r.get("d_utmos") in (None, ""):
        return None
    return float(r["d_utmos"])


measured.ci = {r["run"]: r for r in csv.DictReader(open(RES / "ci_lv3.csv"))}


def add(model, comp, run_pc, run_g=None, stats=None):
    row = {"model": model, "component": comp, "run_pc": run_pc,
           "d_pc": measured(run_pc), "d_g128": measured(run_g)}
    row.update(stats or {})
    CELLS.append(row)
    print(f"  {model:11s} {comp:16s} d_pc={row['d_pc']}  rel_err_pc={row.get('rel_err_pc', float('nan')):.4f} "
          f"g128={row.get('rel_err_g128', float('nan')):.4f} crest_med={row.get('crest_med', float('nan')):.2f}")


def main() -> None:
    print("[supertonic] ONNX components")
    st = Path.home() / ".cache" / "supertonic3" / "onnx"
    for comp, run in (("text_encoder", "supertonic_en_w4sim_text_encoder_nfe8"),
                      ("duration_predictor", "supertonic_en_w4sim_duration_predictor_nfe8"),
                      ("vector_estimator", "supertonic_en_w4sim_vector_estimator_nfe8"),
                      ("vocoder", "supertonic_en_w4sim_vocoder_nfe8")):
        add("supertonic", comp, run, "supertonic_en_w4sim_vocoder_nfe8_g128" if comp == "vocoder" else None,
            onnx_component(st / f"{comp}.onnx"))

    print("[kokoro]")
    from kokoro import KPipeline
    kk = KPipeline(lang_code="a", device="cpu").model
    for comp, inc, exc, run, rung in (("text", [r"^bert", r"^bert_encoder", r"^text_encoder"], None, "kokoro_en_w4_text_r6k", None),
                                      ("predictor", [r"^predictor"], None, "kokoro_en_w4_predictor_r6k", None),
                                      ("decoder", [r"^decoder"], None, "kokoro_en_w4_decoder_r6k", "kokoro_en_w4_decoder_g128_r6k")):
        add("kokoro", comp, run, rung, torch_component(kk, inc, exc))
    del kk

    print("[mms-tts-eng]")
    from transformers import VitsModel
    mm = VitsModel.from_pretrained("facebook/mms-tts-eng")
    for comp, inc, run, rung in (("text_encoder", [r"^text_encoder"], "mms_en_w4_text_encoder", None),
                                 ("flow", [r"^flow"], "mms_en_w4_flow", None),
                                 ("duration", [r"^duration_predictor"], "mms_en_w4_duration", None),
                                 ("decoder", [r"^decoder"], "mms_en_w4_decoder", "mms_en_w4_decoder_g128")):
        add("mms_en", comp, run, rung, torch_component(mm, inc, [r"^posterior_encoder"]))
    del mm

    print("[f5-tts]")
    from f5_tts.api import F5TTS
    f5 = F5TTS(model="F5TTS_v1_Base", device="cpu")
    dit, voc = f5.ema_model, f5.vocoder
    for comp, root, inc, run, rung in (("attn", dit, [r"attn"], "f5_en_w4_attn_nfe32", None),
                                       ("ffn", dit, [r"ff"], "f5_en_w4_ffn_nfe32", None),
                                       ("text_embed", dit, [r"text_embed"], "f5_en_w4_textembed_nfe32", None),
                                       ("dit", dit, [r"transformer_blocks"], "f5_en_w4_dit_nfe32", "f5_en_w4_dit_nfe32_g128"),
                                       ("vocoder", voc, None, "f5_en_w4_vocoder_nfe32", "f5_en_w4_vocoder_nfe32_g128")):
        add("f5", comp, run, rung, torch_component(root, inc))
    del f5, dit, voc

    print("[omnivoice]")
    from omnivoice import OmniVoice
    ov = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    for comp, inc, run, rung in (("lm", [r"^llm"], "omnivoice_en_w4_lm_nfe32_cuda", "omnivoice_en_w4g128_lm_nfe32_cuda"),
                                 ("token_head", [r"^audio_heads"], "omnivoice_en_w4_proj_nfe32_cuda", "omnivoice_en_w4g128_proj_nfe32_cuda"),
                                 ("codec_decoder", [r"^audio_tokenizer\.(acoustic_decoder|fc2|quantizer)(\.|$)"], "omnivoice_en_w4_codec_nfe32_cuda", "omnivoice_en_w4g128_codec_nfe32_cuda")):
        add("omnivoice", comp, run, rung, torch_component(ov, inc))
    del ov

    print("[zonos]")
    from zonos.model import Zonos
    zn = Zonos.from_pretrained("Zyphra/Zonos-v0.1-transformer", device="cpu")
    for comp, root, inc, run, rung in (("lm", zn, [r"^backbone"], "zonos_en_w4_lm", None),
                                       ("heads", zn, [r"^heads"], "zonos_en_w4_heads", None),
                                       ("cond", zn, [r"^prefix_conditioner"], "zonos_en_w4_cond", None),
                                       ("codec_decoder", zn.autoencoder.dac, [r"^decoder", r"^quantizer"], "zonos_en_w4_codec", "zonos_en_w4_codec_g128")):
        add("zonos", comp, run, rung, torch_component(root, inc))

    # ----------------------------------------------------------------- write + correlate
    keys = ["model", "component", "params", "n_modules", "rel_err_pt", "rel_err_pc", "rel_err_g128",
            "rescue_ratio", "crest_med", "crest_p95", "kurt_med", "kurt_p95", "d_pc", "d_g128", "run_pc"]
    with open(RES / "weight_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in CELLS:
            w.writerow({k: r.get(k) for k in keys})

    def spearman(xs, ys):
        n = len(xs)
        if n < 4:
            return float("nan")
        rx = np.argsort(np.argsort(xs)); ry = np.argsort(np.argsort(ys))
        return float(np.corrcoef(rx, ry)[0, 1])

    valid = [r for r in CELLS if r.get("d_pc") is not None and r.get("rel_err_pc") is not None]
    d = np.array([r["d_pc"] for r in valid])
    lines = ["# Weight statistics vs measured 4-bit damage", "",
             f"{len(valid)} component cells with a measured per-channel 4-bit dUTMOS (ci_lv3). "
             "Statistics are computed on the component's quantizable weights alone, with no synthesis. "
             "Spearman rank correlation with the measured damage (more negative dUTMOS = more damage, "
             "so a predictor of damage correlates NEGATIVELY with dUTMOS):", ""]
    lines.append("| statistic | Spearman vs dUTMOS (per-channel) |")
    lines.append("|---|---|")
    for k in ("rel_err_pc", "rel_err_pt", "rel_err_g128", "rescue_ratio", "crest_med", "crest_p95", "kurt_med", "kurt_p95", "params"):
        x = np.array([r[k] for r in valid], dtype=float)
        lines.append(f"| {k} | {spearman(x, d):+.2f} |")
    lines += ["", "| model | component | params | rel err pc | rel err g128 | rescue ratio | crest med | crest p95 | kurt med | dUTMOS pc | dUTMOS g128 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(CELLS, key=lambda r: (r["d_pc"] if r["d_pc"] is not None else 0)):
        f2 = lambda v, nd=3: "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"
        lines.append(f"| {r['model']} | {r['component']} | {r.get('params', 0)/1e6:.1f}M | {f2(r.get('rel_err_pc'))} | "
                     f"{f2(r.get('rel_err_g128'))} | {f2(r.get('rescue_ratio'), 2)} | {f2(r.get('crest_med'), 2)} | "
                     f"{f2(r.get('crest_p95'), 1)} | {f2(r.get('kurt_med'), 1)} | {f2(r['d_pc'], 2)} | {f2(r['d_g128'], 2)} |")
    (RES / "weight_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))
    print(f"wrote {RES/'weight_stats.csv'} and .md")


if __name__ == "__main__":
    main()
