"""StyleTTS 2 (LJSpeech, MIT) runner: the feedforward design Kokoro descends from - text encoder + PL-BERT, a style vector sampled by a small diffusion model (5 steps, on a 256-d vector, not on audio), a"""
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

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.rtn import apply_rtn
from lib.torch_actq import add_act_args, apply_act_roots  # noqa: E402 (lane 8)  # noqa: E402
from lib.runmeta import UttTimer, load_sentences, write_run_meta  # noqa: E402

REPO = Path(os.environ.get("STYLETTS2_REPO", "/work/third_party/StyleTTS2"))
SEED_BASE = 88000
SR = 24000
HF_REPO = "yl4579/StyleTTS2-LJSpeech"
ROOT_KEYS = ["text_encoder", "bert", "bert_encoder", "predictor", "diffusion", "decoder"]
SCOPES = {
    "text_encoder": ["text_encoder"],
    "bert": ["bert", "bert_encoder"],
    "predictor": ["predictor"],
    "diffusion": ["diffusion"],
    "decoder": ["decoder"],
    "nodecoder": ["text_encoder", "bert", "bert_encoder", "predictor", "diffusion"],
    "all": ROOT_KEYS,
}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items()
            if k not in ("quantized_modules", "skipped_modules", "weight_norm_stripped")}


def quantize(model, scope: str, bits: int, scheme: str) -> dict:
    subs = {k: apply_rtn(model[k], bits=bits, scheme=scheme) for k in SCOPES[scope]}
    return {
        "scope": scope, "bits": bits, "scheme": scheme,
        "n_modules_quantized": sum(r["n_modules_quantized"] for r in subs.values()),
        "quant_params": sum(r["quant_params"] for r in subs.values()),
        "n_weight_norm_stripped": sum(r.get("n_weight_norm_stripped", 0) for r in subs.values()),
        "quantized_modules": [f"{k}:{m}" for k, r in subs.items() for m in r["quantized_modules"]],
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
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--diffusion-steps", type=int, default=5)
    ap.add_argument("--embedding-scale", type=float, default=1.0)
    add_act_args(ap)
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve()

    os.environ.setdefault("NLTK_DATA", str(Path.home() / ".cache" / "nltk_data"))
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", download_dir=os.environ["NLTK_DATA"], quiet=True)
    from nltk.tokenize import word_tokenize
    import phonemizer
    import torchaudio
    import yaml
    from huggingface_hub import hf_hub_download

    _orig_load = torch.load

    def _load(*a, **k):
        k.setdefault("weights_only", False)
        return _orig_load(*a, **k)
    torch.load = _load
    sys.path.insert(0, str(REPO)); os.chdir(REPO)     # repo-relative Utils/ paths
    from models import build_model, load_ASR_models, load_F0_models  # noqa: E402
    from Modules.diffusion.sampler import ADPM2Sampler, DiffusionSampler, KarrasSchedule  # noqa: E402
    from text_utils import TextCleaner  # noqa: E402
    from utils import recursive_munch  # noqa: E402
    from Utils.PLBERT.util import load_plbert  # noqa: E402

    dev = args.device
    t0 = time.time()
    cfg_path = hf_hub_download(HF_REPO, "Models/LJSpeech/config.yml")
    ckpt_path = hf_hub_download(HF_REPO, "Models/LJSpeech/epoch_2nd_00100.pth")
    config = yaml.safe_load(open(cfg_path))
    text_aligner = load_ASR_models(config.get("ASR_path"), config.get("ASR_config"))
    pitch_extractor = load_F0_models(config.get("F0_path"))
    plbert = load_plbert(config.get("PLBERT_dir"))
    model = build_model(recursive_munch(config["model_params"]), text_aligner, pitch_extractor, plbert)
    params = torch.load(ckpt_path, map_location="cpu", weights_only=False)["net"]
    for key in model:
        if key in params:
            try:
                model[key].load_state_dict(params[key])
            except Exception:
                from collections import OrderedDict
                model[key].load_state_dict(OrderedDict((k[7:], v) for k, v in params[key].items()), strict=False)
    for key in model:
        model[key].eval(); model[key].to(dev)
    sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                               sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)
    phon = phonemizer.backend.EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
    cleaner = TextCleaner()
    load_s = time.time() - t0

    quant_report = None
    if args.quant == "mixed":
        if not args.mixed_spec:
            ap.error("--quant mixed requires --mixed-spec")
        parts = []
        for kv in args.mixed_spec.split(","):
            sc, b = kv.split("=")
            parts.append(quantize(model, sc, int(b), args.scheme))
        quant_report = {
            "mode": "mixed", "spec": args.mixed_spec, "scheme": args.scheme,
            "n_modules_quantized": sum(p["n_modules_quantized"] for p in parts),
            "quant_params": sum(p["quant_params"] for p in parts),
            "n_weight_norm_stripped": sum(p["n_weight_norm_stripped"] for p in parts),
            "quantized_modules": [m for p in parts for m in p["quantized_modules"]],
            "per_scope": {p["scope"]: {k: v for k, v in p.items() if k != "quantized_modules"} for p in parts},
        }
    elif args.quant != "none":
        quant_report = quantize(model, args.scope, int(args.quant[1]), args.scheme)
    if quant_report:
        print(f"[quant] {args.quant} scope={args.scope if args.quant != 'mixed' else args.mixed_spec} "
              f"-> {quant_report['n_modules_quantized']} modules, "
              f"{quant_report['quant_params']/1e6:.1f}M params, weight-norm stripped on "
              f"{quant_report['n_weight_norm_stripped']}")

    def length_to_mask(lengths):
        mask = torch.arange(lengths.max()).unsqueeze(0).expand(lengths.shape[0], -1).type_as(lengths)
        return torch.gt(mask + 1, lengths.unsqueeze(1))

    def infer(text: str, noise: torch.Tensor) -> np.ndarray:
        text = text.strip().replace('"', "")
        ps = " ".join(word_tokenize(phon.phonemize([text])[0]))
        tokens = cleaner(ps); tokens.insert(0, 0)
        tokens = torch.LongTensor(tokens).to(dev).unsqueeze(0)
        with torch.no_grad():
            input_lengths = torch.LongTensor([tokens.shape[-1]]).to(dev)
            text_mask = length_to_mask(input_lengths).to(dev)
            t_en = model.text_encoder(tokens, input_lengths, text_mask)
            bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
            d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
            s_pred = sampler(noise, embedding=bert_dur[0].unsqueeze(0), num_steps=args.diffusion_steps,
                             embedding_scale=args.embedding_scale).squeeze(0)
            s, ref = s_pred[:, 128:], s_pred[:, :128]
            d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            x, _ = model.predictor.lstm(d)
            duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1)
            pred_dur = torch.round(duration.squeeze()).clamp(min=1)
            pred_dur[-1] += 5
            aln = torch.zeros(input_lengths, int(pred_dur.sum().data))
            c = 0
            for i in range(aln.size(0)):
                aln[i, c:c + int(pred_dur[i].data)] = 1; c += int(pred_dur[i].data)
            aln = aln.unsqueeze(0).to(dev)
            en = d.transpose(-1, -2) @ aln
            F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
            out = model.decoder(t_en @ aln, F0_pred, N_pred, ref.squeeze().unsqueeze(0))
        return out.squeeze().float().cpu().numpy()

    (outdir / "wav").mkdir(parents=True, exist_ok=True)
    act_report = apply_act_roots({k: model[k] for k in ROOT_KEYS}, args)   # after the weights are quantized
    utts = []
    for i, row in enumerate(load_sentences(str(EXP / args.sentences) if not Path(args.sentences).is_absolute() else args.sentences, args.limit)):
        torch.manual_seed(args.seed_base + i)
        noise = torch.randn(1, 1, 256).to(dev)
        with UttTimer() as t:
            waveform = infer(row["text"], noise)
        wav_path = outdir / "wav" / f"{row['id']}.wav"
        sf.write(str(wav_path), waveform, SR)
        utts.append({
            "id": row["id"], "text": row["text"], "lang": "en",
            "gen_s": round(t.dt, 3),
            "audio_s": round(len(waveform) / SR, 3),
            "rtf": round(t.dt / max(len(waveform) / SR, 1e-9), 3),
        })
        print(f"  {row['id']} {utts[-1]['audio_s']}s audio in {utts[-1]['gen_s']}s (rtf {utts[-1]['rtf']})")

    write_run_meta(outdir, {
        "act_report": act_report,
        "model": "styletts2-ljspeech", "model_id": HF_REPO, "runner": "run_styletts2",
        "lang": "en", "quant": args.quant, "scheme": args.scheme,
        "scope": ("mixed:" + args.mixed_spec) if args.quant == "mixed" else args.scope,
        "device": dev, "dtype": "float32", "sample_rate": SR,
        "diffusion_steps": args.diffusion_steps, "embedding_scale": args.embedding_scale,
        "load_s": round(load_s, 2), "seed_base": args.seed_base,
        "quant_report": {k: v for k, v in quant_report.items() if k != "quantized_modules"} if quant_report else None,
    }, utts)
    if quant_report:
        (outdir / "quant_report.json").write_text(json.dumps(quant_report, indent=1))


if __name__ == "__main__":
    main()
