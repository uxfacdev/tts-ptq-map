#!/usr/bin/env python3
"""Build the v2 listening test: one self-contained HTML page for 10+ listeners, about 25 minutes, English only, blind."""
from __future__ import annotations

import base64
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "runs" / "listening_test_v2"
SEED = 20260918

# sentence pool: 3.5 - 8 s on every model, plain text (no abbreviations)
POOL = ["s002", "s036", "s068", "s074", "s146", "s196"]

# (model, [(condition run, short private label)]); the first row is fp
MODELS = [
    ("Supertonic", [
        ("supertonic_en_fp32_all_nfe8_r6k", "fp32"),
        ("supertonic_en_w4sim_novoc_g128_nfe8_r6k", "recipe W4 g128, vocoder fp"),
        ("supertonic_en_w4nbits_novoc_nfe8_r6k", "real int4 MatMulNBits, vocoder fp"),
        ("supertonic_en_dyn8_novoc_nfe8_r6k", "real int8, vocoder fp"),
        ("supertonic_en_w4sim_all_nfe8_r6k", "W4 all (collapse)"),
    ]),
    ("OmniVoice", [
        ("omnivoice_en_fp16_all_nfe32_cuda", "fp16"),
        ("omnivoice_en_mixed_lm4head8_g128_nfe32_cuda", "recipe LM W4 g128, head W8"),
        ("omnivoice_en_int4wo_lm_nfe32_cuda", "real int4 LM"),
        ("omnivoice_en_w4g128_all_nfe32_cuda", "W4 g128 all"),
        ("omnivoice_en_w4_all_nfe32_cuda", "W4 per-channel all"),
    ]),
    ("Kokoro", [
        ("kokoro_en_fp32_all", "fp32"),
        ("kokoro_en_dyn8_all", "real int8 all"),
        ("kokoro_en_w4_all_g128", "W4 g128 all"),
    ]),
    ("F5-TTS", [
        ("f5_en_fp32_all_nfe32", "fp32"),
        ("f5_en_w4_vocoder_gptq_g128_nfe32", "vocoder W4 g128 GPTQ"),
        ("f5_en_w4_vocoder_nfe32", "vocoder W4 per-channel"),
        ("f5_en_w4_all_nfe32", "W4 all"),
    ]),
    ("Kyutai", [
        ("kyutai_en_fp_all", "fp"),
        ("kyutai_en_w4_depformer_gptq_g128", "depth transformer W4 g128 GPTQ"),
        ("kyutai_en_mixed_dep8codec8", "recipe depth transformer and codec W8"),
        ("kyutai_en_w4_depformer", "depth transformer W4 (collapse)"),
    ]),
    ("Chatterbox", [
        ("chatterbox_en_fp_all", "fp"),
        ("chatterbox_en_mixed_t3-4_s3gen8", "recipe T3 W4, S3Gen W8"),
        ("chatterbox_en_w4_flow", "flow decoder W4"),
        ("chatterbox_en_w4_all", "W4 all (collapse)"),
    ]),
    ("VoxCPM", [
        ("voxcpm_en_fp_all", "fp"),
        ("voxcpm_en_mixed_lm4g128_dit8_vae8", "recipe DiT and VAE W8, rest W4 g128"),
        ("voxcpm_en_w4_dit_gptq_g128", "DiT W4 g128 GPTQ"),
        ("voxcpm_en_w4_dit", "DiT W4 (collapse)"),
    ]),
    ("Orpheus", [
        ("orpheus_en_fp_all", "fp"),
        ("orpheus_en_int4wo_compiled", "real int4 LM"),
        ("orpheus_en_w4_all", "W4 all"),
    ]),
]

PAIRS = [
    ("Supertonic", "supertonic_en_w4sim_novoc_g128_nfe8_r6k"),
    ("Supertonic", "supertonic_en_w4nbits_novoc_nfe8_r6k"),
    ("OmniVoice", "omnivoice_en_mixed_lm4head8_g128_nfe32_cuda"),
    ("OmniVoice", "omnivoice_en_int4wo_lm_nfe32_cuda"),
    ("Kokoro", "kokoro_en_dyn8_all"),
    ("F5-TTS", "f5_en_w4_vocoder_gptq_g128_nfe32"),
    ("Kyutai", "kyutai_en_w4_depformer_gptq_g128"),
    ("Chatterbox", "chatterbox_en_mixed_t3-4_s3gen8"),
    ("VoxCPM", "voxcpm_en_mixed_lm4g128_dit8_vae8"),
    ("Orpheus", "orpheus_en_int4wo_compiled"),
]
N_MOS_SENT, N_PAIR_SENT, N_REPEATS = 3, 2, 2


def encode(wav: Path, mp3: Path) -> None:
    if mp3.exists():
        return
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav),
                    "-af", "loudnorm=I=-23:TP=-2:LRA=11", "-codec:a", "libmp3lame", "-b:a", "128k", str(mp3)], check=True)


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mp3").mkdir(exist_ok=True)
    texts = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(EXP / "runs" / MODELS[0][1][0][0] / "utts.jsonl")}
    clips: dict[str, dict] = {}     # clip id -> {run, sent, model, label}
    utmos: dict[str, float] = {}

    def clip_id(run: str, sent: str) -> str:
        key = f"{run}|{sent}"
        for cid, c in clips.items():
            if c["run"] == run and c["sent"] == sent:
                return cid
        cid = f"c{len(clips) + 1:03d}"
        clips[cid] = {"run": run, "sent": sent}
        return cid

    mos_items, pair_items = [], []
    for mi, (model, conds) in enumerate(MODELS):
        sents = [POOL[(mi * N_MOS_SENT + k) % len(POOL)] for k in range(N_MOS_SENT)]
        for run, label in conds:
            for s in sents:
                cid = clip_id(run, s)
                clips[cid].update({"model": model, "label": label, "fp": run == conds[0][0]})
                mos_items.append(cid)
    for model, cand in PAIRS:
        conds = dict((m, c) for m, c in MODELS)[model]
        fp = conds[0][0]
        mi = [m for m, _ in MODELS].index(model)
        used = {POOL[(mi * N_MOS_SENT + k) % len(POOL)] for k in range(N_MOS_SENT)}
        sents = [s for s in POOL if s not in used][:N_PAIR_SENT]
        for s in sents:
            a, b = clip_id(fp, s), clip_id(cand, s)
            for c, run, is_fp in ((a, fp, True), (b, cand, False)):
                clips[c].setdefault("model", model)
                clips[c].setdefault("label", dict(conds)[run])
                clips[c].setdefault("fp", is_fp)
            pair_items.append({"id": f"p{len(pair_items) + 1:02d}", "fp": a, "cand": b, "sent": s})
    repeats = rng.sample(mos_items, N_REPEATS)

    # per-clip UTMOS for the manifest (analysis reads it from here)
    for cid, c in clips.items():
        p = EXP / "runs" / c["run"] / "eval_utts_lv3.jsonl"
        for l in open(p):
            j = json.loads(l)
            if j["id"] == c["sent"]:
                utmos[cid] = j["utmos"]
                break

    # encode and embed
    audio = {}
    for cid, c in clips.items():
        wav = EXP / "runs" / c["run"] / "wav" / f"{c['sent']}.wav"
        mp3 = OUT / "mp3" / f"{cid}.mp3"
        encode(wav, mp3)
        audio[cid] = "data:audio/mpeg;base64," + base64.b64encode(mp3.read_bytes()).decode()
    total_mb = sum(len(v) for v in audio.values()) / 1e6
    print(f"{len(clips)} clips, {len(mos_items)} MOS items + {N_REPEATS} repeats, {len(pair_items)} pairs, audio {total_mb:.1f} MB base64")

    manifest = {
        "seed": SEED, "pool": POOL, "n_mos_sentences": N_MOS_SENT, "n_pair_sentences": N_PAIR_SENT,
        "clips": {cid: {**c, "utmos": utmos.get(cid)} for cid, c in clips.items()},
        "mos_items": mos_items, "repeats": repeats, "pairs": pair_items,
        "encoding": "ffmpeg loudnorm I=-23 TP=-2 LRA=11, libmp3lame 128k, native sample rate",
        "texts": {s: texts[s] for s in POOL},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.copy(OUT / "manifest.json", EXP / "results" / "listening_test_v2_manifest.json")

    page = {"mos": mos_items + repeats, "pairs": [{"id": p["id"], "a": p["fp"], "b": p["cand"]} for p in pair_items],
            "texts": {cid: texts[c["sent"]] for cid, c in clips.items()}, "audio": audio,
            "n_mos": len(mos_items) + N_REPEATS, "n_pairs": len(pair_items)}
    html = (Path(__file__).parent / "listening_test_template.html").read_text()
    html = html.replace("/*__DATA__*/", "const DATA = " + json.dumps(page) + ";")
    (OUT / "listening_test.html").write_text(html)
    print(f"-> {OUT / 'listening_test.html'} ({(OUT / 'listening_test.html').stat().st_size / 1e6:.1f} MB), manifest -> results/listening_test_v2_manifest.json")


if __name__ == "__main__":
    main()
