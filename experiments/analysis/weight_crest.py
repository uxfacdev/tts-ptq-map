"""Weight crest factor (max/rms) per scale-sharing group, and the 4-bit SQNR it implies."""
import math
import statistics as st
import sys

import torch

G, Q = 128, 7          # group size, 4-bit symmetric grid


def _groups(w: torch.Tensor, scheme: str):
    """Return (per-group max, per-group count) for one scale-sharing scheme."""
    flat = w.reshape(w.shape[0], -1)
    if scheme == "per_tensor":
        return flat.abs().max().reshape(1), torch.tensor([float(flat.numel())])
    if scheme == "per_channel":
        return flat.abs().amax(1), torch.full((flat.shape[0],), float(flat.shape[1]))
    g = int(scheme.split(":")[1])
    n = flat.shape[1]
    pad = (g - n % g) % g
    f2 = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    blocks = f2.reshape(f2.shape[0], -1, g)
    counts = torch.full((blocks.shape[0], blocks.shape[1]), float(g))
    if pad:                                   # last block of each row is short
        counts[:, -1] = float(g - pad)
    return blocks.abs().amax(2).reshape(-1), counts.reshape(-1)


def powers(w: torch.Tensor, scheme: str):
    """Signal and quantization-noise power for one tensor under one scheme."""
    mx, cnt = _groups(w, scheme)
    noise = (cnt * (mx / Q).pow(2) / 12.0).sum().item()
    return w.pow(2).sum().item(), noise


def crests(w: torch.Tensor):
    flat = w.reshape(w.shape[0], -1)
    kt = flat.abs().max().item() / flat.pow(2).mean().sqrt().item()
    kc = (flat.abs().amax(1) / flat.pow(2).mean(1).sqrt().clamp(min=1e-12)).mean().item()
    mx, _ = _groups(w, f"group:{G}")
    rows = flat.shape[0]
    blocks = mx.reshape(rows, -1)
    f2 = torch.nn.functional.pad(flat, (0, (G - flat.shape[1] % G) % G)) if flat.shape[1] % G else flat
    rms = f2.reshape(rows, -1, G).pow(2).mean(2).sqrt().clamp(min=1e-12)
    kg = (blocks / rms).mean().item()
    return kt, kc, kg


def snr(k: float) -> float:
    return 10 * math.log10(12 * Q * Q / (k * k))


def tensors(model):
    for name, mod in model.named_modules():
        W = mod._parameters.get("weight") if hasattr(mod, "_parameters") else None
        if isinstance(W, torch.Tensor) and W.dim() >= 2:
            yield name, W.detach().float()


def load(tag):
    if tag == "mms":
        from transformers import VitsModel
        return "MMS-TTS (VITS, English)", VitsModel.from_pretrained("facebook/mms-tts-eng"), [
            ("text_encoder", "text encoder"), ("flow", "flow"),
            ("duration_predictor", "duration predictor"),
            ("decoder", "decoder (HiFi-GAN)")]
    if tag == "kokoro":
        from kokoro import KModel
        m = KModel(repo_id="hexgrad/Kokoro-82M")
        return "Kokoro-82M (feedforward)", m, [
            ("bert", "text encoder (BERT)"), ("predictor", "duration / prosody"),
            ("text_encoder", "text encoder"), ("decoder", "decoder (ISTFTNet)")]
    raise SystemExit(f"unknown model {tag}")


def report(tag):
    title, model, comps = load(tag)
    rows = [(n, w.numel(), *crests(w)) for n, w in tensors(model)]
    print(f"\n{title}: {len(rows)} weight tensors, {sum(r[1] for r in rows)/1e6:.1f}M weights")
    for lab, i in [("per-tensor", 2), ("per-channel", 3), ("group:128", 4)]:
        v = sorted(r[i] for r in rows)
        med, mean = st.median(v), st.mean(v)
        print(f"  {lab:11s} kappa median {med:5.2f} mean {mean:5.2f} p95 {v[int(0.95*len(v))]:6.2f}"
              f"  -> W4 SQNR {snr(med):5.1f} dB (median), {snr(mean):5.1f} dB (mean)")
    print("  energy-weighted SQNR over all weights (the quantity that matters):")
    named = list(tensors(model))
    for scheme in ["per_tensor", "per_channel", "group:256", "group:128", "group:64", "group:32"]:
        sig = noi = 0.0
        for _, w in named:
            a, b = powers(w, scheme); sig += a; noi += b
        print(f"    {scheme:12s} {10*math.log10(sig/noi):5.1f} dB")
    print("  by component (per-channel scales):")
    for pre, lab in comps:
        sel = [(n, w) for n, w in named if n.startswith(pre)]
        if not sel:
            continue
        v = [r[3] for r in rows if r[0].startswith(pre)]
        sig = noi = 0.0
        for _, w in sel:
            a, b = powers(w, "per_channel"); sig += a; noi += b
        print(f"    {lab:22s} n={len(sel):3d}  kappa {st.median(v):5.2f}  SQNR {10*math.log10(sig/noi):5.1f} dB")


if __name__ == "__main__":
    for tag in (sys.argv[1:] or ["mms"]):
        report(tag)
