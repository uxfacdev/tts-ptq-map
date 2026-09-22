#!/usr/bin/env python
"""Lane 4: two more naturalness proxies next to UTMOS."""
from __future__ import annotations

import argparse
import csv
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
NISQA = Path("/work/third_party/NISQA") if Path("/work/third_party/NISQA").exists() else Path.home() / "pyprj/third_party/NISQA"


def dnsmos_run(run: str) -> dict:
    """DNSMOS per clip."""
    import librosa
    import onnxruntime as ort
    import soundfile as sf
    if not getattr(ort, "_capped", False):
        _Orig = ort.InferenceSession

        class _Capped(_Orig):
            def __init__(self, path, sess_options=None, **kw):
                so = sess_options or ort.SessionOptions()
                so.intra_op_num_threads, so.inter_op_num_threads = int(os.environ.get("DNSMOS_THREADS", "4")), 1
                super().__init__(path, so, **kw)
        ort.InferenceSession = _Capped
        ort._capped = True
    from speechmos import dnsmos
    out = {}
    for w in sorted((EXP / "runs" / run / "wav").glob("*.wav")):
        x, sr = sf.read(str(w))
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = x.astype("float32")
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        x = np.clip(x, -1.0, 1.0)
        r = dnsmos.run(x, sr=16000)
        out[w.stem] = {"dns_ovrl": float(r["ovrl_mos"]), "dns_sig": float(r["sig_mos"]),
                       "dns_bak": float(r["bak_mos"]), "dns_p808": float(r["p808_mos"])}
    return out


NISQA_MIN_S = 1.0
NISQA_MAX_S = 55.0


def nisqa_run(run: str, device: str) -> dict:
    """NISQA-TTS per clip via the repo's run_predict.py (predict_dir)."""
    import soundfile as sf
    outdir = EXP / "runs" / "_proxies" / run
    outdir.mkdir(parents=True, exist_ok=True)
    wavdir = EXP / "runs" / run / "wav"
    odd = [w for w in sorted(wavdir.glob("*.wav")) if not NISQA_MIN_S <= sf.info(str(w)).duration <= NISQA_MAX_S]
    if odd:
        staged = outdir / "wav_padded"
        staged.mkdir(exist_ok=True)
        for w in sorted(wavdir.glob("*.wav")):
            dst = staged / w.name
            if w in odd:
                x, sr = sf.read(str(w))
                if len(x) > NISQA_MAX_S * sr:
                    x = x[: int(NISQA_MAX_S * sr)]   # the first 55 s of a runaway clip
                pad = max(int(NISQA_MIN_S * sr) - len(x), 0)
                sf.write(str(dst), np.pad(x, (0, pad) if x.ndim == 1 else ((0, pad), (0, 0))), sr)
            elif not dst.exists():
                dst.symlink_to(w.resolve())
        wavdir = staged
    env = dict(os.environ)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable, "run_predict.py", "--mode", "predict_dir", "--pretrained_model", "weights/nisqa_tts.tar",
                    "--data_dir", str(wavdir), "--num_workers", "0", "--bs", "40",
                    "--output_dir", str(outdir)], cwd=NISQA, check=True, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {}
    for r in csv.DictReader(open(outdir / "NISQA_results.csv")):
        out[Path(r["deg"]).stem] = {"nisqa_tts": float(r["mos_pred"])}
    return out


def score_run(run: str, device: str, force: bool = False) -> Path:
    p = EXP / "runs" / run / "proxies.jsonl"
    if p.exists() and not force:
        return p
    d = dnsmos_run(run)
    n = nisqa_run(run, device)
    with open(p, "w") as f:
        for uid in sorted(d):
            f.write(json.dumps({"id": uid, **d[uid], **n.get(uid, {})}) + "\n")
    return p


def load(run: str) -> dict[str, dict]:
    p = EXP / "runs" / run / "proxies.jsonl"
    if not p.exists():
        return {}
    return {j["id"]: j for j in (json.loads(l) for l in open(p))}


def utmos(run: str, suffix: str) -> dict[str, float]:
    p = EXP / "runs" / run / f"eval_utts{suffix}.jsonl"
    if not p.exists():
        return {}
    return {j["id"]: j["utmos"] for j in (json.loads(l) for l in open(p))}


def paired(a: dict, b: dict, key: str, boot: int, rng) -> tuple[float, float, float, int]:
    ids = sorted(set(a) & set(b))
    if not ids:
        return float("nan"), float("nan"), float("nan"), 0
    d = np.array([a[i][key] - b[i][key] for i in ids])
    m = d.mean()
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)])
    return float(m), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_lv3")
    ap.add_argument("--only", default=None, help="comma list of runs")
    ap.add_argument("--nisqa-device", default="cuda")
    ap.add_argument("--workers", type=int, default=6, help="DNSMOS processes (2 threads each)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    ci = {r["run"]: r for r in csv.DictReader(open(EXP / "results" / f"ci{args.suffix}.csv"))}
    runs = args.only.split(",") if args.only else sorted(ci)
    runs = [r for r in runs if (EXP / "runs" / r / "wav").is_dir()]
    if not args.aggregate_only:
        todo = [r for r in runs if not (EXP / "runs" / r / "proxies.jsonl").exists()]
        print(f"[proxies] {len(todo)} runs to score ({len(runs) - len(todo)} done)", flush=True)
        # DNSMOS in parallel processes, NISQA sequentially on the chosen device
        with ProcessPoolExecutor(args.workers) as ex:
            dns = {r: ex.submit(dnsmos_run, r) for r in todo}
            failed = []
            for i, r in enumerate(todo):
                try:
                    n = nisqa_run(r, args.nisqa_device)
                    d = dns[r].result()
                except Exception as e:
                    failed.append(r)
                    print(f"[proxies] FAILED {r}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    continue
                with open(EXP / "runs" / r / "proxies.jsonl", "w") as f:
                    for uid in sorted(d):
                        f.write(json.dumps({"id": uid, **d[uid], **n.get(uid, {})}) + "\n")
                print(f"[proxies] {i + 1}/{len(todo)} {r}", flush=True)
            if failed:
                print(f"[proxies] {len(failed)} failed: {' '.join(failed)}", flush=True)
    # aggregate
    rng = np.random.default_rng(20260815)
    rows = []
    for r in runs:
        me, ref = load(r), load(ci[r]["ref"]) if ci[r].get("ref") else {}
        if not me:
            continue
        row = {"run": r, "lang": ci[r]["lang"], "ref": ci[r].get("ref", ""), "n": len(me)}
        for k in ("nisqa_tts", "dns_ovrl", "dns_sig", "dns_bak", "dns_p808"):
            row[k] = round(float(np.mean([v[k] for v in me.values() if k in v])), 3) if any(k in v for v in me.values()) else ""
            if ref:
                m, lo, hi, n = paired(me, ref, k, args.boot, rng)
                row[f"d_{k}"], row[f"d_{k}_lo"], row[f"d_{k}_hi"] = round(m, 3), round(lo, 3), round(hi, 3)
        row["d_utmos"] = ci[r].get("d_utmos", "")
        rows.append(row)
    keys = ["run", "lang", "ref", "n", "nisqa_tts", "dns_ovrl", "dns_sig", "dns_bak", "dns_p808",
            "d_nisqa_tts", "d_nisqa_tts_lo", "d_nisqa_tts_hi", "d_dns_ovrl", "d_dns_ovrl_lo", "d_dns_ovrl_hi",
            "d_dns_sig", "d_dns_sig_lo", "d_dns_sig_hi", "d_dns_bak", "d_dns_bak_lo", "d_dns_bak_hi",
            "d_dns_p808", "d_dns_p808_lo", "d_dns_p808_hi", "d_utmos"]
    with open(EXP / "results" / f"proxies{args.suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    # rank agreement per model (runs sharing a reference = one model / platform / language)
    from scipy.stats import spearmanr
    by_ref: dict[str, list] = {}
    for row in rows:
        if row["ref"] and row.get("d_utmos") not in ("", None) and row.get("d_nisqa_tts", "") != "":
            by_ref.setdefault(row["ref"], []).append(row)
    md = ["# Second naturalness proxies (lane 4)", "",
          "NISQA-TTS and DNSMOS P.835 next to UTMOS, per run (results/proxies" + args.suffix + ".csv). "
          "Per reference (one model, platform and language), the Spearman rank correlation between the paired "
          "UTMOS deltas and each proxy's paired deltas over that reference's conditions:", "",
          "| reference (model) | conditions | rho(dUTMOS, dNISQA-TTS) | rho(dUTMOS, dDNSMOS ovrl) | rho(dUTMOS, dDNSMOS sig) |", "|---|---|---|---|---|"]
    for ref, rs in sorted(by_ref.items()):
        if len(rs) < 4:
            continue
        u = [float(x["d_utmos"]) for x in rs]
        def rho(k):
            v = [float(x[k]) for x in rs]; return spearmanr(u, v).statistic
        md.append(f"| {ref} | {len(rs)} | {rho('d_nisqa_tts'):.2f} | {rho('d_dns_ovrl'):.2f} | {rho('d_dns_sig'):.2f} |")
    (EXP / "results" / f"proxies{args.suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
