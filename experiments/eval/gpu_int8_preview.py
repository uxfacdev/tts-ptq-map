"""CONTENDED-GPU preview of real int8 (torchao) vs fp16 latency for OmniVoice."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)
CONDS = [
    ("omnivoice_fp16_nfe8", ["--num-step", "8", "--quant", "none"]),
    ("omnivoice_int8dyn_lm_nfe8", ["--num-step", "8", "--quant", "none", "--torchao", "int8dyn", "--torchao-scope", "lm"]),
    ("omnivoice_int8wo_lm_nfe8", ["--num-step", "8", "--quant", "none", "--torchao", "int8wo", "--torchao-scope", "lm"]),
    ("omnivoice_fp16_nfe32", ["--num-step", "32", "--quant", "none"]),
    ("omnivoice_int8dyn_lm_nfe32", ["--num-step", "32", "--quant", "none", "--torchao", "int8dyn", "--torchao-scope", "lm"]),
    ("omnivoice_fp16_nfe8_compiled", ["--num-step", "8", "--quant", "none", "--compile", "lm"]),
    ("omnivoice_int8dyn_lm_nfe8_compiled", ["--num-step", "8", "--quant", "none", "--torchao", "int8dyn", "--torchao-scope", "lm", "--compile", "lm"]),
    ("omnivoice_int8wo_lm_nfe8_compiled", ["--num-step", "8", "--quant", "none", "--torchao", "int8wo", "--torchao-scope", "lm", "--compile", "lm"]),
]


def run_once(cond, cargs, outdir, n_sent, warm):
    cmd = [PY, "runners/run_omnivoice.py", "--sentences", "data/sentences_en.txt", "--lang", "en", "--device", "cuda",
           "--outdir", str(outdir), "--limit", str(n_sent), *cargs]
    t0 = time.time(); r = subprocess.run(cmd, cwd=EXP, capture_output=True, text=True); wall = time.time() - t0
    if r.returncode != 0:
        return {"error": r.stderr[-600:], "wall_s": round(wall, 1)}
    utts = [json.loads(l) for l in open(outdir / "utts.jsonl") if l.strip()][warm:]
    gen = sum(u["gen_s"] for u in utts); audio = sum(u["audio_s"] for u in utts)
    return {"rtf": round(gen / audio, 4), "n_kept": len(utts), "wall_s": round(wall, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-sent", type=int, default=12)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--only", default=None, help="comma list of condition names")
    ap.add_argument("--tag", default=dt.date.today().strftime("%Y%m%d"))
    a = ap.parse_args()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    conds = [c for c in CONDS if not a.only or c[0] in a.only.split(",")]
    res = {c: [] for c, _ in conds}
    for rep in range(a.repeats):
        for cond, cargs in conds:
            r = run_once(cond, cargs, EXP / "runs" / "_r6k" / "gpu_int8_preview" / f"{cond}_r{rep}", a.n_sent, a.warm)
            res[cond].append(r); print(f"[rep {rep}] {cond}: {r.get('rtf', r.get('error'))}", flush=True)
    summ = {}
    for cond, _ in conds:
        ok = [r["rtf"] for r in res[cond] if "rtf" in r]
        summ[cond] = {"n": len(ok), "rtf_median": round(statistics.median(ok), 4) if ok else None, "rtf_all": ok}
    for cond in summ:
        base = ("omnivoice_fp16_nfe8_compiled" if cond.endswith("_compiled") else
                "omnivoice_fp16_nfe8" if cond.endswith("nfe8") else "omnivoice_fp16_nfe32")
        if summ[cond]["rtf_median"] and summ.get(base, {}).get("rtf_median"):
            summ[cond]["rtf_vs_fp16"] = round(summ[cond]["rtf_median"] / summ[base]["rtf_median"], 3)
    out = {"date": a.tag, "CONTENDED": True, "gpu_state_at_start": smi, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "n_sent": a.n_sent, "warm": a.warm, "repeats": a.repeats, "summary": summ, "raw": res}
    (EXP / "results").mkdir(exist_ok=True)
    (EXP / "results" / f"gpu_int8_preview_{a.tag}.json").write_text(json.dumps(out, indent=1))
    md = [f"# GPU real-int8 (torchao) latency PREVIEW on a shared card, {a.tag}", "",
          f"- **CONTENDED GPU - ratio-only, not bankable.** Card state at start: {smi}. Conditions interleaved round-robin, {a.n_sent} sentences per run (first {a.warm} discarded), {a.repeats} repeats.",
          "- int8dyn = torchao Int8DynamicActivationInt8Weight (W8A8, per-token dynamic) on the 196 Linear layers of the LM backbone; int8wo = Int8WeightOnly. fp16 = the stock model.", "",
          "| cond | n | rtf_median | rtf_vs_fp16 | all |", "|---|---|---|---|---|"]
    for cond, s in summ.items():
        md.append(f"| {cond} | {s['n']} | {s['rtf_median']} | {s.get('rtf_vs_fp16', '')} | {s['rtf_all']} |")
    (EXP / "results" / f"gpu_int8_preview_{a.tag}.md").write_text("\n".join(md) + "\n")
    print("wrote", EXP / "results" / f"gpu_int8_preview_{a.tag}.md")


if __name__ == "__main__":
    main()
