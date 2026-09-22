"""CPU latency cross-check on the NVIDIA box's x86 host (Xeon, AVX-512 VNNI / AMX int8) for the deployment-gap rows: the same runner code paths as the quality grid, pinned to a fixed core set, N repeats """
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)
RUNNER = {"supertonic": "runners/run_supertonic.py", "kokoro": "runners/run_kokoro.py"}
CONDITIONS = [
    ("supertonic_fp32_nfe8", "supertonic", ["--lang", "en", "--steps", "8", "--quant", "none"]),
    ("supertonic_dyn8_nfe8", "supertonic", ["--lang", "en", "--steps", "8", "--quant", "dyn8"]),
    ("supertonic_dyn8_novoc_nfe8", "supertonic",
     ["--lang", "en", "--steps", "8", "--quant", "dyn8", "--components", "text_encoder,duration_predictor,vector_estimator"]),
    ("supertonic_dyn8mm_nfe8", "supertonic", ["--lang", "en", "--steps", "8", "--quant", "dyn8mm"]),
    ("kokoro_fp32", "kokoro", ["--quant", "none", "--device", "cpu"]),
    ("kokoro_dyn8", "kokoro", ["--quant", "dyn8", "--scope", "all", "--device", "cpu"]),
    ("kokoro_dyn8_nodecoder", "kokoro", ["--quant", "dyn8", "--scope", "nodecoder", "--device", "cpu"]),
]
BASE = {"supertonic": "supertonic_fp32_nfe8", "kokoro": "kokoro_fp32"}


def run_once(cond, model, args, outdir: Path, n_sent: int, threads: int, warm: int) -> dict:
    cmd = [PY, RUNNER[model], "--sentences", "data/sentences_en.txt", "--outdir", str(outdir), "--limit", str(n_sent), *args]
    if model == "supertonic":
        cmd += ["--threads", str(threads)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="false")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=EXP, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    if r.returncode != 0:
        return {"error": r.stderr[-800:], "wall_s": round(wall, 1)}
    utts = [json.loads(l) for l in open(outdir / "utts.jsonl") if l.strip()]
    kept = utts[warm:]
    gen = sum(u["gen_s"] for u in kept); audio = sum(u["audio_s"] for u in kept)
    meta = json.load(open(outdir / "meta.json"))
    load_s = (meta.get("config") or {}).get("load_s")
    return {"rtf": round(gen / audio, 4), "gen_s": round(gen, 2), "audio_s": round(audio, 2), "n_kept": len(kept),
            "first_utt_gen_s": round(utts[0]["gen_s"], 3), "load_s": load_s, "wall_s": round(wall, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-sent", type=int, default=22)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cores", default="16-19")
    ap.add_argument("--only", default=None, help="comma list of condition names")
    ap.add_argument("--tag", default=dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args()
    a, b = args.cores.split("-"); os.sched_setaffinity(0, set(range(int(a), int(b) + 1)))   # inherited by the runners
    conds = [c for c in CONDITIONS if not args.only or c[0] in args.only.split(",")]
    cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    res = {c[0]: [] for c in conds}
    for rep in range(args.repeats):                       # round-robin: drift spreads over all conditions
        for cond, model, cargs in conds:
            outdir = EXP / "runs" / "_r6k" / "timing_x86" / f"{cond}_r{rep}"
            r = run_once(cond, model, cargs, outdir, args.n_sent, args.threads, args.warm)
            res[cond].append(r)
            print(f"[rep {rep}] {cond}: {r.get('rtf', r.get('error', '?'))}", flush=True)
    summary = []
    for cond, model, _ in conds:
        ok = [r for r in res[cond] if "rtf" in r]
        if not ok:
            summary.append({"cond": cond, "n": 0}); continue
        rtfs = [r["rtf"] for r in ok]
        summary.append({"cond": cond, "model": model, "n": len(ok), "rtf_median": round(statistics.median(rtfs), 4),
                        "rtf_sd": round(statistics.pstdev(rtfs), 4) if len(rtfs) > 1 else 0.0,
                        "rtf_min": min(rtfs), "rtf_max": max(rtfs),
                        "load_s_median": round(statistics.median([r["load_s"] for r in ok if r.get("load_s") is not None]), 2) if any(r.get("load_s") is not None for r in ok) else None})
    base = {s["model"]: s["rtf_median"] for s in summary if s.get("cond") in BASE.values() and s.get("n")}
    for s in summary:
        if s.get("n") and s["model"] in base:
            s["rtf_vs_fp"] = round(s["rtf_median"] / base[s["model"]], 3)
    out = {"date": args.tag, "host": platform.node(), "cpu": cpu, "cores": args.cores, "threads": args.threads,
           "n_sent": args.n_sent, "warm_discarded": args.warm, "repeats": args.repeats, "summary": summary, "raw": res}
    (EXP / "results").mkdir(exist_ok=True)
    jp = EXP / "results" / f"timing_x86_{args.tag}.json"; jp.write_text(json.dumps(out, indent=1))
    md = [f"# CPU latency cross-check on the x86 host ({cpu}), {args.tag}", "",
          f"- {args.n_sent} sentences per run, first {args.warm} discarded as warm-up, {args.repeats} repeats round-robin, "
          f"{args.threads} threads pinned to cores {args.cores}; ONNX Runtime CPU EP (Supertonic) and torch CPU (Kokoro); latency only.",
          "- Same runner code paths as the quality grid; `rtf_vs_fp` = median RTF over the model's own fp32 row on this host.",
          "- Not an official on-device row: the paper's system numbers stay the Mac mini campaign (timing_mini_16cond_20260828.md).", "",
          "| cond | n | rtf_median | rtf_sd | rtf_min | rtf_max | rtf_vs_fp | load_s |", "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        if s.get("n"):
            md.append(f"| {s['cond']} | {s['n']} | {s['rtf_median']} | {s['rtf_sd']} | {s['rtf_min']} | {s['rtf_max']} | {s.get('rtf_vs_fp', '')} | {s['load_s_median']} |")
        else:
            md.append(f"| {s['cond']} | 0 | failed | | | | | |")
    (EXP / "results" / f"timing_x86_{args.tag}.md").write_text("\n".join(md) + "\n")
    print("wrote", jp)


if __name__ == "__main__":
    main()
