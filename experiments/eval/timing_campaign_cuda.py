"""CUDA timing / energy campaign - the GPU counterpart of timing_campaign.py."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)

CONDITIONS = [
    ("omnivoice_fp16_nfe4", ["--lang", "en", "--num-step", "4", "--quant", "none"]),
    ("omnivoice_fp16_nfe8", ["--lang", "en", "--num-step", "8", "--quant", "none"]),
    ("omnivoice_fp16_nfe16", ["--lang", "en", "--num-step", "16", "--quant", "none"]),
    ("omnivoice_fp16_nfe32", ["--lang", "en", "--num-step", "32", "--quant", "none"]),
    ("omnivoice_w4_nfe32", ["--lang", "en", "--num-step", "32", "--quant", "w4"]),
    ("omnivoice_w4g128_nfe32", ["--lang", "en", "--num-step", "32", "--quant", "w4",
                                "--scheme", "group:128"]),
    ("omnivoice_mixed_lm4head8_nfe32", ["--lang", "en", "--num-step", "32",
                                        "--quant", "mixed", "--mixed-spec", "lm=4,head=8"]),
    # real int8 kernels (torchao) on the LM backbone: W8A8 dynamic per-token and weight-only
    ("omnivoice_bf16_nfe8", ["--lang", "en", "--num-step", "8", "--quant", "none", "--dtype", "bf16"]),
    ("omnivoice_bf16_nfe32", ["--lang", "en", "--num-step", "32", "--quant", "none", "--dtype", "bf16"]),
    ("omnivoice_int8dyn_lm_nfe32", ["--lang", "en", "--num-step", "32", "--quant", "none",
                                    "--torchao", "int8dyn", "--torchao-scope", "lm"]),
    ("omnivoice_int8wo_lm_nfe32", ["--lang", "en", "--num-step", "32", "--quant", "none",
                                   "--torchao", "int8wo", "--torchao-scope", "lm"]),
    ("omnivoice_int8dyn_lm_nfe8", ["--lang", "en", "--num-step", "8", "--quant", "none",
                                   "--torchao", "int8dyn", "--torchao-scope", "lm"]),

    ("omnivoice_fp16_nfe8_compiled", ["--lang", "en", "--num-step", "8", "--quant", "none", "--compile", "lm"]),
    ("omnivoice_bf16_nfe8_compiled", ["--lang", "en", "--num-step", "8", "--quant", "none", "--dtype", "bf16", "--compile", "lm"]),
    ("omnivoice_int8dyn_lm_nfe8_compiled", ["--lang", "en", "--num-step", "8", "--quant", "none",
                                            "--torchao", "int8dyn", "--torchao-scope", "lm", "--compile", "lm"]),
    ("omnivoice_int8wo_lm_nfe8_compiled", ["--lang", "en", "--num-step", "8", "--quant", "none",
                                           "--torchao", "int8wo", "--torchao-scope", "lm", "--compile", "lm"]),

    ("omnivoice_int4wo_lm_nfe8_compiled", ["--lang", "en", "--num-step", "8", "--quant", "none",
                                           "--torchao", "int4wo", "--torchao-scope", "lm", "--compile", "lm"]),

    ("orpheus_bf16", ["--quant", "none"], "runners/run_orpheus.py"),
    ("orpheus_int8wo", ["--quant", "none", "--torchao", "int8wo"], "runners/run_orpheus.py"),
    ("orpheus_int8wo_compiled", ["--quant", "none", "--torchao", "int8wo", "--compile", "lm"], "runners/run_orpheus.py"),
    ("orpheus_int4wo_compiled", ["--quant", "none", "--torchao", "int4wo", "--compile", "lm"], "runners/run_orpheus.py"),
    ("orpheus_bf16_compiled", ["--quant", "none", "--compile", "lm"], "runners/run_orpheus.py"),
    ("kyutai_fp", ["--quant", "none"], "runners/run_kyutai.py"),
    ("kyutai_fp_nograph", ["--quant", "none", "--no-cuda-graph"], "runners/run_kyutai.py"),   # fair baseline for the int8 rows (no CUDA graphs)
    ("kyutai_int8wo", ["--quant", "none", "--torchao", "int8wo"], "runners/run_kyutai.py"),
    ("kyutai_int8dyn", ["--quant", "none", "--torchao", "int8dyn"], "runners/run_kyutai.py"),
    ("zonos_fp", ["--quant", "none"], "runners/run_zonos.py"),
    ("zonos_int8wo", ["--quant", "none", "--torchao", "int8wo"], "runners/run_zonos.py"),
    ("f5_fp32_nfe32", ["--lang", "en", "--steps", "32", "--quant", "none"], "runners/run_f5tts.py"),
    ("f5_int8wo_nfe32", ["--lang", "en", "--steps", "32", "--quant", "none", "--torchao", "int8wo"], "runners/run_f5tts.py"),
    ("f5_int8wo_nfe32_compiled", ["--lang", "en", "--steps", "32", "--quant", "none", "--torchao", "int8wo", "--compile", "lm"], "runners/run_f5tts.py"),
    ("f5_fp32_nfe32_compiled", ["--lang", "en", "--steps", "32", "--quant", "none", "--compile", "lm"], "runners/run_f5tts.py"),
    ("csm_bf16", ["--quant", "none"], "runners/run_csm.py"),
    ("csm_int8wo", ["--quant", "none", "--torchao", "int8wo"], "runners/run_csm.py"),
    ("csm_int8wo_compiled", ["--quant", "none", "--torchao", "int8wo", "--compile", "lm"], "runners/run_csm.py"),
    ("csm_bf16_compiled", ["--quant", "none", "--compile", "lm"], "runners/run_csm.py"),
]


class GpuMeter:
    """Per-GPU energy and utilization around a workload, via NVML."""

    def __init__(self, index: int = 0):
        import pynvml
        self.nvml = pynvml
        self.nvml.nvmlInit()
        self.h = self.nvml.nvmlDeviceGetHandleByIndex(index)
        self.index = index

    def energy_j(self) -> float | None:
        try:
            return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0
        except self.nvml.NVMLError:
            return None  # counter unsupported on pre-Volta

    def mem_used_mb(self) -> float:
        return round(self.nvml.nvmlDeviceGetMemoryInfo(self.h).used / (1024 * 1024), 1)

    def power_w(self) -> float:
        return self.nvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def mem_mb(self) -> float:
        return self.nvml.nvmlDeviceGetMemoryInfo(self.h).used / (1024 * 1024)

    def name(self) -> str:
        n = self.nvml.nvmlDeviceGetName(self.h)
        return n.decode() if isinstance(n, bytes) else n

    def idle_baseline(self, seconds: int) -> dict:
        e0, t0 = self.energy_j(), time.time()
        samples = []
        while time.time() - t0 < seconds:
            samples.append(self.power_w())
            time.sleep(0.5)
        wall = time.time() - t0
        e1 = self.energy_j()
        out = {"seconds": round(wall, 1),
               "power_w_mean": round(statistics.mean(samples), 2),
               "n_samples": len(samples)}
        if e0 is not None and e1 is not None:
            out["counter_w"] = round((e1 - e0) / wall, 2)
        print(f"[idle] GPU floor: {out['power_w_mean']} W over {out['seconds']}s")
        return out

    def shutdown(self):
        try:
            self.nvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def run_once(label: str, rargs: list[str], outdir: Path, n_sent: int,
             meter: GpuMeter, idle: dict, runner: str = "runners/run_omnivoice.py",
             warm: int = 0) -> dict:
    """One runner process."""
    import threading
    cmd = [PY, runner, "--sentences", "data/sentences_en.txt",
           "--outdir", str(outdir), "--limit", str(n_sent + warm), "--device", "cuda", *rargs]
    samples: list[tuple[float, float | None, float]] = []   # (t, energy_j, power_w)
    mem_samples: list[tuple[float, float]] = []               # (t, used_mb)
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append((time.time(), meter.energy_j(), meter.power_w()))
            mem_samples.append((time.time(), meter.mem_used_mb()))
            time.sleep(0.5)

    th = threading.Thread(target=sampler, daemon=True); th.start()
    e0, t0 = meter.energy_j(), time.time()
    proc = subprocess.run(cmd, cwd=EXP, capture_output=True, text=True)
    wall = time.time() - t0
    e1 = meter.energy_j(); stop.set(); th.join(timeout=2)

    if proc.returncode != 0:
        print(f"  [FAIL] {label}: {proc.stderr.strip().splitlines()[-3:]}")
        return {"label": label, "ok": False}

    meta = json.loads((outdir / "meta.json").read_text())
    utts = [json.loads(l) for l in open(outdir / "utts.jsonl") if l.strip()]
    load_s = meta["config"].get("load_s") or 0.0
    kept = utts[warm:]
    gen = sum(u["gen_s"] for u in kept); audio = sum(u["audio_s"] for u in kept)
    # measured window: from the start of utterance `warm` to process end
    t_boundary = t0 + load_s + sum(u["gen_s"] for u in utts[:warm])
    t_end = t0 + wall
    seg_wall = max(t_end - t_boundary, 1e-6)

    def energy_at(t):
        pts = [(ts, e) for ts, e, _ in samples if e is not None]
        if not pts:
            return None
        before = [pe for pe in pts if pe[0] <= t]
        after = [pe for pe in pts if pe[0] >= t]
        if before and after and after[0][0] != before[-1][0]:
            (ta, ea), (tb, eb) = before[-1], after[0]
            return ea + (eb - ea) * (t - ta) / (tb - ta)
        return (before[-1][1] if before else pts[0][1])

    e_b, e_e = energy_at(t_boundary), (e1 if e1 is not None else energy_at(t_end))
    seg_energy = (e_e - e_b) if (e_b is not None and e_e is not None) else None
    pw = [pwr for ts, _, pwr in samples if ts >= t_boundary]
    row = {"label": label, "ok": True, "wall_s": round(wall, 2), "warm": warm, "n_kept": len(kept),
           "rtf": round(gen / audio, 4) if audio else None, "audio_s": round(audio, 2),
           "rtf_whole_run": meta["summary"]["rtf_overall"], "load_s": load_s,
           "gpu_mem_mb": round(max((m for ts, m in mem_samples if ts >= t_boundary), default=0.0), 1),   # peak NVML used memory in the measured window
           "seg_wall_s": round(seg_wall, 2), "seg_energy_j": round(seg_energy, 1) if seg_energy is not None else None,
           "power_w_mean_seg": round(statistics.mean(pw), 2) if pw else None,
           "energy_j_total": round(e1 - e0, 1) if (e0 is not None and e1 is not None) else None}
    if seg_energy is not None:
        marginal = max(seg_energy - idle.get("power_w_mean", 0.0) * seg_wall, 0.0)
        row["energy_j_marginal"] = round(marginal, 1)
        row["j_per_audio_s"] = round(marginal / audio, 3) if audio else None
    print(f"  {label}: rtf {row['rtf']} (whole run {row['rtf_whole_run']}), audio {row['audio_s']}s, "
          f"seg {row['seg_wall_s']}s, {row.get('j_per_audio_s')} J/audio-s, mem {row['gpu_mem_mb']} MB")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-sent", type=int, default=20)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--idle-seconds", type=int, default=30)
    ap.add_argument("--only", default=None)
    ap.add_argument("--warm", type=int, default=2, help="warm-up utterances per run, excluded from RTF and energy")
    ap.add_argument("--allow-shared", action="store_true", help="smoke only: do not abort on a shared GPU")
    ap.add_argument("--outroot", default="runs/timing_cuda")
    ap.add_argument("--out", default="results/timing_cuda.json")
    args = ap.parse_args()

    # A shared GPU invalidates energy exactly as a shared SoC did on the Mac.
    smi = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader",
         "-i", str(args.gpu)], capture_output=True, text=True)
    if smi.stdout.strip() and not args.allow_shared:
        print(f"[abort] other processes are already on GPU {args.gpu}:\n{smi.stdout.strip()}\n"
              "Energy and latency from a shared GPU are not publishable.")
        sys.exit(2)

    meter = GpuMeter(args.gpu)
    if meter.energy_j() is None:
        print("[warn] no NVML energy counter on this GPU (pre-Volta). "
              "Timing will be recorded; energy will not.")

    conds = CONDITIONS
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c[0] in keep]

    outroot = EXP / args.outroot
    outroot.mkdir(parents=True, exist_ok=True)
    idle = meter.idle_baseline(args.idle_seconds)

    all_rows = []
    for cond in conds:
        label, rargs = cond[0], cond[1]
        runner = cond[2] if len(cond) > 2 else "runners/run_omnivoice.py"
        print(f"[cond] {label} x{args.repeats}")
        for rep in range(args.repeats):
            row = run_once(label, rargs, outroot / f"{label}_rep{rep}",
                           args.n_sent, meter, idle, runner=runner, warm=args.warm)
            row["rep"] = rep
            all_rows.append(row)
            if row.get("ok"):
                print(f"  rep{rep}: rtf {row['rtf']} gpu_mem {row['gpu_mem_mb']}MB "
                      f"{row.get('j_per_audio_s', 'n/a')} J/audio-s")

    idle_after = meter.idle_baseline(args.idle_seconds)
    drift = round(abs(idle_after["power_w_mean"] - idle["power_w_mean"])
                  / max(idle["power_w_mean"], 1e-9), 3)
    if (drift > 0.20 and abs(idle_after['power_w_mean'] - idle['power_w_mean']) > 10.0):
        print(f"[WARN] GPU idle floor drifted {drift*100:.0f}% - treat energy as unreliable.")

    summary = []
    for label, _a, *_ in conds:
        rows = [r for r in all_rows if r["label"] == label and r.get("ok")]
        if not rows:
            print(f"[drop] {label}: no successful repeats")
            continue
        def med(k):
            v = [r[k] for r in rows if r.get(k) is not None]
            return round(statistics.median(v), 4) if v else None
        summary.append({
            "cond": label, "n_reps": len(rows),
            "rtf_median": med("rtf"),
            "rtf_sd": round(statistics.stdev([r["rtf"] for r in rows]), 4)
                      if len(rows) > 1 else 0.0,
            "load_s_median": med("load_s"), "gpu_mem_mb_median": med("gpu_mem_mb"),
            "energy_j_marginal_median": med("energy_j_marginal"),
            "j_per_audio_s_median": med("j_per_audio_s"),
        })

    missing = [c[0] for c in conds if c[0] not in {r["cond"] for r in summary}]
    out = EXP / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "device": meter.name(), "gpu_index": args.gpu,
        "n_sent": args.n_sent, "repeats": args.repeats,
        "idle_baseline": idle, "idle_baseline_after": idle_after,
        "idle_drift_frac": drift, "complete": not (missing or (drift > 0.20 and abs(idle_after['power_w_mean'] - idle['power_w_mean']) > 10.0)),
        "missing_conditions": missing, "summary": summary, "rows": all_rows,
    }, indent=1))

    cols = ["cond", "n_reps", "rtf_median", "rtf_sd", "load_s_median",
            "gpu_mem_mb_median", "energy_j_marginal_median", "j_per_audio_s_median"]
    md = out.with_suffix(".md")
    with open(md, "w") as f:
        f.write(f"# CUDA timing / energy campaign ({meter.name()})\n\n")
        if missing or (drift > 0.20 and abs(idle_after['power_w_mean'] - idle['power_w_mean']) > 10.0):
            f.write("> **INCOMPLETE - DO NOT CITE.** ")
            if missing:
                f.write(f"No clean repeats for: {', '.join(missing)}. ")
            if (drift > 0.20 and abs(idle_after['power_w_mean'] - idle['power_w_mean']) > 10.0):
                f.write("GPU idle floor drifted during the campaign. ")
            f.write("Rerun on an idle GPU.\n\n")
        f.write(f"- {args.n_sent} sentences x {args.repeats} repeats, "
                f"GPU {args.gpu}, exclusive access verified at start\n")
        f.write(f"- GPU idle floor: {idle['power_w_mean']} W "
                f"(after: {idle_after['power_w_mean']} W, drift {drift*100:.0f}%)\n")
        f.write("- Energy from NVML's hardware millijoule counter (per-GPU, exact), "
                "minus the idle floor over the same wall time.\n")
        f.write("- **Server-GPU numbers. The paper's on-device claim rides on "
                "`timing_mini.md`; these are the contrast axis, not a substitute.**\n\n")
        f.write("| " + " | ".join(cols) + " |\n" + "|" + "---|" * len(cols) + "\n")
        for s in summary:
            f.write("| " + " | ".join("" if s.get(c) is None else str(s.get(c))
                                      for c in cols) + " |\n")
    print(f"\n{len(summary)} conditions -> {out} and {md}")
    meter.shutdown()
    sys.exit(3 if (missing or (drift > 0.20 and abs(idle_after['power_w_mean'] - idle['power_w_mean']) > 10.0)) else 0)


if __name__ == "__main__":
    main()
