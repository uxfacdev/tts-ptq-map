"""Wave 4 timing/energy campaign - runs ONLY on the measurement machine (the Mac mini)."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)
PM_BIN = "/usr/bin/powermetrics"
NCPU = os.cpu_count() or 1
BUSY_CORES_ENERGY = 0.5
BUSY_CORES_LATENCY = 0.5
BUSY_CORES = BUSY_CORES_ENERGY   # rebound in main() once --energy is resolved
QUIET_IDLE = 1.0 - (BUSY_CORES / NCPU)

# (label, model, runner args...) - all EN, the frozen sentence set, --limit applied.
CONDITIONS = [
    # NFE curves: the only place RTF genuinely varies, measured per backend.
    ("supertonic_fp32_nfe4", "supertonic", ["--lang", "en", "--steps", "4", "--quant", "none"]),
    ("supertonic_fp32_nfe8", "supertonic", ["--lang", "en", "--steps", "8", "--quant", "none"]),
    ("supertonic_fp32_nfe12", "supertonic", ["--lang", "en", "--steps", "12", "--quant", "none"]),
    ("omnivoice_fp16_nfe4", "omnivoice", ["--lang", "en", "--num-step", "4", "--quant", "none"]),
    ("omnivoice_fp16_nfe8", "omnivoice", ["--lang", "en", "--num-step", "8", "--quant", "none"]),
    ("omnivoice_fp16_nfe16", "omnivoice", ["--lang", "en", "--num-step", "16", "--quant", "none"]),
    ("omnivoice_fp16_nfe32", "omnivoice", ["--lang", "en", "--num-step", "32", "--quant", "none"]),
    ("kokoro_fp32", "kokoro", ["--quant", "none"]),  # 0-step reference

    ("supertonic_dyn8_nfe8", "supertonic", ["--lang", "en", "--steps", "8", "--quant", "dyn8"]),
    ("supertonic_dyn8_nfe4", "supertonic", ["--lang", "en", "--steps", "4", "--quant", "dyn8"]),
    ("supertonic_dyn8_novoc_nfe8", "supertonic",
     ["--lang", "en", "--steps", "8", "--quant", "dyn8",
      "--components", "text_encoder,duration_predictor,vector_estimator"]),
    ("supertonic_dyn8mm_nfe8", "supertonic",
     ["--lang", "en", "--steps", "8", "--quant", "dyn8mm"]),
    ("supertonic_w4nbits_novoc_nfe8", "supertonic",
     ["--lang", "en", "--steps", "8", "--quant", "w4nbits",
      "--components", "text_encoder,duration_predictor,vector_estimator"]),
    ("supertonic_w4nbits_nfe8", "supertonic",
     ["--lang", "en", "--steps", "8", "--quant", "w4nbits"]),
    ("kokoro_dyn8", "kokoro", ["--quant", "dyn8", "--scope", "all"]),
    ("kokoro_dyn8_nodecoder", "kokoro", ["--quant", "dyn8", "--scope", "nodecoder"]),
    ("supertonic_w4sim_nfe8", "supertonic", ["--lang", "en", "--steps", "8", "--quant", "w4sim"]),
    ("omnivoice_w4_nfe32", "omnivoice", ["--lang", "en", "--num-step", "32", "--quant", "w4"]),
    ("kokoro_w4", "kokoro", ["--quant", "w4"]),
]


CONTROL_PAIRS = [
    ("supertonic_w4sim_nfe8", "supertonic_fp32_nfe8"),
    ("omnivoice_w4_nfe32", "omnivoice_fp16_nfe32"),
    ("kokoro_w4", "kokoro_fp32"),
]
CONTROL_TOL = 0.10   # fraction; |sim/fp - 1| above this voids the campaign


def check_controls(summary: list[dict]) -> list[str]:
    """Simulated-quant rows must land on their fp baseline's RTF."""
    by = {r["cond"]: r for r in summary}
    bad = []
    for sim, fp in CONTROL_PAIRS:
        a, b = by.get(sim), by.get(fp)
        if not a or not b or not b.get("rtf_median"):
            continue
        dev = a["rtf_median"] / b["rtf_median"] - 1.0
        verdict = "FAIL" if abs(dev) > CONTROL_TOL else "ok"
        line = (f"  [{verdict}] {sim} {a['rtf_median']:.4f} vs {fp} "
                f"{b['rtf_median']:.4f} ({dev*100:+.1f}%)")
        pw_a, pw_b = a.get("power_mw_median"), b.get("power_mw_median")
        if pw_a and pw_b:
            line += f"  power {pw_a:.0f} vs {pw_b:.0f} mW"
        print(line)
        if abs(dev) > CONTROL_TOL:
            bad.append(f"{sim}: {dev*100:+.1f}% vs {fp}")
    return bad


REFERENCE_JSON = "results/timing_mini_16cond_20260828.json"
REF_RTF_TOL = 0.10
REF_POWER_TOL = 0.25


def check_reference(summary: list[dict]) -> list[str]:
    """Shared conditions must agree with the last banked campaign."""
    if not os.path.exists(REFERENCE_JSON):
        print(f"[ref] no reference file {REFERENCE_JSON}; skipping "
              "cross-campaign consistency check")
        return []
    ref = {r["cond"]: r for r in json.load(open(REFERENCE_JSON))["summary"]}
    bad = []
    for row in summary:
        c = row["cond"]
        if c not in ref:
            print(f"  [ref] {c}: NEW condition, no reference row - its first "
                  "measurement is provisional until corroborated")
            continue
        for key, tol in (("rtf_median", REF_RTF_TOL),
                         ("power_mw_median", REF_POWER_TOL)):
            a, b = row.get(key), ref[c].get(key)
            if not a or not b:
                continue
            dev = a / b - 1.0
            verdict = "FAIL" if abs(dev) > tol else "ok"
            print(f"  [ref {verdict}] {c} {key} {a:.4f} vs banked {b:.4f} "
                  f"({dev*100:+.1f}%, tol {tol*100:.0f}%)")
            if abs(dev) > tol:
                bad.append(f"{c}: {key} {dev*100:+.1f}% vs banked reference")
    return bad


RUNNER = {
    "supertonic": "runners/run_supertonic.py",
    "kokoro": "runners/run_kokoro.py",
    "omnivoice": "runners/run_omnivoice.py",
}


def thermal_pressure() -> str:
    """Apple Silicon thermal pressure level ('Nominal' when not throttling)."""
    try:
        out = subprocess.run(
            ["sudo", "-n", PM_BIN, "--samplers", "thermal", "-n", "1", "-i", "300"],
            capture_output=True, text=True, timeout=30).stdout
    except subprocess.SubprocessError:
        return "unknown"
    m = re.search(r"Current pressure level:\s*(\w+)", out)
    return m.group(1) if m else "unknown"


def idle_fraction() -> float:
    """System-wide idle fraction (0-1), instantaneous."""
    try:
        out = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"],
                             capture_output=True, text=True, timeout=30).stdout
    except subprocess.SubprocessError:
        return 1.0
    hits = re.findall(r"CPU usage:\s*[\d.]+% user,\s*[\d.]+% sys,\s*([\d.]+)% idle", out)
    return float(hits[-1]) / 100.0 if hits else 1.0


def wait_for_quiet(max_wait_s: int, consecutive: int = 3) -> bool:
    """Block until the machine has been idle for `consecutive` samples."""
    t0, streak = time.time(), 0
    while time.time() - t0 < max_wait_s:
        idle = idle_fraction()
        therm = thermal_pressure()
        ok = idle >= QUIET_IDLE and therm in ("Nominal", "unknown")
        streak = streak + 1 if ok else 0
        if streak >= consecutive:
            print(f"[quiet] idle {idle*100:.0f}%, thermal {therm}, "
                  f"{consecutive} consecutive samples - starting")
            return True
        print(f"[wait] machine {(1-idle)*100:.0f}% busy, thermal {therm} "
              f"(need idle >={QUIET_IDLE*100:.0f}% and Nominal); "
              f"waited {int(time.time()-t0)}s of {max_wait_s}s")
        time.sleep(60)
    return False


class PowerSampler:
    """Wrap a run in `powermetrics`; returns mean CPU/GPU power in mW."""

    def __init__(self, out_path: Path, interval_ms: int = 500,
                 max_seconds: int = 1800):
        self.out_path, self.interval_ms = out_path, interval_ms
        self.max_samples = max(1, int(max_seconds * 1000 / interval_ms))
        self.proc = None
        self._fh = None
        self._reader = None

    @staticmethod
    def available() -> bool:
        """True if powermetrics can be elevated without a prompt."""
        r = subprocess.run(
            ["sudo", "-n", PM_BIN, "--samplers", "cpu_power", "-i", "200", "-n", "1"],
            capture_output=True)
        return r.returncode == 0

    @staticmethod
    def stale_samplers() -> int:
        """Count leaked root powermetrics processes from earlier runs."""
        r = subprocess.run(["ps", "-Ao", "pid,command"], capture_output=True, text=True)
        return sum(1 for ln in r.stdout.splitlines()
                   if "powermetrics" in ln and "--samplers" in ln and "grep" not in ln)

    def __enter__(self):
        self._fh = open(self.out_path, "w")
        self.proc = subprocess.Popen(
            ["sudo", "-n", PM_BIN, "--samplers", "cpu_power,gpu_power",
             "-i", str(self.interval_ms), "-n", str(self.max_samples)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        def _drain():
            try:
                for chunk in iter(lambda: self.proc.stdout.readline(), b""):
                    self._fh.write(chunk.decode("utf-8", "replace"))
            except (ValueError, OSError):
                pass  # pipe closed by __exit__

        self._reader = threading.Thread(target=_drain, daemon=True)
        self._reader.start()
        return self

    def __exit__(self, *a):
        if not self.proc:
            return
        try:
            self.proc.stdout.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            # Best effort; the --sample-count cap still bounds any escape.
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
            except (ProcessLookupError, PermissionError):
                pass
        if self._reader:
            self._reader.join(timeout=5)
        if self._fh:
            self._fh.close()

    def summarize(self) -> dict:
        """Mean CPU/GPU/package power from the sampler log."""
        pats = {
            "cpu_mw": re.compile(r"CPU Power:\s*([\d.]+)\s*mW"),
            "gpu_mw": re.compile(r"GPU Power:\s*([\d.]+)\s*mW"),
            "pkg_mw": re.compile(r"(?:Combined|Package) Power:\s*([\d.]+)\s*mW"),
        }
        sums = {k: 0.0 for k in pats}
        counts = {k: 0 for k in pats}
        try:
            with open(self.out_path, errors="ignore") as f:
                for line in f:
                    for key, pat in pats.items():
                        m = pat.search(line)
                        if m:
                            sums[key] += float(m.group(1))
                            counts[key] += 1
                            break
        except OSError:
            return {"n_samples": 0}
        out = {"n_samples": counts["cpu_mw"]}
        for key in pats:
            if counts[key]:
                out[key] = round(sums[key] / counts[key], 1)
        return out

    def discard_log(self) -> None:
        """Drop the raw sampler log once summarized - it is pure bulk."""
        try:
            self.out_path.unlink()
        except OSError:
            pass


def measure_idle(seconds: int, outdir: Path) -> dict:
    """Sample whole-SoC power with no synthesis running, as the subtraction base."""
    pm = PowerSampler(outdir / "idle_power.txt")
    with pm:
        time.sleep(seconds)
    p = pm.summarize()
    pm.discard_log()
    p["seconds"] = seconds
    p["total_mw"] = round(p.get("cpu_mw", 0) + p.get("gpu_mw", 0), 1)
    print(f"[idle] baseline over {seconds}s: cpu {p.get('cpu_mw')} mW, "
          f"gpu {p.get('gpu_mw')} mW, total {p['total_mw']} mW "
          f"({p['n_samples']} samples)")
    return p


def run_once(label: str, model: str, args: list[str], outdir: Path,
             n_sent: int, threads: int, energy: bool,
             idle: dict | None = None) -> dict:
    sent = "data/sentences_en.txt"
    cmd = [PY, RUNNER[model], "--sentences", sent, "--outdir", str(outdir),
           "--limit", str(n_sent), *args]
    if model == "supertonic":
        cmd += ["--threads", str(threads)]
    env = {**os.environ,
           "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": str(threads),
           "SUPERTONIC_INTRA_OP_THREADS": str(threads)}

    pm = PowerSampler(outdir.parent / f"{outdir.name}_power.txt") if energy else None
    therm_start = thermal_pressure()
    idle_samples: list[float] = [idle_fraction()]
    stop_sampling = threading.Event()

    def _sampler():
        while not stop_sampling.is_set():
            if stop_sampling.wait(15):
                break
            idle_samples.append(idle_fraction())

    sampler_thread = threading.Thread(target=_sampler, daemon=True)
    sampler_thread.start()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    if pm:
        with pm:
            time.sleep(1.0)  # let the sampler settle before load
            proc = subprocess.run(cmd, cwd=EXP, env=env, capture_output=True, text=True)
            time.sleep(0.5)
    else:
        proc = subprocess.run(cmd, cwd=EXP, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    stop_sampling.set()
    sampler_thread.join(timeout=10)
    idle_samples.append(idle_fraction())
    therm_end = thermal_pressure()

    if proc.returncode != 0:
        print(f"  [FAIL] {label}: {proc.stderr.strip().splitlines()[-3:]}")
        return {"label": label, "ok": False}

    our_cpu_s = ((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime))
    machine_cpu_s = (1.0 - statistics.mean(idle_samples)) * NCPU * wall
    foreign_cores = round(max(machine_cpu_s - our_cpu_s, 0.0) / max(wall, 1e-9), 2)

    meta = json.loads((outdir / "meta.json").read_text())
    row = {
        "label": label, "ok": True, "wall_s": round(wall, 2),
        "rtf": meta["summary"]["rtf_overall"],
        "gen_s": meta["summary"]["total_gen_s"],
        "audio_s": meta["summary"]["total_audio_s"],
        "load_s": meta["config"].get("load_s"),
        "rss_mb": meta["summary"]["peak_rss_mb"],
        "foreign_cores": foreign_cores, "idle_samples": len(idle_samples),
        "idle_mean": round(statistics.mean(idle_samples), 3),
        "thermal_start": therm_start, "thermal_end": therm_end,
        "throttled": not (therm_start == therm_end == "Nominal"),
        "contended": foreign_cores > BUSY_CORES,
    }
    if pm:
        p = pm.summarize()
        pm.discard_log()
        row.update({f"pm_{k}": v for k, v in p.items()})
        if p.get("cpu_mw") is not None:
            total_mw = p.get("cpu_mw", 0) + p.get("gpu_mw", 0)
            row["power_mw"] = round(total_mw, 1)
            row["energy_j_total"] = round(total_mw / 1000.0 * wall, 1)
            idle_mw = (idle or {}).get("total_mw", 0.0)
            row["idle_mw"] = idle_mw
            row["energy_j_marginal"] = round(max(total_mw - idle_mw, 0.0) / 1000.0 * wall, 1)
            row["j_per_audio_s"] = round(
                row["energy_j_marginal"] / max(row["audio_s"], 1e-9), 3)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-sent", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--energy", action="store_true")
    ap.add_argument("--cooldown", type=int, default=300,
                    help="seconds to idle after the machine goes quiet, so the "
                         "SoC is thermally settled before the first measurement")
    ap.add_argument("--wait-quiet", type=int, default=0,
                    help="seconds to wait for a quiet machine before starting; "
                         "0 = start immediately, abort only if already busy")
    ap.add_argument("--allow-contended", action="store_true",
                    help="publish medians even from repeats with foreign load "
                         "(default: those repeats are dropped)")
    ap.add_argument("--idle-seconds", type=int, default=30,
                    help="idle power baseline sampled once, subtracted from every run")
    ap.add_argument("--only", default=None, help="comma list of condition labels")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the discarded 1-sentence warm-up that builds a "
                         "condition's quantized variant before measurement")
    ap.add_argument("--outroot", default="runs/timing")
    ap.add_argument("--out", default="results/timing_mini.json")
    args = ap.parse_args()

    energy = args.energy
    if energy and not PowerSampler.available():
        print(f"[warn] cannot elevate {PM_BIN} without a prompt. Either run "
              "`sudo -v` in this terminal first, or install a binary-scoped "
              "NOPASSWD rule (see TODO.md). Continuing WITHOUT energy.")
        energy = False

    conds = CONDITIONS
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c[0] in keep]

    global BUSY_CORES, QUIET_IDLE
    BUSY_CORES = BUSY_CORES_ENERGY if energy else BUSY_CORES_LATENCY
    QUIET_IDLE = 1.0 - (BUSY_CORES / NCPU)
    print(f"[gate] measuring {'latency+energy' if energy else 'latency only'}: "
          f"foreign-load budget {BUSY_CORES} cores, start gate "
          f"{QUIET_IDLE*100:.1f}% idle")

    if energy:
        stale = PowerSampler.stale_samplers()
        if stale:
            print(f"[abort] {stale} stale powermetrics sampler(s) are already "
                  "running and burning CPU. They are root-owned, so this process "
                  "cannot kill them. Run:\n    sudo pkill -f powermetrics\n"
                  "then rerun. (Measuring now would sample our own leak.)")
            sys.exit(4)

    if args.wait_quiet:
        if wait_for_quiet(args.wait_quiet):
            if args.cooldown:
                print(f"[cool] letting the SoC settle for {args.cooldown}s before "
                      "the idle baseline")
                time.sleep(args.cooldown)
        else:
            print(f"[abort] machine never went quiet within {args.wait_quiet}s. "
                  "Timing and whole-SoC energy from a contended or throttling "
                  "machine are not publishable - rerun in a quiet window.")
            sys.exit(2)
    else:
        idle_now = idle_fraction()
        if idle_now < QUIET_IDLE:
            print(f"[warn] machine is {(1-idle_now)*100:.0f}% busy at start. "
                  "Contended repeats will be dropped from the medians.")

    outroot = EXP / args.outroot
    outroot.mkdir(parents=True, exist_ok=True)

    idle = measure_idle(args.idle_seconds, outroot) if energy else None
    all_rows = []
    for label, model, rargs in conds:
        if args.wait_quiet and idle_fraction() < QUIET_IDLE:
            print(f"[pause] machine busy before {label} - waiting for quiet again")
            if not wait_for_quiet(args.wait_quiet):
                print(f"[abort] never returned to quiet; {label} and the rest "
                      "were not measured.")
                break
            time.sleep(args.cooldown)
        print(f"[cond] {label} x{args.repeats} ({args.n_sent} sentences, "
              f"{args.threads} threads, energy={energy})")
        if not args.no_warmup:
            warm = run_once(label, model, rargs, outroot / f"{label}_warmup",
                            1, args.threads, False, None)
            if not warm.get("ok"):
                print(f"  [warn] warm-up failed for {label}; the first measured "
                      "repeat will include variant construction")
        for rep in range(args.repeats):
            d = outroot / f"{label}_rep{rep}"
            row = run_once(label, model, rargs, d, args.n_sent, args.threads,
                           energy, idle)
            row["rep"] = rep
            all_rows.append(row)
            if row.get("ok"):
                print(f"  rep{rep}: rtf {row['rtf']} load {row['load_s']}s "
                      f"rss {row['rss_mb']}MB" +
                      (f" {row.get('j_per_audio_s')} J/audio-s" if energy else ""))

    idle_after = measure_idle(args.idle_seconds, outroot) if energy else None
    drift = None
    drift_mw = None
    if idle and idle_after:
        base = max(idle["total_mw"], 1e-9)
        drift_mw = round(abs(idle_after["total_mw"] - idle["total_mw"]), 1)
        drift = round(drift_mw / base, 3)
        if drift > 0.20:
            print(f"[WARN] idle baseline moved {drift*100:.0f}% relative "
                  f"({idle['total_mw']} -> {idle_after['total_mw']} mW). Whether "
                  "this voids the campaign depends on the workload-relative "
                  "test below, not on this relative figure.")

    # aggregate per condition
    summary = []
    n_dropped_total = 0
    for label, _m, _a in conds:
        ok_rows = [r for r in all_rows if r["label"] == label and r.get("ok")]
        rows = ok_rows if args.allow_contended else [
            r for r in ok_rows if not r.get("contended") and not r.get("throttled")]
        dropped = len(ok_rows) - len(rows)
        n_dropped_total += dropped
        if dropped:
            print(f"[drop] {label}: {dropped}/{len(ok_rows)} repeats excluded from "
                  f"the medians (foreign load > {BUSY_CORES} cores, or thermal "
                  "pressure above Nominal)")
        if not rows:
            print(f"[drop] {label}: NO clean repeats - no medians reported")
            continue
        def med(k):
            vals = [r[k] for r in rows if r.get(k) is not None]
            return round(statistics.median(vals), 4) if vals else None
        def sd(k):
            vals = [r[k] for r in rows if r.get(k) is not None]
            return round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        summary.append({
            "cond": label, "n_reps": len(rows), "n_dropped_contended": dropped,
            "foreign_cores_median": med("foreign_cores"),
            "rtf_median": med("rtf"), "rtf_sd": sd("rtf"),
            "load_s_median": med("load_s"), "rss_mb_median": med("rss_mb"),
            "energy_j_total_median": med("energy_j_total"),
            "energy_j_marginal_median": med("energy_j_marginal"),
            "power_mw_median": med("power_mw"),
            "j_per_audio_s_median": med("j_per_audio_s"),
            "cpu_mw_median": med("pm_cpu_mw"), "gpu_mw_median": med("pm_gpu_mw"),
        })

    missing = [c[0] for c in conds if c[0] not in {r["cond"] for r in summary}]
    powers = [r["power_mw_median"] for r in summary if r.get("power_mw_median")]
    drift_cap_mw = round(0.01 * min(powers), 1) if powers else None
    unreliable = bool(drift_mw is not None
                      and (drift_mw > drift_cap_mw if drift_cap_mw is not None
                           else drift > 0.20))
    if drift_mw is not None and drift_cap_mw is not None:
        verdict = "VOID" if unreliable else "ok"
        print(f"[drift] idle baseline moved {drift_mw} mW; cap is "
              f"{drift_cap_mw} mW (1% of the lowest condition power "
              f"{min(powers):.0f} mW) -> {verdict}")

    print("\n[control] simulated quantization must land on its fp baseline's RTF:")
    control_failures = check_controls(summary)
    control_failures += check_reference(summary)
    if control_failures:
        print("[CONTROL FAILED] " + "; ".join(control_failures))
        print("  A simulated-quant row that does not match its fp baseline is "
              "not measuring the model. Do not cite this campaign; rerun it.")

    out = EXP / args.out
    out.parent.mkdir(exist_ok=True)
    payload = {
        "machine": "mini-m4pro",
        "threads": args.threads, "n_sent": args.n_sent, "repeats": args.repeats,
        "complete": not (missing or unreliable or control_failures),
        "missing_conditions": missing,
        "control_failures": control_failures,
        "energy": energy, "busy_cores_budget": BUSY_CORES,
        "contended_repeats_dropped": n_dropped_total,
        "allow_contended": args.allow_contended, "idle_baseline": idle,
        "idle_baseline_after": idle_after, "idle_drift_frac": drift,
        "idle_drift_mw": drift_mw, "idle_drift_cap_mw": drift_cap_mw,
        "summary": summary, "rows": all_rows,
    }
    out.write_text(json.dumps(payload, indent=1))

    md = out.with_suffix(".md")
    cols = ["cond", "n_reps", "n_dropped_contended", "foreign_cores_median",
            "rtf_median", "rtf_sd", "load_s_median", "rss_mb_median",
            "power_mw_median", "energy_j_marginal_median", "j_per_audio_s_median"]
    with open(md, "w") as f:
        f.write("# Timing / energy campaign (Mac mini M4 Pro, pinned threads)\n\n")
        if missing or unreliable or control_failures:
            f.write("> **INCOMPLETE - DO NOT CITE.** ")
            if missing:
                f.write(f"{len(missing)} of {len(conds)} conditions produced no "
                        f"clean repeats ({', '.join(missing)}). ")
            if unreliable:
                f.write("The idle baseline drifted during the campaign, so energy "
                        "figures are void. ")
            if control_failures:
                f.write("Physics control FAILED: "
                        + "; ".join(control_failures) + ". ")
            f.write("Rerun the whole campaign in a quiet window.\n\n")
        f.write(f"- sentences per repeat: {args.n_sent}, repeats: {args.repeats}, "
                f"threads: {args.threads}, energy sampling: {energy}\n")
        f.write(f"- foreign-load budget: {BUSY_CORES} of {NCPU} cores "
                f"(start gate {QUIET_IDLE*100:.1f}% idle)\n")
        if idle:
            f.write(f"- idle baseline ({idle['seconds']}s, quiet machine): "
                    f"{idle['total_mw']} mW total "
                    f"(cpu {idle.get('cpu_mw')} / gpu {idle.get('gpu_mw')})\n")
            if drift is not None:
                flag = " **UNRELIABLE - machine was not quiet**" if unreliable else ""
                f.write(f"- idle re-measured after the campaign: "
                        f"{idle_after['total_mw']} mW (drift {drift_mw} mW = "
                        f"{drift*100:.0f}% of baseline; void cap "
                        f"{drift_cap_mw} mW = 1% of lowest condition power)"
                        f"{flag}\n")
            f.write("- `power_mw_median` is whole-SoC draw during synthesis; "
                    "`energy_j_marginal` and `j_per_audio_s` subtract the idle "
                    "baseline. powermetrics cannot attribute power per process, "
                    "so these are machine-level marginals, not model-only figures.\n")
        if n_dropped_total:
            f.write(f"- **{n_dropped_total} repeats dropped** for foreign load "
                    f"> {BUSY_CORES} cores (neighbour jobs on this box) or "
                    "thermal pressure above Nominal. Medians below use only "
                    "clean repeats.\n")
        f.write("\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * len(cols) + "\n")
        for s in summary:
            f.write("| " + " | ".join("" if s.get(c) is None else str(s.get(c))
                                      for c in cols) + " |\n")
    print(f"\n{len(summary)} conditions -> {out} and {md}")

    if missing or unreliable or control_failures:
        if missing:
            print(f"[INCOMPLETE] {len(missing)}/{len(conds)} conditions produced no "
                  f"clean repeats: {', '.join(missing)}")
        if unreliable:
            print("[INCOMPLETE] idle baseline drifted - energy figures unreliable")
        if control_failures:
            print("[INCOMPLETE] physics control failed: "
                  + "; ".join(control_failures))
        print("These results are NOT publishable. Rerun the whole campaign in a "
              "quiet window (partial merges are not allowed: conditions must "
              "share one thermal state and one idle baseline).")
        sys.exit(3)


if __name__ == "__main__":
    main()
