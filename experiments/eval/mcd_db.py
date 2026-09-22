#!/usr/bin/env python
"""Recompute spectral distortion as literature-comparable MCD in dB."""
import argparse, json, os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def score_run(job):
    """Compute MCD-dB for one run dir."""
    import numpy as np
    from pymcd.mcd import Calculate_MCD

    d, ref, limit = Path(job[0]), job[1], job[2]
    tb = Calculate_MCD(MCD_mode="dtw")
    refwav = Path(ref) / "wav"
    vals, ids, errs = [], [], []
    wavs = sorted(refwav.glob("*.wav"))
    if limit:
        wavs = wavs[:limit]
    for r in wavs:
        h = d / "wav" / r.name
        if not h.exists():
            continue
        try:
            vals.append(float(tb.calculate_mcd(str(r), str(h))))
            ids.append(r.stem)
        except Exception as e:                           # noqa: BLE001
            errs.append(f"{d.name}/{r.name}: {e}")
    if not vals:
        return {"rundir": str(d), "ok": False, "errs": errs}

    a = np.asarray(vals)
    payload = {
        "rundir": str(d), "ref_rundir": str(ref), "n": len(vals),
        "mcd_db_mean": round(float(a.mean()), 4),
        "mcd_db_median": round(float(np.median(a)), 4),
        "mcd_db_sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "per_utt": dict(zip(ids, [round(v, 4) for v in vals])),
    }
    (d / "mcd_db.json").write_text(json.dumps(payload, indent=2))
    return {"rundir": str(d), "ok": True, "mean": payload["mcd_db_mean"],
            "n": len(vals), "errs": errs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--limit", type=int, default=0,
                    help="max utterances per run (0 = all)")
    ap.add_argument("--force", action="store_true",
                    help="recompute runs that already have mcd_db.json")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel worker processes, one run per worker")
    args = ap.parse_args()

    try:
        import pymcd  # noqa: F401
    except ImportError:
        print("pymcd not installed. pip install pymcd", file=sys.stderr)
        return 2

    root = Path(args.runs)
    todo, skipped = [], 0

    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith(("smoke_", "probe_")):
            continue
        summ = d / "eval_summary.json"
        if not summ.exists():
            continue
        if (d / "mcd_db.json").exists() and not args.force:
            skipped += 1
            continue
        ref = (json.loads(summ.read_text()) or {}).get("ref_rundir")
        if not ref or Path(ref).resolve() == d.resolve():
            skipped += 1
            continue
        if not (Path(ref) / "wav").is_dir():
            print(f"  ?? {d.name}: reference {ref} has no wav/", file=sys.stderr)
            skipped += 1
            continue
        todo.append((str(d), ref, args.limit))

    print(f"MCD-dB: {len(todo)} runs to score, {skipped} skipped, "
          f"jobs={args.jobs}", flush=True)

    results = []
    if args.jobs > 1:
        # pymcd holds no shared state; one run per worker keeps memory flat.
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(score_run, j): j[0] for j in todo}
            for fu in as_completed(futs):
                results.append(fu.result())
                r = results[-1]
                tag = (f"MCD {r['mean']:6.2f} dB  (n={r['n']})" if r["ok"]
                       else "FAILED")
                print(f"  [{len(results)}/{len(todo)}] "
                      f"{Path(r['rundir']).name:<46} {tag}", flush=True)
    else:
        for i, j in enumerate(todo, 1):
            r = score_run(j)
            results.append(r)
            tag = (f"MCD {r['mean']:6.2f} dB  (n={r['n']})" if r["ok"]
                   else "FAILED")
            print(f"  [{i}/{len(todo)}] {Path(r['rundir']).name:<46} {tag}",
                  flush=True)

    for r in results:
        for e in r.get("errs", [])[:3]:
            print(f"  !! {e}", file=sys.stderr)
    done = sum(1 for r in results if r["ok"])
    print(f"\nMCD-dB: {done} computed, {len(results) - done} failed, "
          f"{skipped} skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
