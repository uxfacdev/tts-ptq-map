#!/usr/bin/env python
"""Join the grid, the bootstrap CIs, and MCD-dB into one paper-ready table."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cell(m, lo, hi, p=3):
    if m is None:
        return ""
    if lo is None:
        return f"{m:.{p}f}"
    return f"{m:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    grid = {r["run"]: r for r in csv.DictReader(open(out / "grid.csv"))}
    cis = {}
    ci_p = out / "ci.csv"
    if ci_p.exists():
        cis = {r["run"]: r for r in csv.DictReader(open(ci_p))}

    rows = []
    for name, g in sorted(grid.items()):
        c = cis.get(name, {})
        mcd_p = Path(args.runs) / name / "mcd_db.json"
        mcd = json.loads(mcd_p.read_text()) if mcd_p.exists() else {}
        rows.append({
            "run": name,
            "model": g.get("model"), "lang": g.get("lang"),
            "quant": g.get("quant"), "scheme": g.get("scheme"),
            "scope": g.get("scope"), "nfe": g.get("nfe"), "n": g.get("n"),
            "ref": c.get("ref", ""),
            "utmos": num(g.get("utmos")),
            "utmos_lo": num(c.get("utmos_lo")), "utmos_hi": num(c.get("utmos_hi")),
            "d_utmos": num(c.get("d_utmos")),
            "d_utmos_lo": num(c.get("d_utmos_lo")),
            "d_utmos_hi": num(c.get("d_utmos_hi")),
            "wer_macro": num(g.get("wer")), "cer_macro": num(g.get("cer")),
            "wer_corpus": num(c.get("wer_corpus")),
            "cer_corpus": num(c.get("cer_corpus")),
            "sim": num(g.get("sim")),
            "mcd_db": mcd.get("mcd_db_mean"),
            "mcd_db_sd": mcd.get("mcd_db_sd"),
            "mfccd_legacy": num(g.get("mfccd")),
            "rtf": num(g.get("rtf")), "rss_mb": num(g.get("rss_mb")),
        })

    cols = list(rows[0])
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    md = ["# Quality metrics, all runs", "",
          "UTMOS deltas are PAIRED against each run's own fp baseline"
          " (`ref` column).",
          "WER/CER shown here are MACRO (mean of per-utterance rate);"
          " `metrics.csv` also carries the corpus rate.",
          "MCD-dB is `pymcd` (WORLD envelope + SPTK mcep + DTW) against the"
          " same reference.", "",
          "| run | nfe | UTMOS [95% CI] | d UTMOS [95% CI] | WER | CER |"
          " SIM | MCD-dB |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    def mcd_s(v):
        return "" if v is None else f"{v:.2f}"

    def f4(v):
        return "" if v is None else f"{v:.4f}"

    for r in rows:
        md.append(
            f"| {r['run']} | {r['nfe'] or ''} | "
            f"{cell(r['utmos'], r['utmos_lo'], r['utmos_hi'])} | "
            f"{cell(r['d_utmos'], r['d_utmos_lo'], r['d_utmos_hi'])} | "
            f"{f4(r['wer_macro'])} | {f4(r['cer_macro'])} | {f4(r['sim'])} | "
            f"{mcd_s(r['mcd_db'])} |")
    (out / "metrics.md").write_text("\n".join(md) + "\n")
    print(f"{len(rows)} runs -> {out}/metrics.csv, {out}/metrics.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
