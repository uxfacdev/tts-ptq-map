#!/usr/bin/env python
"""Bootstrap 95% confidence intervals for every evaluated run."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))


def load_utts(d: Path, suffix: str = "") -> dict:
    p = d / f"eval_utts{suffix}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def load_text(d: Path) -> dict:
    p = d / "utts.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r.get("text", "")
    return out


def edit_counts(refs, hyps, lang):
    """Per-utterance (edits, ref_length) so corpus rates can be bootstrapped."""
    import jiwer
    from measure import norm_text

    out = []
    for r, h in zip(refs, hyps):
        rn, hn = norm_text(r, lang), norm_text(h or "", lang)
        if lang == "ko":
            rt, ht = list(rn.replace(" ", "")), list(hn.replace(" ", ""))
        else:
            rt, ht = rn.split(), hn.split()
        if not rt:
            out.append((0, 0))
            continue
        m = jiwer.process_words([" ".join(rt)], [" ".join(ht) or " "])
        out.append((m.substitutions + m.deletions + m.insertions, len(rt)))
    return out


def ci(vals, boot, rng, agg=np.mean):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if a.size < 2:
        return (float(a.mean()) if a.size else None, None, None)
    idx = rng.integers(0, a.size, size=(boot, a.size))
    d = agg(a[idx], axis=1)
    return (float(agg(a)), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)))


def ratio_ci(num, den, boot, rng):
    """Bootstrap a corpus rate: sum(edits) / sum(ref_len), resampled by utt."""
    n, d = np.asarray(num, float), np.asarray(den, float)
    keep = d > 0
    n, d = n[keep], d[keep]
    if n.size < 2:
        return (None, None, None)
    idx = rng.integers(0, n.size, size=(boot, n.size))
    r = n[idx].sum(axis=1) / d[idx].sum(axis=1)
    return (float(n.sum() / d.sum()), float(np.percentile(r, 2.5)),
            float(np.percentile(r, 97.5)))


def fmt(m, lo, hi, p=4):
    if m is None:
        return ""
    if lo is None:
        return f"{m:.{p}f}"
    return f"{m:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260815)
    ap.add_argument("--suffix", default="",
                    help="eval-file suffix of a rescoring pass, e.g. _lv3")
    args = ap.parse_args()

    root, outdir = Path(args.runs), Path(args.out)
    outdir.mkdir(exist_ok=True)
    rows = []

    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith(("smoke_", "probe_")):
            continue
        summ_p = d / f"eval_summary{args.suffix}.json"
        if not summ_p.exists():
            continue
        summ = json.loads(summ_p.read_text())
        cur = load_utts(d, args.suffix)
        if not cur:
            continue
        lang = next(iter(cur.values())).get("lang", "en")
        text = load_text(d)
        rng = np.random.default_rng(args.seed)

        ids = sorted(cur)
        row = {"run": d.name, "lang": lang, "n": len(ids)}

        # absolute means
        for key, col in (("utmos", "utmos"), ("wer", "wer_macro"),
                         ("cer", "cer_macro"), ("sim_vs_ref", "sim")):
            v = [cur[i].get(key) for i in ids if cur[i].get(key) is not None]
            m, lo, hi = ci(v, args.boot, np.random.default_rng(args.seed))
            row[col], row[col + "_lo"], row[col + "_hi"] = m, lo, hi

        # corpus-level rates, recomputed from stored hypotheses
        if text and cur[ids[0]].get("asr_hyp") is not None:
            refs = [text.get(i, "") for i in ids]
            hyps = [cur[i].get("asr_hyp", "") for i in ids]
            wc = edit_counts(refs, hyps, "en" if lang == "en" else "ko")
            m, lo, hi = ratio_ci([e for e, _ in wc], [n for _, n in wc],
                                 args.boot, np.random.default_rng(args.seed))
            col = "wer_corpus" if lang == "en" else "cer_corpus"
            row[col], row[col + "_lo"], row[col + "_hi"] = m, lo, hi

        # paired deltas vs this run's own fp baseline
        ref = summ.get("ref_rundir")
        if ref and Path(ref).resolve() != d.resolve():
            base = load_utts(Path(ref), args.suffix)
            common = [i for i in ids if i in base]
            row["ref"] = Path(ref).name
            row["n_paired"] = len(common)
            for key, col in (("utmos", "d_utmos"), ("wer", "d_wer_macro"),
                             ("cer", "d_cer_macro")):
                pairs = [(cur[i].get(key), base[i].get(key)) for i in common]
                v = [a - b for a, b in pairs
                     if a is not None and b is not None]
                m, lo, hi = ci(v, args.boot,
                               np.random.default_rng(args.seed))
                row[col], row[col + "_lo"], row[col + "_hi"] = m, lo, hi

        (d / f"ci{args.suffix}.json").write_text(json.dumps(row, indent=2))
        rows.append(row)
        print(f"  {d.name:<46} utmos {fmt(row['utmos'], row['utmos_lo'], row['utmos_hi'], 3)}"
              + (f"   d_utmos {fmt(row.get('d_utmos'), row.get('d_utmos_lo'), row.get('d_utmos_hi'), 3)}"
                 if row.get("d_utmos") is not None else ""),
              flush=True)

    cols = ["run", "lang", "n", "ref", "n_paired"]
    for c in ("utmos", "wer_macro", "cer_macro", "sim", "wer_corpus",
              "cer_corpus", "d_utmos", "d_wer_macro", "d_cer_macro"):
        cols += [c, c + "_lo", c + "_hi"]
    with open(outdir / f"ci{args.suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v)
                        for k, v in r.items()})

    lines = [f"# Bootstrap 95% CIs ({args.boot} resamples, seed {args.seed})", "",
             "Deltas are PAIRED against each run's own fp baseline: the same",
             "utterance ids are resampled jointly in both conditions.", "",
             "| run | n | UTMOS [95% CI] | d UTMOS [95% CI] | WER macro | d WER macro |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['n']} | "
            f"{fmt(r.get('utmos'), r.get('utmos_lo'), r.get('utmos_hi'), 3)} | "
            f"{fmt(r.get('d_utmos'), r.get('d_utmos_lo'), r.get('d_utmos_hi'), 3)} | "
            f"{fmt(r.get('wer_macro'), r.get('wer_macro_lo'), r.get('wer_macro_hi'))} | "
            f"{fmt(r.get('d_wer_macro'), r.get('d_wer_macro_lo'), r.get('d_wer_macro_hi'))} |")
    (outdir / f"ci{args.suffix}.md").write_text("\n".join(lines) + "\n")
    print(f"\n{len(rows)} runs -> {outdir}/ci{args.suffix}.csv, {outdir}/ci{args.suffix}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
