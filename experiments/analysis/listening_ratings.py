"""Listening-test analysis: rater JSON files exported by the public listening page (results/labeled/*.json) joined with the banked per-clip UTMOS."""
from __future__ import annotations

import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
files = sorted(glob.glob(str(EXP / "results" / "labeled" / "*.json")))
raters = {}
for f in files:
    tag = Path(f).stem.split("_")[-1]
    d = json.load(open(f))
    raters[tag] = {(r["cond"], r["sentence"]): r["rating"] for r in d["ratings"]}
clips = sorted(set().union(*[set(r) for r in raters.values()]))
print(f"{len(raters)} raters {list(raters)}, {len(clips)} distinct clips")


utmos = {}
for cond, uid in clips:
    p = EXP / "runs" / cond / "eval_utts_lv3.jsonl"
    if not p.exists():
        p = EXP / "runs" / cond / "eval_utts.jsonl"
    if p.exists():
        for line in open(p):
            try:
                u = json.loads(line)
            except json.JSONDecodeError:
                continue
            if u.get("id") == uid and "utmos" in u:
                utmos[(cond, uid)] = float(u["utmos"])

def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])

# inter-rater agreement and human-vs-UTMOS per rater and pooled
rows_agree = []
names = list(raters)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = raters[names[i]], raters[names[j]]
        common = [c for c in clips if c in a and c in b]
        x, y = [a[c] for c in common], [b[c] for c in common]
        rows_agree.append((f"{names[i]} vs {names[j]}", len(common), spearman(x, y), float(np.corrcoef(x, y)[0, 1]),
                           statistics.mean(abs(p - q) for p, q in zip(x, y))))
hu = []
for name, r in raters.items():
    common = [c for c in clips if c in r and c in utmos]
    x, y = [r[c] for c in common], [utmos[c] for c in common]
    hu.append((name, len(common), spearman(x, y), float(np.corrcoef(x, y)[0, 1])))
pooled = [(statistics.mean(r[c] for r in raters.values() if c in r), utmos[c]) for c in clips if c in utmos and all(c in r for r in raters.values())]
hu.append(("mean of raters", len(pooled), spearman([p for p, _ in pooled], [q for _, q in pooled]), float(np.corrcoef([p for p, _ in pooled], [q for _, q in pooled])[0, 1])))


manifest = json.load(open(EXP / "runs" / "demo_clips" / "manifest.json"))
cond_mean = defaultdict(list); cond_utmos = defaultdict(list)
for c in clips:
    vals = [r[c] for r in raters.values() if c in r]
    cond_mean[c[0]].extend(vals)
    if c in utmos:
        cond_utmos[c[0]].append(utmos[c])
def fp_of(cond):
    prefix = cond.split("_")[0] + "_" + cond.split("_")[1]   # model_lang
    cands = [k for k in cond_mean if k.startswith(prefix) and ("_fp" in k)]
    if cond.startswith("supertonic") or cond.startswith("omnivoice"):
        nfe = cond.split("nfe")[-1].split("_")[0] if "nfe" in cond else ""
        cands = [k for k in cands if f"nfe{nfe}" in k] or cands
    return cands[0] if cands else None
out = ["cond,fp_ref,n_ratings,mean_rating,delta_vs_fp,mean_utmos_clips"]
md = ["# Listening test: human ratings vs the banked metrics", "",
      f"- Raters: {', '.join(names)} ({len(raters)}); {len(clips)} clips (13 groups x 2 sentences x conditions), blind, shuffled per row, 1 (bad) - 5 (excellent).",
      "- `delta_vs_fp` = mean rating of the condition minus the mean rating of the same model's fp clips (same sentences).",
      "- UTMOS = per-clip UTMOS22 from the banked whisper-large-v3 eval pass of the same run.", "",
      "## Agreement", "", "| pair | n clips | Spearman | Pearson | mean abs diff |", "|---|---|---|---|---|"]
for name, n, sp, pe, mad in rows_agree:
    md.append(f"| {name} | {n} | {sp:.3f} | {pe:.3f} | {mad:.2f} |")
md += ["", "## Human rating vs UTMOS, per clip", "", "| rater | n clips | Spearman | Pearson |", "|---|---|---|---|"]
for name, n, sp, pe in hu:
    md.append(f"| {name} | {n} | {sp:.3f} | {pe:.3f} |")
md += ["", "## Per condition", "", "| condition | fp reference | n ratings | mean rating | delta vs fp | mean UTMOS (same clips) |", "|---|---|---|---|---|---|"]
for cond in sorted(cond_mean):
    ref = fp_of(cond); m = statistics.mean(cond_mean[cond])
    d = (m - statistics.mean(cond_mean[ref])) if ref and ref in cond_mean else float("nan")
    mu = statistics.mean(cond_utmos[cond]) if cond_utmos[cond] else float("nan")
    out.append(f"{cond},{ref or ''},{len(cond_mean[cond])},{m:.2f},{d:.2f},{mu:.3f}")
    md.append(f"| {cond} | {ref or ''} | {len(cond_mean[cond])} | {m:.2f} | {d:+.2f} | {mu:.2f} |")
(EXP / "results" / "listening_test.csv").write_text("\n".join(out) + "\n")
(EXP / "results" / "listening_test.md").write_text("\n".join(md) + "\n")
print("\n".join(md[:6] + md[7:9] + [l for l in md if l.startswith("| ") and ("vs" in l or "raters" in l or "R1" in l or "R2" in l)][:6]))
print("wrote results/listening_test.{csv,md}")
