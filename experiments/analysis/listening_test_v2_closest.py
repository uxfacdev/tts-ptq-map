"""Which listeners rate most like a given one (MOS Spearman / Pearson / MAD / exact-match share, CMOS agreement)."""
import json, glob, os, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr
files = sorted(glob.glob("runs/listening_test_v2/responses/*.json"))
R = [json.load(open(f)) for f in files]
names = [os.path.basename(f)[len("listening_"):].rsplit("_2026", 1)[0].strip("_") for f in files]
mos = [{m["clip"]: m["rating"] for m in r["mos"]} for r in R]
cm = [{c["pair"]: c["score_b_minus_a"] for c in r["cmos"]} for r in R]
t = names.index(sys.argv[1])
rows = []
for j in range(len(R)):
    if j == t: continue
    shared = sorted(set(mos[t]) & set(mos[j]))
    a = np.array([mos[t][k] for k in shared]); b = np.array([mos[j][k] for k in shared])
    sp = spearmanr(a, b).statistic; pr = pearsonr(a, b)[0]; mad = np.abs(a - b).mean(); exact = (a == b).mean()
    ps = sorted(set(cm[t]) & set(cm[j])); ca = np.array([cm[t][k] for k in ps]); cb = np.array([cm[j][k] for k in ps])
    csp = spearmanr(ca, cb).statistic; cmad = np.abs(ca - cb).mean(); csign = np.mean(np.sign(ca) == np.sign(cb))
    rows.append((names[j], len(shared), sp, pr, mad, exact, len(ps), csp, cmad, csign))
rows.sort(key=lambda r: -r[2])
print(f"{sys.argv[1]}: {len(mos[t])} MOS ratings, mean {np.mean(list(mos[t].values())):.2f}; {len(cm[t])} pairs, mean CMOS {np.mean(list(cm[t].values())):+.2f}")
print(f"{'listener':14s} {'nMOS':>4} {'Spearman':>8} {'Pearson':>8} {'MAD':>5} {'exact':>6} | {'nCMOS':>5} {'Spearman':>8} {'MAD':>5} {'signAgree':>9}")
for r in rows: print(f"{r[0]:14s} {r[1]:4d} {r[2]:8.2f} {r[3]:8.2f} {r[4]:5.2f} {r[5]:6.0%} | {r[6]:5d} {r[7]:8.2f} {r[8]:5.2f} {r[9]:9.0%}")
allm = {n: np.mean(list(m.values())) for n, m in zip(names, mos)}
print("\nmean MOS per listener:", {k: round(v, 2) for k, v in sorted(allm.items(), key=lambda kv: kv[1])})
