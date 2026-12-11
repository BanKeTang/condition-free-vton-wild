"""User study analysis (Tables 5 and 6).

Inputs:
  results/userstudy/responses.csv  anonymized responses: one row per participant, the method chosen in
                                   each of the 23 questions (empty = no answer)
  results/userstudy/questions.json benchmark split and pair id of each question
  results/metrics/per_sample_{split}_fashn.csv  automatic metrics of the three compared methods
The compared outputs are those of the default inference setting: base (zero-shot Qwen-Image-Edit),
lora_new (mixed-data LoRA), and idmvton.

Usage: python userstudy.py
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chisquare, wilcoxon

from common import METRICS, USER_STUDY

METHODS = ["base", "lora_new", "idmvton"]
NAMES = {"base": "Qwen-Image-Edit (zero-shot)", "lora_new": "Qwen-Image-Edit + LoRA (mixed data)", "idmvton": "IDM-VTON"}
R = pd.read_csv(USER_STUDY / "responses.csv").set_index("participant")
Q = {q["q"]: q for q in json.loads((USER_STUDY / "questions.json").read_text())}


def r(x, n=1):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def qcols(split):
    return [f"Q{q}" for q in Q if split == "all" or Q[q]["split"] == split]


# ------------------------------------------------------------------ Table 5: preference rates
long = R.melt(ignore_index=False, var_name="q", value_name="choice").dropna()
long["split"] = long["q"].map(lambda c: Q[int(c[1:])]["split"])
print(f"Participants: {len(R)}, valid responses: {len(long)} "
      f"(studio {int((long.split == 'studio').sum())}, in-the-wild {int((long.split == 'wild').sum())})\n")
print("### Table 5: preference rates (%)\n\n| Method | Studio | In-the-wild | Overall |\n|---|---|---|---|")
counts = {s: (long if s == "all" else long[long.split == s]).choice.value_counts().reindex(METHODS, fill_value=0)
          for s in ["studio", "wild", "all"]}
for m in METHODS:
    print(f"| {NAMES[m]} | " + " | ".join(r(100 * counts[s][m] / counts[s].sum()) for s in ["studio", "wild", "all"]) + " |")
for s in ["studio", "wild", "all"]:
    c = chisquare(counts[s].to_numpy())
    print(f"- chi-square ({s}): {c.statistic:.3f}, p = {c.pvalue:.2g}")

# ------------------------------------------------------------------ participant-level analysis
# Per-participant preference rates over the answered questions; one-sided Wilcoxon signed-rank test on
# the per-participant difference LoRA - IDM-VTON (zero differences excluded); 95% CI of the pooled LoRA
# preference rate by resampling participants with replacement (10,000 resamples).
for s in ["wild", "studio", "all"]:
    d = long if s == "all" else long[long.split == s]
    rates = d.groupby(level=0).choice.apply(lambda c: pd.Series({m: (c == m).mean() for m in METHODS})).unstack()
    lora, idm = rates["lora_new"].to_numpy(), rates["idmvton"].to_numpy()
    p = wilcoxon(lora - idm, alternative="greater").pvalue
    rng = np.random.default_rng(0)
    pids = rates.index.to_numpy()
    for _ in range(10000):          # kept so that the random stream matches the analysis in the paper
        rng.choice(pids, len(pids), replace=True)
    n_lora = d.groupby(level=0).choice.agg(lambda c: (c == "lora_new").sum())
    n_ans = d.groupby(level=0).size()
    bs = []
    for _ in range(10000):
        sp = rng.choice(pids, len(pids), replace=True)
        bs.append(n_lora[sp].sum() / n_ans[sp].sum())
    lo, hi = np.percentile(100 * np.array(bs), [2.5, 97.5])
    print(f"- {s}: {int((lora > idm).sum())}/{len(lora)} participants chose the LoRA more often than IDM-VTON "
          f"(ties {int((lora == idm).sum())}); one-sided Wilcoxon p = {p:.2g}; "
          f"95% CI of the LoRA preference rate {lo:.1f}-{hi:.1f}%")

# ------------------------------------------------------------------ Table 6: metric-human agreement
HIGHER = ["CLIP_I", "DINO", "Face", "G_CLIP", "G_DINO", "BG_SSIM", "BG_PSNR", "SSIM"]
LOWER = ["LPIPS", "BG_LPIPS", "LB_LPIPS"]
met = pd.concat([pd.read_csv(METRICS / f"per_sample_{s}_fashn.csv") for s in ["studio", "wild"]], ignore_index=True)
votes = {q: long[long.q == f"Q{q}"].choice.value_counts().reindex(METHODS, fill_value=0) for q in Q}


def agreement(split, c):
    sign = -1 if c in LOWER else 1
    top, pw_hits, pw_n, n_q = 0.0, 0.0, 0, 0
    for q in Q:
        if Q[q]["split"] != split:
            continue
        sub = met[(met.split == split) & (met.id == Q[q]["pair_id"])].set_index("method")
        if c not in sub:
            return None
        vals = np.array([sub[c].get(m, np.nan) for m in METHODS], float) * sign
        vts = votes[q].to_numpy(float)
        if np.isnan(vals).any():
            continue
        n_q += 1
        winners, best = np.flatnonzero(vts == vts.max()), np.flatnonzero(vals == vals.max())
        top += len(set(winners) & set(best)) / (len(winners) * len(best))   # fractional credit for ties
        for i, j in combinations(range(3), 2):
            if vts[i] == vts[j]:
                continue
            pw_n += 1
            d = (vts[i] - vts[j]) * (vals[i] - vals[j])
            pw_hits += 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
    if not n_q:
        return None
    return n_q, top / n_q, pw_hits / pw_n, pw_n, binomtest(int(round(pw_hits)), pw_n, 0.5).pvalue


for split in ["wild", "studio"]:
    print(f"\n### Table 6 ({split}): agreement between metrics and participants' choices\n")
    print("| Metric | Questions | Top-1 | Pairwise | Method pairs | p (binomial) |\n|---|---|---|---|---|---|")
    for c in HIGHER + LOWER:
        a = agreement(split, c)
        if a:
            print(f"| {c} | {a[0]} | {a[1]:.2f} | {a[2]:.2f} | {a[3]} | {a[4]:.3f} |")
