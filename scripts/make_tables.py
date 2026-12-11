"""Reproduce the quantitative tables and the statistical tests of the paper from the per-sample metrics.

Inputs (results/metrics/): per_sample_wild_fashn.csv, per_sample_studio_fashn.csv,
per_sample_wild_fashn_d0.04.csv, per_sample_wild_segformer.csv, fid_studio.json, strata_wild_500.csv.
Significance tests: two-sided Wilcoxon signed-rank tests on per-person means (pairs for which the metric
is defined), confidence intervals: person-level bootstrap (10,000 resamples of persons).

Usage: python make_tables.py > tables.md
"""
import json
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import METRICS, load_bench

W = pd.read_csv(METRICS / "per_sample_wild_fashn.csv")
S = pd.read_csv(METRICS / "per_sample_studio_fashn.csv")
D4 = pd.read_csv(METRICS / "per_sample_wild_fashn_d0.04.csv")
B2 = pd.read_csv(METRICS / "per_sample_wild_segformer.csv")
FID = json.loads((METRICS / "fid_studio.json").read_text())
ST = pd.read_csv(METRICS / "strata_wild_500.csv", dtype={"person": str}).set_index("person")

pairs = load_bench()["wild"]["pairs"]
PERSON = {p["id"]: p["person"].rsplit("/", 1)[-1].split(".")[0] for p in pairs}
for df in (W, D4, B2):
    df["person"] = df["id"].map(PERSON)
    for f in ("view", "arm_occ", "framing"):
        df[f] = df["person"].map(ST[f])

NAMES = {"catvton_pa": "CatVTON", "catvton": "CatVTON", "idmvton": "IDM-VTON", "omnitry": "OmniTry",
         "flux2klein": "FLUX.2 [klein] (zero-shot)", "base_pa": "Qwen-Image-Edit (zero-shot)",
         "base": "Qwen-Image-Edit (zero-shot)", "lora_new_pa": "Ours: Qwen-Image-Edit + LoRA",
         "lora_new": "Ours: Qwen-Image-Edit + LoRA", "lora_new_pg": "Ours + PG",
         "lora_old_pa": "Qwen-Image-Edit + LoRA (VITON-HD only)",
         "flux_lora_studio": "FLUX.2 [klein] + LoRA (VITON-HD only)",
         "flux_lora_mixed": "FLUX.2 [klein] + LoRA (VITON-HD + in-the-wild)"}
WILD = ["catvton_pa", "idmvton", "omnitry", "flux2klein", "base_pa", "lora_new_pa", "lora_new_pg"]
FMT = {"SSIM": 4, "LPIPS": 4, "BG_PSNR": 1, "FID": 2}


def r(x, n=3):
    """Round half up (as in the paper)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def mean(df, m, c, ids=None):
    d = df[df.method == m]
    if ids is not None:
        d = d[d.id.isin(ids)]
    return d[c].mean()


def table(title, df, methods, cols, ids=None, names=NAMES):
    print(f"\n### {title}\n")
    print("| Method | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for m in methods:
        cells = []
        for c in cols:
            v = FID.get(m) if c == "FID" else mean(df, m, c, ids)
            cells.append(r(v, FMT.get(c, 3)))
        print(f"| {names.get(m, m)} | " + " | ".join(cells) + " |")


def person_means(df, m, c, ids=None):
    d = df[df.method == m]
    if ids is not None:
        d = d[d.id.isin(ids)]
    return d.groupby("person")[c].mean()


def ptest(df, a, b, c, ids=None):
    j = pd.concat([person_means(df, a, c, ids), person_means(df, b, c, ids)], axis=1, keys=["a", "b"]).dropna()
    return wilcoxon(j.a, j.b).pvalue, len(j)


# ------------------------------------------------------------------ Table 2: framing confound
table("Table 2: default vs. frame-aligned output (Street TryOn, 500 pairs)", W,
      ["base", "base_pa", "lora_new", "lora_new_pa"],
      ["DINO", "Face", "BG_LPIPS", "BG_PSNR", "LB_LPIPS", "G_DINO"])
print(f"\nBG-LPIPS reduction of the LoRA by frame alignment: "
      f"{1 - mean(W, 'lora_new_pa', 'BG_LPIPS') / mean(W, 'lora_new', 'BG_LPIPS'):.1%}")
for a, b in [("base", "base_pa"), ("lora_new", "lora_new_pa")]:
    for c in ["DINO", "Face", "BG_LPIPS", "BG_PSNR", "LB_LPIPS"]:
        p, n = ptest(W, a, b, c)
        print(f"- {a} vs {b}, {c}: p = {p:.1e} (n = {n} persons)")

# ------------------------------------------------------------------ Table 3: main in-the-wild results
table("Table 3: in-the-wild results (Street TryOn, 500 pairs, frame-aligned)", W, WILD,
      ["G_CLIP", "G_DINO", "DINO", "Face", "BG_LPIPS", "BG_SSIM", "BG_PSNR", "LB_LPIPS"])
print(f"\nPairs with a defined LB-LPIPS: {int(W[W.method == 'lora_new_pa'].LB_LPIPS.notna().sum())} of 500")
print("\nPerson-level Wilcoxon tests:")
for a, b, c in [("lora_new_pa", "idmvton", "G_DINO"), ("lora_new_pa", "omnitry", "G_DINO"),
                ("lora_new_pa", "catvton_pa", "G_DINO"), ("lora_new_pa", "idmvton", "DINO"),
                ("lora_new_pa", "omnitry", "DINO"), ("lora_new_pa", "catvton_pa", "Face"),
                ("lora_new_pa", "omnitry", "Face"), ("idmvton", "lora_new_pa", "Face"),
                ("idmvton", "lora_new_pa", "BG_LPIPS"), ("idmvton", "lora_new_pa", "LB_LPIPS"),
                ("base_pa", "idmvton", "G_DINO"), ("base_pa", "omnitry", "G_DINO"),
                ("flux2klein", "idmvton", "G_DINO"), ("flux2klein", "omnitry", "G_DINO"),
                ("lora_new_pa", "base_pa", "DINO"), ("lora_new_pa", "base_pa", "BG_LPIPS"),
                ("lora_new_pa", "base_pa", "LB_LPIPS"), ("lora_new_pa", "base_pa", "G_DINO"),
                ("lora_new_pa", "base_pa", "Face"),
                ("lora_new_pg", "idmvton", "Face"), ("lora_new_pg", "idmvton", "BG_LPIPS"),
                ("lora_new_pg", "idmvton", "LB_LPIPS"), ("lora_new_pg", "idmvton", "BG_PSNR"),
                ("lora_new_pg", "lora_new_pa", "G_DINO")]:
    p, n = ptest(W, a, b, c)
    print(f"- {a} ({mean(W, a, c):.3f}) vs {b} ({mean(W, b, c):.3f}), {c}: p = {p:.1e} (n = {n})")

# ------------------------------------------------------------------ Table 4: studio
table("Table 4: VITON-HD (512 pairs)", S, ["catvton", "idmvton", "omnitry", "flux2klein", "base", "lora_new"],
      ["SSIM", "LPIPS", "FID", "CLIP_I", "G_DINO", "DINO", "Face"])

# ------------------------------------------------------------------ Table 7: strata
print("\n### Table 7: change from easy to hard inputs (hard minus easy)\n")
print("| Method | G-DINO side view | G-DINO arm occl. | Face side view | Face full body |\n|---|---|---|---|---|")
sg = lambda v: ("+" if v > 0 else "") + r(v)  # noqa: E731
for m in WILD:
    d = W[W.method == m]
    dl = lambda f, hard, easy, c: d[d[f] == hard][c].mean() - d[d[f] == easy][c].mean()  # noqa: E731
    print(f"| {NAMES[m]} | {sg(dl('view', 'side', 'frontal', 'G_DINO'))} | {sg(dl('arm_occ', 'yes', 'no', 'G_DINO'))} | "
          f"{sg(dl('view', 'side', 'frontal', 'Face'))} | {sg(dl('framing', 'full', 'partial', 'Face'))} |")
print("\nPersons per stratum:", {f: ST[f].value_counts().to_dict() for f in ("view", "arm_occ", "framing")})

# ------------------------------------------------------------------ Table 8: training data (first 200 pairs)
ids200 = set(range(200))
print("\n### Table 8: studio-only vs. mixed training data (first 200 in-the-wild pairs)\n")
print("| Training data | G-DINO | DINO | Face | BG-LPIPS | LB-LPIPS | LB-LPIPS side | LB-LPIPS arm occl. |")
print("|---|---|---|---|---|---|---|---|")
for m, lab in [("lora_old_pa", "VITON-HD only"), ("lora_new_pa", "VITON-HD + in-the-wild")]:
    d = W[(W.method == m) & W.id.isin(ids200)]
    vals = [d[c].mean() for c in ["G_DINO", "DINO", "Face", "BG_LPIPS", "LB_LPIPS"]]
    vals += [d[d.view == "side"].LB_LPIPS.mean(), d[d.arm_occ == "yes"].LB_LPIPS.mean()]
    print(f"| {lab} | " + " | ".join(r(v) for v in vals) + " |")
for c in ["G_DINO", "DINO", "Face", "BG_LPIPS", "LB_LPIPS"]:
    p, n = ptest(W, "lora_old_pa", "lora_new_pa", c, ids200)
    print(f"- {c}: p = {p:.1e} (n = {n} persons)")

# ------------------------------------------------------------------ Supplementary tables
REG = ["G_CLIP", "G_DINO", "BG_LPIPS", "BG_SSIM", "BG_PSNR", "LB_LPIPS"]
table("Table S1: region metrics with the SegFormer-B2 parser", B2, WILD, REG)
table("Table S2: FLUX.2 [klein] LoRAs (first 200 in-the-wild pairs)", W,
      ["flux2klein", "flux_lora_studio", "flux_lora_mixed"], ["G_CLIP", "G_DINO", "DINO", "Face", "BG_LPIPS", "LB_LPIPS"], ids200)
for a, b, c in [("flux2klein", "flux_lora_studio", "Face"), ("flux2klein", "flux_lora_mixed", "Face"),
                ("flux2klein", "flux_lora_studio", "BG_LPIPS"), ("flux2klein", "flux_lora_mixed", "BG_LPIPS"),
                ("flux2klein", "flux_lora_studio", "DINO"), ("flux2klein", "flux_lora_studio", "G_DINO"),
                ("flux2klein", "flux_lora_mixed", "G_DINO"), ("flux2klein", "flux_lora_mixed", "LB_LPIPS")]:
    p, n = ptest(W, a, b, c, ids200)
    print(f"- {a} vs {b}, {c}: p = {p:.1e} (n = {n})")
table("Table S3: FLUX.2 [klein] LoRAs (first 200 VITON-HD pairs)", S,
      ["flux2klein", "flux_lora_studio", "flux_lora_mixed"], ["SSIM", "LPIPS", "G_DINO", "DINO", "Face", "LB_LPIPS"], set(range(200)))
table("Table S4: region metrics with a 4% dilation of the person mask", D4, WILD, REG)
table("Table S5: all methods on the first 200 in-the-wild pairs", W,
      ["catvton_pa", "idmvton", "omnitry", "flux2klein", "flux_lora_studio", "flux_lora_mixed", "base_pa",
       "lora_old_pa", "lora_new_pa", "lora_new_pg"], ["G_CLIP", "G_DINO", "DINO", "Face", "BG_LPIPS", "BG_PSNR", "LB_LPIPS"], ids200)

print("\n### Table S7: 95% person-level bootstrap confidence intervals (10,000 resamples)\n")
CI = ["G_DINO", "DINO", "Face", "BG_LPIPS", "LB_LPIPS"]
print("| Method | " + " | ".join(CI) + " |\n|---|" + "---|" * len(CI))
rng = np.random.default_rng(42)
for m in WILD:
    d = W[W.method == m]
    cells = []
    for c in CI:
        g = d.groupby("person")[c].agg(["sum", "count"])
        sums, cnts = g["sum"].to_numpy(), g["count"].to_numpy()
        idx = rng.integers(0, len(g), (10000, len(g)))
        lo, hi = np.percentile(sums[idx].sum(1) / cnts[idx].sum(1), [2.5, 97.5])
        cells.append(f"[{r(lo)}, {r(hi)}]")
    print(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
