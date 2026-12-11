"""Summarize the per-image inference times written by the inference scripts (Supplementary S5),
and count PG samples that fell back to plain generation.

Reads RESULTS_DIR/<method>/timing_<split>.csv (last column = seconds per image).
"""
import csv
from statistics import mean, median

from common import RESULTS

print("| method | split | n | mean s/img | median s/img | PG fallback |\n|---|---|---|---|---|---|")
for d in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
    for split in ["studio", "wild"]:
        f = d / f"timing_{split}.csv"
        if not f.exists():
            continue
        rows = [r for r in csv.reader(open(f)) if r]
        secs = [float(r[-1]) for r in rows]
        fb = sum(1 for r in rows if len(r) >= 5 and r[3] == "plain") if d.name.endswith("_pg") else ""
        print(f"| {d.name} | {split} | {len(secs)} | {mean(secs):.1f} | {median(secs):.1f} | {fb} |")
