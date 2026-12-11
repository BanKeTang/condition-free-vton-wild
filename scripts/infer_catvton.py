"""CatVTON baseline (official code and "mix" weights; 50 steps, guidance 2.5, seed 42).

Masks: the official AutoMasker ("upper") is applied to the person image resized to 768x1024; the mask is
then resized back to the original person size. Output size: the aspect ratio of the person image at about
768x1024 pixels with side lengths divisible by 64 (frame-aligned; e.g. 640x1024 for Street TryOn persons).
Studio persons are 768x1024 already, so the studio outputs are 768x1024.
Studio outputs are stored as "catvton", in-the-wild outputs as "catvton_pa".

Setup: clone https://github.com/Zheng-Chong/CatVTON into --repo and run in its environment.
  python infer_catvton.py --repo /path/to/CatVTON --split wild
"""
import argparse
import csv
import os
import sys
import time

import torch
from PIL import Image

from common import RESULTS, SEED, load_bench

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="path to the official CatVTON repository")
ap.add_argument("--split", choices=["studio", "wild"], default="wild")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

sys.path.insert(0, args.repo)
from huggingface_hub import snapshot_download  # noqa: E402
from model.cloth_masker import AutoMasker  # noqa: E402
from model.pipeline import CatVTONPipeline  # noqa: E402

repo = snapshot_download("zhengchong/CatVTON")
automasker = AutoMasker(densepose_ckpt=os.path.join(repo, "DensePose"), schp_ckpt=os.path.join(repo, "SCHP"), device="cuda")
pipe = CatVTONPipeline(attn_ckpt_version="mix", attn_ckpt=repo,
                       base_ckpt="booksforcharlie/stable-diffusion-inpainting",
                       device="cuda", weight_dtype=torch.float16, skip_safety_check=True)


def best_dims(w, h, target_area=768 * 1024, step=64):
    """Side lengths divisible by 64, area within [0.6, 1.1] x target; closest aspect ratio to the person."""
    r = w / h
    cands = []
    for H in range(640, 1601, step):
        W = max(step, round(H * r / step) * step)
        if 0.6 * target_area <= W * H <= 1.1 * target_area:
            cands.append((abs(W / H - r), abs(W * H - target_area), W, H))
    _, _, W, H = min(cands)
    return W, H


name = "catvton" if args.split == "studio" else "catvton_pa"
bench = load_bench()
pairs = bench[args.split]["pairs"][: args.limit or None]
out_dir = RESULTS / name / args.split
mask_dir = RESULTS / "_catvton_masks" / args.split
out_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
todo = [p for p in pairs if not (out_dir / f"{p['id']}.png").exists()]
print(f"[catvton] {args.split}: {len(todo)}/{len(pairs)} to do")
tlog = open(RESULTS / name / f"timing_{args.split}.csv", "a", newline="")
tw = csv.writer(tlog)
for p in todo:
    person = Image.open(p["person"]).convert("RGB")
    cloth = Image.open(p["cloth"]).convert("RGB")
    mpath = mask_dir / f"{p['id']}_mask.png"
    if not mpath.exists():
        automasker(person.resize((768, 1024)), "upper")["mask"].save(mpath)
    mask = Image.open(mpath).convert("L").resize(person.size, Image.NEAREST)
    W, H = best_dims(*person.size)
    torch.cuda.synchronize(); t0 = time.time()
    img = pipe(image=person, condition_image=cloth, mask=mask, num_inference_steps=50,
               guidance_scale=2.5, height=H, width=W,
               generator=torch.Generator(device="cuda").manual_seed(SEED))[0]
    torch.cuda.synchronize()
    img.save(out_dir / f"{p['id']}.png")
    tw.writerow([p["id"], W, H, round(time.time() - t0, 2)]); tlog.flush()
tlog.close()
print("[catvton] done")
