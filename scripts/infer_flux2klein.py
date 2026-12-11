"""FLUX.2 [klein] (base, 4B) inference with reference images [person, garment], zero-shot or with a LoRA.

Same instruction and seed as Qwen-Image-Edit; the output follows the aspect ratio of the person image
at about one megapixel (frame-aligned).

Examples:
  python infer_flux2klein.py                                              # zero-shot, both benchmarks -> flux2klein
  python infer_flux2klein.py --lora models/flux_lora_mixed.safetensors \
      --name flux_lora_mixed --wild_limit 200 --studio_limit 200          # Supplementary S2
"""
import argparse
import csv
import time

import torch
from PIL import Image
from tqdm import tqdm

from common import PROMPT, RESULTS, SEED, SPLITS, dims_for_area, load_bench

ap = argparse.ArgumentParser()
ap.add_argument("--model_id", default="black-forest-labs/FLUX.2-klein-base-4B")
ap.add_argument("--splits", nargs="+", default=SPLITS)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--guidance", type=float, default=4.0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--wild_limit", type=int, default=0, help="use only the first N in-the-wild pairs")
ap.add_argument("--studio_limit", type=int, default=0, help="use only the first N studio pairs")
ap.add_argument("--name", default="flux2klein")
ap.add_argument("--lora", default=None, help="LoRA weights (.safetensors)")
args = ap.parse_args()

from diffusers import Flux2KleinPipeline  # noqa: E402

pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to("cuda")
if args.lora:
    pipe.load_lora_weights(args.lora)
    pipe.fuse_lora(lora_scale=1.0)
pipe.set_progress_bar_config(disable=True)

bench = load_bench()
for split in args.splits:
    out_dir = RESULTS / args.name / split
    out_dir.mkdir(parents=True, exist_ok=True)
    lim = args.limit or (args.wild_limit if split == "wild" else args.studio_limit)
    pairs = bench[split]["pairs"][: lim or None]
    todo = [p for p in pairs if not (out_dir / f"{p['id']}.png").exists()]
    print(f"[flux2klein] {split}: {len(todo)}/{len(pairs)} to do")
    tlog = open(RESULTS / args.name / f"timing_{split}.csv", "a", newline="")
    tw = csv.writer(tlog)
    for p in tqdm(todo, desc=split):
        person = Image.open(p["person"]).convert("RGB")
        cloth = Image.open(p["cloth"]).convert("RGB")
        W, H = dims_for_area(*person.size)
        torch.cuda.synchronize(); t0 = time.time()
        img = pipe(image=[person, cloth], prompt=PROMPT, height=H, width=W,
                   num_inference_steps=args.steps, guidance_scale=args.guidance,
                   generator=torch.Generator("cuda").manual_seed(SEED)).images[0]
        torch.cuda.synchronize()
        img.save(out_dir / f"{p['id']}.png")
        tw.writerow([p["id"], W, H, round(time.time() - t0, 2)]); tlog.flush()
    tlog.close()
print("[flux2klein] done; peak GPU memory %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
