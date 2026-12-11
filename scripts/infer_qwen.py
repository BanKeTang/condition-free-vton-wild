"""Qwen-Image-Edit-2511 inference (zero-shot or with a LoRA), with three modes.

  --mode default : the pipeline's default output size, which follows the last reference image
                   (the garment image, 3:4 -> 896x1184). Used for the framing analysis (Table 2).
  --mode plain   : frame-aligned output; the output follows the aspect ratio of the person image
                   at about one megapixel (side lengths rounded to multiples of 32).
  --mode pg      : frame-aligned output + parsing-guided latent preservation (training-free).

Parsing-guided latent preservation (PG):
  1. A clothes parser (SegFormer-B2) defines the editable region on the person image:
     upper garment, dress, arms, and scarf, dilated by 4% of the image height, minus face, hair,
     hat, and sunglasses. If the editable region covers less than 1% of the image before dilation,
     PG is skipped and the sample is generated as in plain mode.
  2. During the first 90% of the denoising steps, latents outside the editable region are replaced
     by the person-image latent noised to the current level, x_t = (1 - sigma) x0 + sigma eps,
     using the same noise eps that initializes generation.
  3. The token mask has a one-token margin and a soft outer ring; the last 10% of the steps are
     unconstrained so that the model can blend the region boundary.

Examples:
  python infer_qwen.py --lora none  --mode default --splits studio wild     # -> results/images/base
  python infer_qwen.py --lora none  --mode plain   --splits wild            # -> base_pa
  python infer_qwen.py --lora mixed --lora_path models/lora_mixed.safetensors --mode plain   # -> lora_new_pa
  python infer_qwen.py --lora mixed --lora_path models/lora_mixed.safetensors --mode pg      # -> lora_new_pg
"""
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from common import LBL, MODELS_DIR, PROMPT, RESULTS, SEED, HumanParser, dilate, dims_for_area, load_bench

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", default=str(MODELS_DIR / "Qwen-Image-Edit-2511"),
                help="local path or Hugging Face id of Qwen-Image-Edit-2511")
ap.add_argument("--splits", nargs="+", default=["wild"])
ap.add_argument("--mode", choices=["default", "plain", "pg"], default="plain")
ap.add_argument("--lora", choices=["none", "mixed", "studio"], default="none",
                help="only selects the output folder name; the weights are given by --lora_path")
ap.add_argument("--lora_path", default=None)
ap.add_argument("--name", default=None, help="override the output folder name")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--cfg", type=float, default=4.0)
ap.add_argument("--dilate", type=float, default=0.04, help="dilation radius of the editable region (fraction of image height)")
ap.add_argument("--blend_until", type=float, default=0.9, help="fraction of steps with latent replacement")
ap.add_argument("--min_frac", type=float, default=0.01, help="minimum editable area before dilation")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--save_masks", type=int, default=20)
args = ap.parse_args()
if args.lora != "none" and not args.lora_path:
    ap.error("--lora_path is required when --lora is not 'none'")

base = {"none": "base", "mixed": "lora_new", "studio": "lora_old"}[args.lora]
name = args.name or base + {"default": "", "plain": "_pa", "pg": "_pg"}[args.mode]

dev, dt = "cuda", torch.bfloat16
from diffusers import QwenImageEditPlusPipeline  # noqa: E402
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402

pipe = QwenImageEditPlusPipeline.from_pretrained(args.model_path, torch_dtype=dt).to(dev)
if args.lora_path:
    pipe.load_lora_weights(args.lora_path)
    pipe.fuse_lora(lora_scale=1.0)
pipe.set_progress_bar_config(disable=True)
parser = HumanParser(dev) if args.mode == "pg" else None
C = pipe.transformer.config.in_channels // 4  # 16 latent channels


def edit_mask(person):
    lab = parser(person)
    edit = np.isin(lab, [LBL["upper"], LBL["dress"], LBL["larm"], LBL["rarm"], LBL["scarf"]])
    frac = float(edit.mean())
    edit = dilate(edit, int(args.dilate * person.height))
    edit &= ~np.isin(lab, [LBL["face"], LBL["hair"], LBL["hat"], LBL["sunglasses"]])
    return edit, frac


def token_mask(edit, W, H):
    """Pixel mask -> packed-token mask of shape (1, (H/16)*(W/16), 1), soft at the outer border."""
    m = torch.from_numpy(edit.astype(np.float32))[None, None]
    m = F.interpolate(m, size=(H, W), mode="nearest")
    m = F.max_pool2d(m, 16)                              # any coverage -> editable token
    m = F.max_pool2d(m, 3, stride=1, padding=1)          # one-token margin
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
    m = torch.maximum(m, F.conv2d(m, k[None, None], padding=1))  # soft outer ring
    return m.clamp(0, 1).flatten(2).transpose(1, 2).to(dev, dt), m[0, 0]


bench = load_bench()
for split in args.splits:
    out_dir = RESULTS / name / split
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = bench[split]["pairs"][: args.limit or None]
    todo = [p for p in pairs if not (out_dir / f"{p['id']}.png").exists()]
    print(f"[qwen-{args.mode}] {split}: {len(todo)}/{len(pairs)} to do -> {out_dir}")
    tlog = open(out_dir.parent / f"timing_{split}.csv", "a", newline="")
    tw = csv.writer(tlog)
    for k, p in enumerate(tqdm(todo, desc=split)):
        person = Image.open(p["person"]).convert("RGB")
        cloth = Image.open(p["cloth"]).convert("RGB")
        gen = torch.Generator(dev).manual_seed(SEED)
        torch.cuda.synchronize(); t0 = time.time()

        if args.mode == "default":
            with torch.inference_mode():
                img = pipe(image=[person, cloth], prompt=PROMPT, negative_prompt="", true_cfg_scale=args.cfg,
                           num_inference_steps=args.steps, guidance_scale=1.0, generator=gen).images[0]
            used = "default"
        else:
            W, H = dims_for_area(*person.size)
            h, w = H // 8, W // 8
            g = torch.Generator(dev).manual_seed(SEED)
            noise = pipe._pack_latents(randn_tensor((1, 1, C, h, w), generator=g, device=dev, dtype=dt), 1, C, h, w)
            cb, used = None, "plain"
            if args.mode == "pg":
                edit, frac = edit_mask(person)
                if frac >= args.min_frac:
                    used = "pg"
                    m_tok, m_vis = token_mask(edit, W, H)
                    with torch.no_grad():
                        img_t = pipe.image_processor.preprocess(person, H, W).unsqueeze(2).to(dev, dt)
                        x0 = pipe._encode_vae_image(img_t, generator=None)
                    x0 = pipe._pack_latents(x0, 1, C, h, w)
                    n_blend = int(round(args.blend_until * args.steps))

                    def cb(pp, i, t, kw, x0=x0, m=m_tok, eps=noise, n_blend=n_blend):
                        if i + 1 <= n_blend:
                            s = pp.scheduler.sigmas[i + 1].to(dev, dt)
                            known = (1 - s) * x0 + s * eps
                            kw["latents"] = m * kw["latents"] + (1 - m) * known
                        return kw

                    if k < args.save_masks:
                        (out_dir.parent / "_masks").mkdir(exist_ok=True)
                        vis = (m_vis.numpy() * 255).astype(np.uint8)
                        Image.fromarray(vis).resize((W, H), Image.NEAREST).save(
                            out_dir.parent / "_masks" / f"{split}_{p['id']}.png")
            with torch.inference_mode():
                img = pipe(image=[person, cloth], prompt=PROMPT, negative_prompt="", true_cfg_scale=args.cfg,
                           num_inference_steps=args.steps, guidance_scale=1.0, height=H, width=W,
                           generator=gen, latents=noise.clone(),
                           callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"]).images[0]
        torch.cuda.synchronize()
        img.save(out_dir / f"{p['id']}.png")
        tw.writerow([p["id"], img.width, img.height, used, round(time.time() - t0, 2)]); tlog.flush()
    tlog.close()
print("[qwen] done; peak GPU memory %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
