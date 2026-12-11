"""Compute all automatic metrics for every method and sample.

Studio benchmark (VITON-HD; reference = a different model wearing the target garment):
  SSIM / LPIPS against the reference image at 512x512, FID at 256x256 (LANCZOS, torch-fidelity).
Both benchmarks:
  CLIP_I     CLIP ViT-B/32 (projected features), output vs. garment image
  DINO       DINOv2 ViT-B/14, output vs. input person image (global consistency)
  Face       ArcFace cosine similarity of the largest face, output vs. input person image
  BG_LPIPS / BG_SSIM / BG_PSNR
             outside the person mask (dilated by 2% of the image height), at 768 px on the long side,
             output resized to the input frame
  LB_LPIPS   skirt / pants / legs / shoes region, excluding a dilated band around upper-body labels;
             NaN when the region covers less than 2% of the image
  G_CLIP / G_DINO
             top-or-dress region of the output (other pixels set to white), square-padded, vs. the
             square-padded garment image; no_garment = 1 if this region covers less than 0.5% of the image
Region masks come from the parser selected with --parser (default: the independent evaluation parser).

Usage:
  python compute_metrics.py                                   # all available methods, both benchmarks
  python compute_metrics.py --methods lora_new_pa --splits wild
  python compute_metrics.py --splits wild --dilate_frac 0.04  # sensitivity analysis (Supplementary S3)
  python compute_metrics.py --parser segformer                # parser used by PG (Supplementary S1)
Outputs: results/metrics/per_sample_{split}_{parser}[ _d{frac}].csv, summary_{...}.json / .md
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from common import (METRICS, LBL, PARSERS, SPLITS, HumanParser, available_methods, dilate, erode,
                    load_bench, pred_path)

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=SPLITS)
ap.add_argument("--methods", nargs="+", default=None)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--skip_face", action="store_true")
ap.add_argument("--skip_fid", action="store_true")
ap.add_argument("--work_long", type=int, default=768, help="long side of the working resolution for region metrics")
ap.add_argument("--parser", choices=list(PARSERS), default="fashn",
                help="parser for region metrics; fashn = independent of the parser used by PG")
ap.add_argument("--dilate_frac", type=float, default=0.02, help="dilation radius of the person mask (fraction of image height)")
args = ap.parse_args()

dev = "cuda"
METRICS.mkdir(parents=True, exist_ok=True)
(METRICS / "parse_cache").mkdir(exist_ok=True)

# ---------------------------------------------------------------- models
print("[metrics] loading CLIP / DINO / LPIPS / parser ...")
from transformers import CLIPModel, CLIPProcessor
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

try:
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(dev).eval()
    DINO_SRC = "torch.hub dinov2_vitb14"
except Exception as e:  # fallback: same weights from HF cache
    print("  torch.hub dinov2 failed, falling back to HF facebook/dinov2-base:", e)
    from transformers import Dinov2Model
    _hf = Dinov2Model.from_pretrained("facebook/dinov2-base").to(dev).eval()
    dino = lambda x: _hf(pixel_values=x).pooler_output
    DINO_SRC = "HF facebook/dinov2-base"
from torchvision import transforms
dino_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

import lpips
lpips_scalar = lpips.LPIPS(net="alex", verbose=False).to(dev)
lpips_map = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev)
from skimage.metrics import structural_similarity as sk_ssim

parser = HumanParser(dev, *PARSERS[args.parser])
SUF = f"_{args.parser}"
if args.dilate_frac != 0.02:
    SUF += f"_d{args.dilate_frac}"

face_app = None
if not args.skip_face:
    try:
        from insightface.app import FaceAnalysis
        face_app = FaceAnalysis(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        face_app.prepare(ctx_id=0, det_size=(640, 640))
    except Exception as e:
        print("  !! insightface unavailable, Face metric skipped:", e)
import cv2


# ---------------------------------------------------------------- feature helpers
def _unit(x):
    return x / x.norm(dim=-1, keepdim=True)


@torch.no_grad()
def clip_feats(img):
    """Unit-norm projected CLIP image features (same as get_image_features)."""
    inp = clip_proc(images=img, return_tensors="pt").to(dev)
    vis = clip_model.vision_model(pixel_values=inp["pixel_values"])
    return _unit(clip_model.visual_projection(vis.pooler_output))[0]


@torch.no_grad()
def dino_feat(img):
    return _unit(dino(dino_tf(img).unsqueeze(0).to(dev)))[0]


def face_emb(img):
    if face_app is None:
        return None
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    faces = face_app.get(bgr)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    e = torch.tensor(f.embedding)
    return e / e.norm()


def cos(a, b):
    return float((a * b).sum())


def pad_square(im, fill=255):
    s = max(im.size)
    c = Image.new("RGB", (s, s), (fill,) * 3)
    c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return c


def garment_crop(img, lab):
    m = np.isin(lab, [LBL["upper"], LBL["dress"]])
    frac = float(m.mean())
    if frac < 0.005:
        return None, frac
    ys, xs = np.where(m)
    arr = np.array(img).copy()
    arr[~m] = 255
    crop = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return pad_square(crop), frac


def parse_cached(img, key):
    p = METRICS / "parse_cache" / f"{args.parser}_{key}.png"
    if p.exists():
        lab = np.array(Image.open(p))
        if lab.shape == (img.height, img.width):
            return lab
    lab = parser(img)
    Image.fromarray(lab).save(p)
    return lab


def to_t(arr):
    return torch.tensor(arr).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(dev)


@torch.no_grad()
def region_scores(pred_arr, ref_arr, mask, prefix, with_ssim_psnr=True):
    out = {}
    if mask.mean() < 0.02:
        return {f"{prefix}_LPIPS": np.nan, **({f"{prefix}_SSIM": np.nan, f"{prefix}_PSNR": np.nan} if with_ssim_psnr else {})}
    lp = lpips_map(to_t(pred_arr), to_t(ref_arr))[0, 0].cpu().numpy()
    out[f"{prefix}_LPIPS"] = float(lp[mask].mean())
    if with_ssim_psnr:
        _, S = sk_ssim(pred_arr, ref_arr, channel_axis=2, data_range=255, full=True)
        out[f"{prefix}_SSIM"] = float(S.mean(axis=2)[mask].mean())
        mse = float(((pred_arr.astype(np.float64) - ref_arr.astype(np.float64)) ** 2)[mask].mean())
        out[f"{prefix}_PSNR"] = 10 * math.log10(255 ** 2 / max(mse, 1e-10))
    return out


def work_size(w, h, long=args.work_long):
    s = long / max(w, h)
    return max(8, int(round(w * s / 8)) * 8), max(8, int(round(h * s / 8)) * 8)


def load512(path):
    return np.array(Image.open(path).convert("RGB").resize((512, 512), Image.LANCZOS))


# ---------------------------------------------------------------- main loop
bench = load_bench()
for split in args.splits:
    methods = args.methods or available_methods(split)
    pairs = bench[split]["pairs"][: args.limit or None]
    print(f"\n[metrics] {split}: {len(pairs)} pairs, methods={methods}")
    csv_path = METRICS / f"per_sample_{split}{SUF}.csv"
    old = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    if len(old):
        old = old[~old["method"].isin(methods)]  # recompute requested methods
    rows = []
    cache = {}
    t0 = time.time()
    for pair in tqdm(pairs, desc=split):
        pid = pair["id"]
        person = Image.open(pair["person"]).convert("RGB")
        cloth = Image.open(pair["cloth"]).convert("RGB")
        pkey = f"{split}_person_{Path(pair['person']).stem}"
        if pkey not in cache:
            lab_p = parse_cached(person, pkey)
            W, H = work_size(*person.size)
            lab_w = np.array(Image.fromarray(lab_p).resize((W, H), Image.NEAREST))
            r = max(2, int(args.dilate_frac * H))
            body = lab_w != LBL["bg"]
            bg_mask = ~dilate(body, r)
            upper_like = np.isin(lab_w, [LBL["upper"], LBL["dress"], LBL["larm"], LBL["rarm"], LBL["belt"], LBL["scarf"]])
            lower = np.isin(lab_w, [LBL["skirt"], LBL["pants"], LBL["lleg"], LBL["rleg"], LBL["lshoe"], LBL["rshoe"]])
            lower = erode(lower & ~dilate(upper_like, r), 2)
            cache[pkey] = dict(
                person_arr=np.array(person.resize((W, H), Image.BICUBIC)), WH=(W, H),
                bg=bg_mask, lower=lower, dino=dino_feat(person), face=face_emb(person),
                ar=person.width / person.height,
            )
        P = cache[pkey]
        ckey = f"cloth_{Path(pair['cloth']).stem}"
        if ckey not in cache:
            sq = pad_square(cloth)
            cache[ckey] = dict(clip=clip_feats(cloth), clip_sq=clip_feats(sq), dino_sq=dino_feat(sq))
        C = cache[ckey]
        gt512 = load512(pair["gt"]) if split == "studio" else None

        for m in methods:
            pp = pred_path(m, split, pid)
            if not pp.exists():
                continue
            pred = Image.open(pp).convert("RGB")
            row = dict(split=split, id=pid, method=m, pred_w=pred.width, pred_h=pred.height,
                       ar_diff=abs(pred.width / pred.height - P["ar"]))
            # --- reference-based metrics (studio)
            if split == "studio":
                pr512 = np.array(pred.resize((512, 512), Image.LANCZOS))
                row["SSIM"] = float(sk_ssim(pr512, gt512, channel_axis=2, data_range=255))
                with torch.no_grad():
                    row["LPIPS"] = float(lpips_scalar(to_t(pr512), to_t(gt512)).item())
            row["CLIP_I"] = cos(clip_feats(pred), C["clip"])
            row["DINO"] = cos(dino_feat(pred), P["dino"])
            fe = face_emb(pred) if P["face"] is not None else None
            row["Face"] = cos(fe, P["face"]) if fe is not None else np.nan
            # --- region preservation (output resized to the input person frame)
            pred_w = np.array(pred.resize(P["WH"], Image.BICUBIC))
            row.update(region_scores(pred_w, P["person_arr"], P["bg"], "BG"))
            row.update(region_scores(pred_w, P["person_arr"], P["lower"], "LB", with_ssim_psnr=False))
            # --- garment-region fidelity
            lab_pred = parser(pred)
            crop, frac = garment_crop(pred, lab_pred)
            row["garment_frac"] = frac
            row["no_garment"] = int(crop is None)
            if crop is not None:
                row["G_CLIP"] = cos(clip_feats(crop), C["clip_sq"])
                row["G_DINO"] = cos(dino_feat(crop), C["dino_sq"])
            else:
                row["G_CLIP"] = row["G_DINO"] = np.nan
            rows.append(row)

    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print(f"[metrics] wrote {csv_path} ({len(rows)} new rows, {time.time() - t0:.0f}s)")

    # --- FID (studio): 256x256 LANCZOS, torch-fidelity
    fid = {}
    if split == "studio" and not args.skip_fid and not args.limit and args.dilate_frac == 0.02:
        import torch_fidelity
        gt_dir = METRICS / "fid/gt_studio_256"
        gt_dir.mkdir(parents=True, exist_ok=True)
        for pair in pairs:
            d = gt_dir / f"{pair['id']}.png"
            if not d.exists():
                Image.open(pair["gt"]).convert("RGB").resize((256, 256), Image.LANCZOS).save(d)
        for m in sorted(df["method"].unique()):
            pdir = METRICS / f"fid/pred_{m}_256"
            pdir.mkdir(parents=True, exist_ok=True)
            for pair in pairs:
                src, d = pred_path(m, split, pair["id"]), pdir / f"{pair['id']}.png"
                if src.exists() and not d.exists():
                    Image.open(src).convert("RGB").resize((256, 256), Image.LANCZOS).save(d)
            try:
                r = torch_fidelity.calculate_metrics(input1=str(pdir), input2=str(gt_dir), cuda=True, fid=True, verbose=False)
                fid[m] = float(r["frechet_inception_distance"])
            except Exception as e:
                print("  FID failed for", m, e)
        print("[metrics] FID:", {k: round(v, 2) for k, v in fid.items()})

    # --- summary: per-method means (statistical tests: make_tables.py)
    cols = [c for c in ["SSIM", "LPIPS", "CLIP_I", "DINO", "Face", "BG_LPIPS", "BG_SSIM", "BG_PSNR",
                        "LB_LPIPS", "G_CLIP", "G_DINO", "no_garment", "ar_diff"] if c in df.columns]
    summ = {}
    for m, g in df.groupby("method"):
        summ[m] = {"n": int(len(g)), **{c: [float(g[c].mean()), int(g[c].notna().sum())] for c in cols}}
        if m in fid:
            summ[m]["FID"] = fid[m]
    meta = {"dino": DINO_SRC, "clip": "openai/clip-vit-base-patch32 (projected)",
            "parser": PARSERS[args.parser][0], "dilate_frac": args.dilate_frac, "work_long": args.work_long}
    (METRICS / f"summary_{split}{SUF}.json").write_text(json.dumps({"meta": meta, "methods": summ}, indent=1))
    show = cols + (["FID"] if fid else [])
    lines = ["| method | " + " | ".join(show) + " |", "|" + "---|" * (len(show) + 1)]
    for m in summ:
        cells = [(f"{summ[m][c]:.2f}" if c == "FID" else f"{summ[m][c][0]:.4f}") if c in summ[m] else "" for c in show]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (METRICS / f"summary_{split}{SUF}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
print("\n[metrics] done")
