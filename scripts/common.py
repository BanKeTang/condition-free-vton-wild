"""Shared paths, constants, and helpers.

Directory layout (all configurable through environment variables):
  DATA_ROOT    VITON-HD and Street TryOn images (default: ./data)
  RESULTS_DIR  generated images, one folder per method: <method>/<split>/<id>.png (default: ./results/images)
  METRICS_DIR  metric outputs (default: ./results/metrics)
  MODELS_DIR   local model checkpoints (default: ./models)
"""
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO / "data"))
RESULTS = Path(os.environ.get("RESULTS_DIR", REPO / "results/images"))
METRICS = Path(os.environ.get("METRICS_DIR", REPO / "results/metrics"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", REPO / "models"))
BENCH = REPO / "benchmark/pairs.json"
USER_STUDY = REPO / "results/userstudy"

PROMPT = "Put the clothes from image 2 onto the person in image 1"
SEED = 42
SPLITS = ["studio", "wild"]

# Method folder names used throughout the code and in the released results
METHODS = [
    "base",              # Qwen-Image-Edit-2511 zero-shot, default output size (follows the garment image)
    "base_pa",           # Qwen-Image-Edit-2511 zero-shot, frame-aligned (output follows the person image)
    "lora_new",          # Qwen-Image-Edit-2511 + mixed-data LoRA, default output size
    "lora_new_pa",       # Qwen-Image-Edit-2511 + mixed-data LoRA, frame-aligned (main result)
    "lora_new_pg",       # mixed-data LoRA + parsing-guided latent preservation (PG)
    "lora_old",          # Qwen-Image-Edit-2511 + studio-only LoRA, default output size
    "lora_old_pa",       # Qwen-Image-Edit-2511 + studio-only LoRA, frame-aligned
    "flux2klein",        # FLUX.2 [klein] base 4B zero-shot, frame-aligned
    "flux_lora_studio",  # FLUX.2 [klein] + studio-only LoRA (Supplementary S2)
    "flux_lora_mixed",   # FLUX.2 [klein] + mixed-data LoRA (Supplementary S2)
    "catvton",           # CatVTON (studio benchmark)
    "catvton_pa",        # CatVTON, frame-aligned (in-the-wild benchmark)
    "idmvton",           # IDM-VTON
    "omnitry",           # OmniTry
]

# segformer_b2_clothes label ids (used by PG at inference and as the common label space for evaluation)
LBL = dict(bg=0, hat=1, hair=2, sunglasses=3, upper=4, skirt=5, pants=6, dress=7, belt=8,
           lshoe=9, rshoe=10, face=11, lleg=12, rleg=13, larm=14, rarm=15, bag=16, scarf=17)
PARSER_ID = "mattmdjaga/segformer_b2_clothes"

# Independent evaluation parser (different model and training data from the PG parser),
# mapped to the label space above.
FASHN_ID = "fashn-ai/fashn-human-parser"
# fashn: 0 bg,1 face,2 hair,3 top,4 dress,5 skirt,6 pants,7 belt,8 bag,9 hat,10 scarf,11 glasses,
#        12 arms,13 hands,14 legs,15 feet,16 torso(skin),17 jewelry
FASHN_TO_LBL = np.array([LBL["bg"], LBL["face"], LBL["hair"], LBL["upper"], LBL["dress"], LBL["skirt"],
                         LBL["pants"], LBL["belt"], LBL["bag"], LBL["hat"], LBL["scarf"], LBL["sunglasses"],
                         LBL["larm"], LBL["larm"], LBL["lleg"], LBL["lshoe"], LBL["larm"], LBL["bag"]],
                        dtype=np.uint8)
PARSERS = {"segformer": (PARSER_ID, None), "fashn": (FASHN_ID, FASHN_TO_LBL)}


def load_bench():
    """Load the benchmark pairs and resolve image paths against DATA_ROOT."""
    with open(BENCH) as f:
        bench = json.load(f)
    for split in SPLITS:
        for p in bench[split]["pairs"]:
            for k in ("person", "cloth", "gt"):
                if k in p:
                    p[k] = str(DATA_ROOT / p[k])
    return bench


def pred_path(method, split, pid):
    return RESULTS / method / split / f"{pid}.png"


def available_methods(split):
    out = []
    for m in METHODS:
        d = RESULTS / m / split
        if d.is_dir() and any(d.glob("*.png")):
            out.append(m)
    return out


def dims_for_area(w, h, area=1024 * 1024, multiple=32):
    """Keep the aspect ratio of (w, h) at about `area` pixels, side lengths rounded to `multiple`."""
    ratio = w / h
    W = (area * ratio) ** 0.5
    H = W / ratio
    return int(round(W / multiple) * multiple), int(round(H / multiple) * multiple)


class HumanParser:
    """SegFormer human / clothes parser; optionally maps its labels to the LBL space."""

    def __init__(self, device="cuda", model_id=PARSER_ID, label_map=None):
        import torch
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.label_map = label_map
        self.proc = SegformerImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(device).eval()
        self.device = device

    def __call__(self, img):
        torch = self.torch
        import torch.nn.functional as F
        with torch.no_grad():
            inputs = self.proc(images=img, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits
            up = F.interpolate(logits, size=(img.height, img.width), mode="bilinear", align_corners=False)
        lab = up.argmax(1)[0].cpu().numpy().astype(np.uint8)
        return self.label_map[lab] if self.label_map is not None else lab


def dilate(mask, radius):
    import cv2
    if radius <= 0:
        return mask.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def erode(mask, radius):
    import cv2
    if radius <= 0:
        return mask.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(mask.astype(np.uint8), k) > 0
