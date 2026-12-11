"""Label the in-the-wild input persons by difficulty (used for Table 7 and Table 8).

Labels are computed once per input person with YOLOv8-pose keypoints (confidence > 0.5); the inputs of the
methods are not changed.
  framing : full (an ankle is visible) / partial
  view    : side if shoulder width / torso length < 0.45, otherwise frontal
  arm_occ : yes if a wrist or elbow lies inside the torso quadrilateral (shoulders and hips)
  scale   : small if the person box is lower than 60% of the image height

Output: results/metrics/strata_wild_500.csv
Usage:  python stratify.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import METRICS, load_bench

pairs = load_bench()["wild"]["pairs"]

from ultralytics import YOLO  # noqa: E402

pose = YOLO("yolov8x-pose.pt")
LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LANK, RANK = 5, 6, 7, 8, 9, 10, 11, 12, 15, 16  # COCO keypoints


def inside(pt, poly):
    x, y = pt
    n, ok = len(poly), False
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1:
            ok = not ok
    return ok


labels = {}
for p in pairs:
    key = Path(p["person"]).stem
    if key in labels:
        continue
    img = Image.open(p["person"]).convert("RGB")
    W, H = img.size
    r = pose(img, verbose=False)[0]
    lab = {"person": key}
    if r.keypoints is None or len(r.boxes) == 0:
        labels[key] = {**lab, "pose_ok": 0}
        continue
    i = int(r.boxes.conf.argmax())
    kp = r.keypoints.xy[i].cpu().numpy(); cf = r.keypoints.conf[i].cpu().numpy()
    vis = cf > 0.5
    box = r.boxes.xyxy[i].cpu().numpy()
    lab["pose_ok"] = 1
    lab["framing"] = "full" if (vis[LANK] or vis[RANK]) else "partial"
    lab["scale"] = "small" if (box[3] - box[1]) < 0.6 * H else "normal"
    if vis[LSH] and vis[RSH] and (vis[LHIP] or vis[RHIP]):
        sh = np.linalg.norm(kp[LSH] - kp[RSH])
        hip_mid = np.mean([kp[j] for j in (LHIP, RHIP) if vis[j]], axis=0)
        torso = np.linalg.norm((kp[LSH] + kp[RSH]) / 2 - hip_mid)
        lab["view"] = "side" if sh / max(torso, 1e-6) < 0.45 else "frontal"
        poly = [kp[LSH], kp[RSH], kp[RHIP] if vis[RHIP] else hip_mid, kp[LHIP] if vis[LHIP] else hip_mid]
        lab["arm_occ"] = "yes" if any(vis[j] and inside(kp[j], poly) for j in (LWR, RWR, LEL, REL)) else "no"
    else:
        lab["view"] = "unknown"; lab["arm_occ"] = "unknown"
    labels[key] = lab

S = pd.DataFrame(labels.values())
METRICS.mkdir(parents=True, exist_ok=True)
S.to_csv(METRICS / "strata_wild_500.csv", index=False)
print(S.drop(columns="person").apply(lambda c: c.value_counts().to_dict()).to_string())
