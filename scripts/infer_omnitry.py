"""OmniTry baseline with the official code and default settings.

The script executes the model construction and generate() function of the official gradio_demo.py with
two changes: enable_model_cpu_offload() is replaced by moving the pipeline to the GPU (same result,
faster), and the configuration points to the clothes-specific LoRA (omnitry_v1_clothes).
Settings: object class "top clothes", 20 steps, guidance 30, seed 42. The official code returns an
image with the aspect ratio of the person image.

Setup: obtain the official code and checkpoints from https://omnitry.github.io/ (place them in --repo) and
run this script in the OmniTry environment.
  python infer_omnitry.py --repo /path/to/OmniTry
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEED, load_bench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="path to the official OmniTry repository")
ap.add_argument("--splits", nargs="+", default=["studio", "wild"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--lora", default="omnitry_v1_clothes.safetensors")
ap.add_argument("--name", default="omnitry")
args = ap.parse_args()

REPO = Path(args.repo).resolve()
lora = REPO / "checkpoints" / args.lora
assert lora.exists(), f"LoRA not found: {lora}"
cfg_src = (REPO / "configs/omnitry_v1_unified.yaml").read_text()
cfg_src = cfg_src.replace("model_root: checkpoints/FLUX.1-Fill-dev", f"model_root: {REPO / 'checkpoints/FLUX.1-Fill-dev'}")
cfg_src = "\n".join((f"lora_path: {lora}" if l.startswith("lora_path:") else l) for l in cfg_src.splitlines())
cfg = REPO / "configs/_batch.yaml"
cfg.write_text(cfg_src)

os.chdir(REPO)
sys.path.insert(0, str(REPO))
src = (REPO / "gradio_demo.py").read_text()
src = src.split("if __name__ == '__main__':")[0]
assert "pipeline.enable_model_cpu_offload()" in src, "the official code has changed; please check"
src = src.replace("pipeline.enable_model_cpu_offload()", "pipeline.to(device)")
src = src.replace("args = OmegaConf.load('configs/omnitry_v1_unified.yaml')", f"args = OmegaConf.load('{cfg}')")
ns = {"__name__": "omnitry_batch", "__file__": str(REPO / "gradio_demo.py")}
exec(compile(src, str(REPO / "gradio_demo.py"), "exec"), ns)
generate = ns["generate"]
torch = ns["torch"]

from PIL import Image  # noqa: E402

bench = load_bench()
for split in args.splits:
    out_dir = RESULTS / args.name / split
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = bench[split]["pairs"][: args.limit or None]
    todo = [p for p in pairs if not (out_dir / f"{p['id']}.png").exists()]
    print(f"[omnitry] {split}: {len(todo)}/{len(pairs)} to do")
    tlog = open(RESULTS / args.name / f"timing_{split}.csv", "a", newline="")
    tw = csv.writer(tlog)
    for p in todo:
        person = Image.open(p["person"]).convert("RGB")
        cloth = Image.open(p["cloth"]).convert("RGB")
        torch.cuda.synchronize(); t0 = time.time()
        img = generate(person, cloth, "top clothes", steps=20, guidance_scale=30, seed=SEED)
        torch.cuda.synchronize()
        img.save(out_dir / f"{p['id']}.png")
        tw.writerow([p["id"], img.width, img.height, round(time.time() - t0, 2)]); tlog.flush()
    tlog.close()
print("[omnitry] done")
