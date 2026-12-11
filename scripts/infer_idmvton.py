"""IDM-VTON baseline through the start_tryon() function of the official Gradio demo.

Settings: automatic mask generation and automatic cropping enabled, garment description "upper clothes",
30 denoising steps, seed 42. With automatic cropping, the official function pastes the result back into
the original person image, so outputs have the size of the person image.

Setup: clone https://github.com/yisol/IDM-VTON into --repo, download its checkpoints as described there,
and run this script in its environment. The demo file is executed without its Gradio interface.
  python infer_idmvton.py --repo /path/to/IDM-VTON --split wild
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEED, load_bench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="path to the official IDM-VTON repository")
ap.add_argument("--split", choices=["studio", "wild"], default="wild")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

demo_dir = Path(args.repo).resolve() / "gradio_demo"
os.chdir(demo_dir)
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(demo_dir.parent))
src = (demo_dir / "app.py").read_text()
cut = src.find("image_blocks")
assert cut > 0, "the official demo has changed; please check"
ns = {"__name__": "idm_batch", "__file__": str(demo_dir / "app.py")}
exec(compile(src[:cut], str(demo_dir / "app.py"), "exec"), ns)
start_tryon = ns["start_tryon"]

from PIL import Image  # noqa: E402

bench = load_bench()
pairs = bench[args.split]["pairs"][: args.limit or None]
out_dir = RESULTS / "idmvton" / args.split
out_dir.mkdir(parents=True, exist_ok=True)
todo = [p for p in pairs if not (out_dir / f"{p['id']}.png").exists()]
print(f"[idmvton] {args.split}: {len(todo)}/{len(pairs)} to do")
for p in todo:
    person = Image.open(p["person"]).convert("RGB")
    cloth = Image.open(p["cloth"]).convert("RGB")
    img, _ = start_tryon({"background": person, "layers": None, "composite": None}, cloth,
                         "upper clothes", True, True, 30, SEED)
    img.save(out_dir / f"{p['id']}.png")
print("[idmvton] done")
