# Condition-Free Virtual Try-On in the Wild

Code, benchmark pairs, per-sample metrics, and generated results for the paper

> **Condition-Free Virtual Try-On in the Wild: An Empirical Study of Parameter-Efficient Adaptation of Image Editing Models**
> Yanan Xu, Yunhai Dai

The repository contains everything needed to reproduce the reported numbers from the generated images:

| Folder | Content |
|---|---|
| `benchmark/pairs.json` | The two benchmarks: 512 VITON-HD pairs (studio) and 500 Street TryOn pairs (100 persons × 5 garments, in the wild) |
| `scripts/` | Inference scripts for all methods, metric computation, stratification, tables, and the user-study analysis |
| `results/metrics/` | Per-sample metrics of all methods (the source of every table in the paper) |
| `results/userstudy/` | Anonymized user-study responses and the question list |
| Release assets | Generated images of all methods (see [Generated results](#generated-results)) |

## Setup

```bash
git clone <this repository>
cd <repository>
pip install -r requirements.txt
```

The metric computation needs a GPU. `make_tables.py` and `userstudy.py` only read the CSV files and run on a CPU.

### Data

Download the datasets from their original sources and arrange them as follows (paths in `benchmark/pairs.json` are relative to `DATA_ROOT`, default `./data`):

```
data/
├── zalando-hd-resized/train/{image,cloth}/   # VITON-HD
└── street_tryon/validation/image/            # Street TryOn
```

- VITON-HD: https://github.com/shadow2496/VITON-HD
- Street TryOn: https://github.com/cuiaiyu/street-tryon-benchmark

The studio pairs combine a person image and a garment image from the VITON-HD training split; `gt` is a different model wearing the target garment and serves as the reference for SSIM, LPIPS, and FID. The in-the-wild pairs combine Street TryOn validation persons with VITON-HD garments; the first 200 pairs (40 persons) form the subset used for the training-data comparison and the FLUX.2 [klein] LoRAs.

## Reproducing the tables

```bash
cd scripts
python make_tables.py      # Tables 2, 3, 4, 7, 8 and Supplementary Tables S1–S5, S7, with person-level tests
python userstudy.py        # Tables 5 and 6, chi-square and participant-level tests
```

Significance tests are two-sided Wilcoxon signed-rank tests on per-person means (one-sided participant-level tests for the user study); confidence intervals are obtained with a person-level (participant-level) bootstrap with 10,000 resamples.

## Recomputing the metrics

Download the generated results (below) into `results/images/<method>/<split>/<id>.png`, then:

```bash
cd scripts
python compute_metrics.py                                  # main metrics, independent evaluation parser
python compute_metrics.py --splits wild --dilate_frac 0.04 # sensitivity to the mask dilation (S3)
python compute_metrics.py --splits wild --parser segformer # parser used by PG (S1)
python stratify.py                                         # pose / occlusion / framing labels (Table 7)
```

Metrics (see the docstring of `compute_metrics.py` for details):

| Name in code | Name in paper | Meaning |
|---|---|---|
| `G_CLIP`, `G_DINO` | G-CLIP, G-DINO | garment-region fidelity: top-or-dress region of the output vs. the garment image |
| `DINO` | DINO | global consistency with the input person image |
| `Face` | Face | ArcFace similarity with the input person |
| `BG_LPIPS`, `BG_SSIM`, `BG_PSNR` | BG-LPIPS, BG-SSIM, BG-PSNR | background preservation outside the dilated person mask |
| `LB_LPIPS` | LB-LPIPS | preservation of lower-body garments, legs, and feet (defined when the region covers at least 2% of the image) |
| `CLIP_I` | CLIP-I | whole-image CLIP similarity with the garment image |
| `SSIM`, `LPIPS`, FID | SSIM, LPIPS, FID | studio only, against the reference image |

## Running inference

| Method folder | Paper | Script |
|---|---|---|
| `base`, `lora_new` | Qwen-Image-Edit zero-shot / + LoRA, default output size (Table 2) | `infer_qwen.py --mode default` |
| `base_pa`, `lora_new_pa`, `lora_old_pa` | frame-aligned zero-shot / mixed-data LoRA / studio-only LoRA | `infer_qwen.py --mode plain` |
| `lora_new_pg` | Ours + PG | `infer_qwen.py --mode pg` |
| `flux2klein`, `flux_lora_studio`, `flux_lora_mixed` | FLUX.2 [klein] zero-shot / + LoRAs | `infer_flux2klein.py` |
| `catvton` (studio), `catvton_pa` (in the wild) | CatVTON | `infer_catvton.py` |
| `idmvton` | IDM-VTON | `infer_idmvton.py` |
| `omnitry` | OmniTry | `infer_omnitry.py` |

All methods use the instruction "Put the clothes from image 2 onto the person in image 1" where applicable and seed 42. The baseline scripts call the official code of each method (paths given with `--repo`); the scripts were lightly cleaned for release (paths and comments).

## Generated results

The generated images are attached to the GitHub release as one archive per method and benchmark (`<method>_<split>.zip`, containing `<method>/<split>/<id>.png`, where `<id>` is the pair id in `benchmark/pairs.json`). Unzip them into `results/images/`.

| Archive | Images |
|---|---|
| `base_studio`, `lora_new_studio`, `flux2klein_studio`, `catvton_studio`, `idmvton_studio`, `omnitry_studio` | 512 studio pairs |
| `flux_lora_studio_studio`, `flux_lora_mixed_studio` | first 200 studio pairs |
| `base_wild`, `base_pa_wild`, `lora_new_wild`, `lora_new_pa_wild`, `lora_new_pg_wild`, `flux2klein_wild`, `catvton_pa_wild`, `idmvton_wild`, `omnitry_wild` | 500 in-the-wild pairs |
| `lora_old_pa_wild`, `flux_lora_studio_wild`, `flux_lora_mixed_wild` | first 200 in-the-wild pairs |

## License

The code is released under the MIT License. The generated images are derived from VITON-HD and Street TryOn and are provided for non-commercial research purposes only, subject to the licenses of these datasets.

## Citation

```bibtex
@article{xu2026conditionfree,
  title   = {Condition-Free Virtual Try-On in the Wild: An Empirical Study of Parameter-Efficient Adaptation of Image Editing Models},
  author  = {Xu, Yanan and Dai, Yunhai},
  note    = {Under review},
  year    = {2026}
}
```
