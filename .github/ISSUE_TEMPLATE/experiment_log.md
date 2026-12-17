---
name: PhD Experiment & Ablation Run
about: Track a controlled training/evaluation run for Tables II-V
title: "[EXP] <model_name> - <ablation_or_seed>"
labels: ["experiment", "thesis"]
---

## 1. Hypothesis & Target Table
- **Hypothesis tested:** (e.g., H1 Physics Prior / H2 SAR Cloud-Bin Scaling / H3 Diffusion vs GAN / H4 Uncertainty)
- **Target Paper Table:** Table II / III / IV / V
- **Git Commit / Branch:** `exp/...`

## 2. Dataset & Split Hygiene
- [ ] Scene-level train/val/test split verified (zero patch leakage across scenes)
- [ ] Per-band percentile normalization only (NO histogram equalization / colorization)
- [ ] Seeds evaluated: `[42, 1337, 2026]`

## 3. Cloud-Region KPIs (Mean +/- Std across seeds)
| Bin | PSNR (dB) | SSIM | RMSE | SAM (deg) | ERGAS | NDVI Err | HR@tau | Spearman rho |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Low (<20%) | | | | | | | | |
| Medium (20-50%) | | | | | | | | |
| High (>50%) | | | | | | | | |
| **Overall** | | | | | | | | |

## 4. Exact Clear-Pixel Preservation & Efficiency
- `max_clear_pixel_diff`: `0.0` (must be exact)
- Params (M):
- GFLOPs (256x256):
- Latency (s/tile):
