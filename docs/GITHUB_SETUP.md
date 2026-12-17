# GitHub Repository & Environment Setup Guide

## 1. Connect This Local Repository to GitHub

This workspace (`b:\gdp`) is initialized as a local Git repository on branch `main`.

### Connected GitHub Repository
- **GitHub Account:** `KDSL1`
- **Repository:** `https://github.com/KDSL1/liss4-cloud-removal-phd`
- **Live Colab GPU Notebook:** `https://colab.research.google.com/github/KDSL1/liss4-cloud-removal-phd/blob/main/notebooks/LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb`

```powershell
git push origin main
```

### Option B: Create & Push via GitHub CLI (`gh`)
Install GitHub CLI if desired (`winget install --id GitHub.cli`), authenticate, and publish in one step:

```powershell
gh auth login
gh repo create liss4-cloud-removal-phd --private --source=. --remote=origin --push
```

## 2. Branching Strategy for PhD Reproducibility

- `main`: Always green CI; holds verified KPI engine, tested models, and reproducible table generation scripts.
- `exp/<model>-<variant>`: Feature/experiment branches (e.g., `exp/ppn-perband-a`, `exp/diffusion-sas-ddim`).
- Tag thesis milestones cleanly: `v0.1-mvp1`, `v0.2-gan-benchmark`, `v0.3-diffusion-ablations`, `v1.0-thesis-submission`.

## 3. Compute Environment Notes (Local CPU vs. GPU Training)

- **Local Machine (Verified):** Python 3.13.12 with `torch 2.12.0+cpu`, `rasterio 1.5.0`, `fastapi`, `streamlit`, `scikit-image`, `scikit-learn`, `pytest`. Ideal for code development, unit tests, synthetic smoke runs, GeoTIFF inference testing, and thesis table/figure generation.
- **GPU Training (Colab / Kaggle / Institutional HPC):** Full SEN12MS pretraining and 1000-step DDPM training require CUDA GPUs (16–24 GB VRAM recommended). Install CUDA PyTorch using:
  ```bash
  pip install --extra-index-url https://download.pytorch.org/whl/cu124 torch torchvision
  pip install -e ".[train,dev]"
  ```
- **Large Files (GeoTIFFs & Checkpoints):** Never commit raw `.tif` scenes or `.pt` weights directly to Git. Use `.gitignore` (already configured) + DVC or Zenodo/Hugging Face Hub links for checkpoints and Bhoonidhi/SEN12MS manifests.
