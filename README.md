# LISS-IV Physics-Guided SAR-Optical Cloud & Cloud-Shadow Removal

[![CI](https://github.com/KDSL1/liss4-cloud-removal-phd/actions/workflows/ci.yml/badge.svg)](https://github.com/KDSL1/liss4-cloud-removal-phd/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KDSL1/liss4-cloud-removal-phd/blob/main/notebooks/LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb)

PhD research codebase and operational MVP suite implementing **"A Generative Framework for Cloud and Cloud-Shadow Removal in Satellite Imagery"** for 5.8 m ISRO Resourcesat **LISS-IV** imagery (Green, Red, NIR) fused with **Sentinel-1 SAR (VV, VH)**, optional temporal references, and **DEM** topography over North-East India (NER).

## Key Scientific & Engineering Pillars

1. **Coupled Physical Degradation & PPN (`PPN`):** Predicts cloud mask $M$, transmission $T$, per-band atmospheric light $A_c$, and cloud component $C$ under $I = M \odot (J \odot T + A \odot (1 - T)) + C$, augmented with SAR channels for opaque clouds.
2. **Unified Reconstruction Interface & Exact Clear-Pixel Compositing:**
   $$\hat{J} = G(I, M, S), \qquad \hat{J}_{\text{out}} = M \odot \hat{J} + (1 - M) \odot I$$
   Guarantees **zero radiometric distortion** ($\max_{p \notin \Omega_M} |J_{\text{out}}(p) - I(p)| = 0$) on clear pixels.
3. **Comparative Generative Backbones:** Residual U-Net baseline, SAR-Opt-cGAN, Physics-Guided GAN (+SAM/Perceptual loss), and Structure-Aware Physics Diffusion (DDPM/DDIM + SAR/Temporal cross-attention with modality dropout).
4. **PhD-Grade KPI Engine:** Full-patch AND cloud/shadow region-restricted PSNR, SSIM, RMSE, per-band MAE, SAM ($^\circ$), ERGAS, NDVI error, downstream LULC OA/Kappa, Hallucination Rate ($\text{HR}@\tau$), Uncertainty–Error Spearman $\rho$, AURC, cloud-cover binning (`<20%`, `20–50%`, `>50%`), and LaTeX Table II–V generation.
5. **Scene-Scale GeoTIFF Pipeline & Operational Interfaces:** Cosine-weighted sliding-window inference preserving CRS, affine transform, NoData, and band metadata, exporting cloud-free GeoTIFF + mask + uncertainty map + JSON log via CLI, FastAPI, and Streamlit.

## Repository Structure

```text
.
├── .agents/skills/                 # Antigravity workspace skills (/science, liss4-kpi-eval, github-research-ops)
├── .github/                        # GitHub Actions CI & experiment issue templates
├── configs/default.yaml            # Reproducible experiment & inference configuration
├── docs/
│   ├── PHD_KPIS_AND_MVP_BLUEPRINT.md
│   └── GITHUB_SETUP.md
├── src/liss4_cloud_removal/
│   ├── metrics.py                  # Full PhD KPI engine + LaTeX table exporter
│   ├── synthesis.py                # Synthetic LISS-IV + SAR + thin/thick cloud & offset shadow generator
│   ├── models.py                   # PPN, Residual U-Net (MC Dropout), SAR-Opt-cGAN, exact compositing
│   ├── inference.py                # Cosine-weighted sliding-window GeoTIFF pipeline + JSON log
│   ├── cli.py                      # Typer CLI (benchmark, synth-demo, infer-geotiff)
│   ├── api.py                      # FastAPI inference & health service
│   └── app.py                      # Streamlit interactive viewer
├── tests/                          # Automated unit & KPI invariance tests
├── AGENTS.md                       # Scientific integrity & codebase guardrails
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```powershell
# 1. Activate the pre-configured project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run automated KPI & MVP-1 verification suite
pytest -v

# 3. Run an end-to-end synthetic MVP-1 benchmark & export LaTeX tables
python -m liss4_cloud_removal.cli demo-benchmark --samples 6 --out-dir outputs/mvp1_demo

# 4. Launch FastAPI service or Streamlit viewer
uvicorn liss4_cloud_removal.api:app --reload
streamlit run src/liss4_cloud_removal/app.py
```

## Documentation & Deliverables

- [Real-Time Google Colab GPU Notebook (`notebooks/LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb`)](notebooks/LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb)
- [IEEE LaTeX Manuscript (`paper/main.tex`) & References (`paper/references.bib`)](paper/main.tex)
- [7-Chapter PhD Thesis Code-to-Chapter Map](thesis/THESIS_OUTLINE.md)
- [Best-in-Class GitHub SOTA Replication Matrix](docs/GITHUB_SOTA_REPLICATION_MATRIX.md)
- [PhD KPI Framework, Thesis Architecture & MVP Roadmap](docs/PHD_KPIS_AND_MVP_BLUEPRINT.md)
- [GitHub Setup & Remote Sync Guide](docs/GITHUB_SETUP.md)
