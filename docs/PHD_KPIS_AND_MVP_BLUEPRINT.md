# PhD-Level KPI Framework, Thesis Output Architecture & MVP Roadmap
## Physics-Guided, SAR-Aided Generative Cloud & Cloud-Shadow Removal for LISS-IV Satellite Imagery

> [!IMPORTANT]
> **Claim-Evidence Audit Alert (Paper Draft Review)**
> In the attached IEEE draft, the Abstract states *"reduces hallucination risk by 80 percentage and improves reconstruction accuracy"*, while Section VI-A explicitly notes that Tables II–V contain `TBD` placeholders with *"no results are claimed in this version"*. For PhD-level scientific integrity and peer review (IEEE TGRS / ISPRS JPRS / Remote Sensing of Environment), **every quantitative claim—especially the 80% hallucination-risk reduction—must be formally operationalized, measured across multiple random seeds, statistically tested, or removed until experimentally proven.**

---

## 1. Complete PhD-Level KPI Matrix (Paper + PhD Rigor Extensions)

All fidelity, radiometric, and spectral metrics **must** be reported in two scopes:
1. **Masked Region-Restricted ($\Omega_M$):** Computed strictly over cloud + shadow pixels ($M > \tau$), preventing inflation from untouched clear pixels.
2. **Full-Scene / Full-Patch ($\Omega_{\text{all}}$):** Reported for legacy comparability alongside exact clear-pixel invariance verification.

All synthetic test metrics must also be stratified across **three cloud-cover bins**: **Low ($<20\%$)**, **Medium ($20\text{--}50\%$)**, and **High ($>50\%$)**, and aggregated across **$\ge 3$ random seeds** (mean $\pm$ std, plus paired Wilcoxon signed-rank $p$-values against the strongest baseline).

### 1.1 Tier 1 — Primary Reconstruction & Spectral Fidelity KPIs (Table II & IV)

| KPI | Mathematical Formulation (on Masked Region $\Omega_M$) | Range / Goal | Sensor / Domain Significance | Paper Table |
| :--- | :--- | :--- | :--- | :--- |
| **PSNR** (dB) | $10 \log_{10}\!\left(\frac{\text{MAX}_I^2}{\text{MSE}_{\Omega_M}(J, \hat{J})}\right)$ | Higher $\uparrow$ (Target: $>28\text{--}32\text{ dB}$ on Med/Low) | Signal-to-noise fidelity across LISS-IV bands (G, R, NIR) | Tables II, IV, V |
| **SSIM** | $\frac{(2\mu_J\mu_{\hat{J}}+c_1)(2\sigma_{J\hat{J}}+c_2)}{(\mu_J^2+\mu_{\hat{J}}^2+c_1)(\sigma_J^2+\sigma_{\hat{J}}^2+c_2)}$ | $[0, 1]$, Higher $\uparrow$ (Target: $>0.88$) | Structural edge preservation (roads, field boundaries, rivers) | Tables II, V |
| **RMSE** | $\sqrt{\frac{1}{\|\Omega_M\| C}\sum_{p\in\Omega_M, c}(J_{p,c}-\hat{J}_{p,c})^2}$ | Lower $\downarrow$ | Radiometric error in reflectance / normalized units | Table II |
| **Per-Band MAE** | $\frac{1}{\|\Omega_M\|}\sum_{p\in\Omega_M}\|J_{p,c}-\hat{J}_{p,c}\|,\; c \in \{\text{B2, B3, B4}\}$ | Lower $\downarrow$ | Isolates NIR (B4) vs. visible (B2 Green, B3 Red) bias | Sec. V-C |
| **SAM** ($^\circ$) | $\frac{1}{\|\Omega_M\|}\sum_{p\in\Omega_M}\arccos\!\left(\frac{\langle J_p, \hat{J}_p\rangle}{\|J_p\|_2\|\hat{J}_p\|_2 + \epsilon}\right)\cdot\frac{180}{\pi}$ | $[0^\circ, 90^\circ]$, Lower $\downarrow$ (Target: $<3.5^\circ$) | Inter-band spectral ratio fidelity (critical for spectral indices) | Tables II, IV, V |
| **ERGAS** | $100 \frac{h}{l}\sqrt{\frac{1}{C}\sum_{c=1}^{C}\left(\frac{\text{RMSE}_c}{\mu_c}\right)^2}$ | Lower $\downarrow$ (Target: $<3.0$) | Global dimensionless relative radiometric synthesis error | Table II |
| **NDVI Error** | $\text{MAE}_{\Omega_M}\!\left(\frac{\text{NIR}-R}{\text{NIR}+R+\epsilon},\; \frac{\widehat{\text{NIR}}-\hat{R}}{\widehat{\text{NIR}}+\hat{R}+\epsilon}\right)$ | Lower $\downarrow$ (Target: $<0.04$) | Vegetation health fidelity (primary NER forestry/crop use case) | Table II |

### 1.2 Tier 2 — Exact Preservation, Detection & Downstream Utility KPIs

| KPI | Definition / Protocol | Target / Pass Gate | Why Essential for PhD Defense |
| :--- | :--- | :--- | :--- |
| **Clear-Pixel Invariance** | $\max_{p \notin \Omega_M} \|J_{\text{out}}(p) - I(p)\|_\infty$ | **Exactly $0.0$** | Proves Eq. (5) compositing guarantee: zero radiometric corruption outside mask |
| **Cloud / Shadow Mask Quality** | Pixel-wise IoU, F1, Precision, Recall separately for *thin cloud*, *thick cloud*, and *cloud shadow* | F1 $>0.88$ (cloud), $>0.78$ (shadow) | LISS-IV lacks Blue/SWIR/Thermal bands; mask error bounds downstream reconstruction |
| **Downstream Land-Cover Consistency** | Overall Accuracy (OA) & Cohen's Kappa ($\kappa$) between land-cover maps from $\hat{J}_{\text{out}}$ vs. $J$ using K-Means and Random Forest across Forest / Water / Built-up / Cropland | $\text{OA} > 90\%$, $\kappa > 0.85$ | Proves reconstructions are *analysis-ready* for operational LULC mapping |
| **Boundary Seam Smoothness** | Gradient discontinuity ratio across mask boundary $\partial\Omega_M$ and sliding-window tile seams | Ratio $\le 1.05\times$ GT | Quantifies seam-free cosine blending & boundary compositing quality |

### 1.3 Tier 3 — Hallucination Risk, Uncertainty Calibration & Scientific Trust KPIs

To rigorously substantiate the paper's *"reduces hallucination risk"* claim for a PhD thesis, **Hallucination Risk** must be mathematically defined and measured rather than asserted:

| KPI | Operational Definition | Goal | Measurement Method |
| :--- | :--- | :--- | :--- |
| **Hallucination Rate (HR@$\tau$)** | Fraction of masked pixels where $\|\hat{J}_p - J_p\| > \tau_{\text{err}}$ **AND** the model reports high confidence ($u_p < \tau_{\text{unc}}$) — i.e., *confident wrong fabrications* | Lower $\downarrow$ (quantifies % reduction vs. uncalibrated GAN baseline) | Compare unguided GAN vs. SAR+PPN+Uncertainty-gated model |
| **Uncertainty–Error Correlation** | Spearman rank correlation $\rho(u_p, \|J_p - \hat{J}_p\|)$ between epistemic uncertainty (MC Dropout variance / DDIM ensemble variance) and true residual error | Higher $\uparrow$ (Target: $\rho > 0.55$) | Proves confidence map reliably warns scientists where reconstruction is unreliable |
| **AURC / Sparsification Error (AUSE)** | Area Under Risk-Coverage curve & Area Under Sparsification Error curve when abstaining on top-$k\%$ most uncertain pixels | Lower $\downarrow$ | Standard PhD-grade selective prediction metric |
| **Negative Log-Likelihood (NLL) / ECE** | Calibration error of predictive variance $\sigma^2(p)$ against empirical squared error | Lower $\downarrow$ | Verifies calibrated probabilistic outputs |
| **SAR Modality-Dropout Resilience** | $\Delta\text{PSNR}$ and $\Delta\text{SAM}$ when SAR input is zeroed/dropped at test time | Graceful degradation (beats optical-only baseline when SAR present; matches when absent) | Validates modality-dropout training in Section IV-D |

### 1.4 Tier 4 — Computational Efficiency & Operational Scene-Scale KPIs (Table III)

| KPI | Metric | Notes |
| :--- | :--- | :--- |
| **Model Complexity** | Trainable Parameters (M) and FLOPs (GFLOPs per $256\times 256$ tile) | Enables direct Pareto-frontier plot vs. Ma & Liu (79.59 M, 1189.83 GFLOPs) and Grohnfeldt (~170 M) |
| **Tile Latency** | Seconds per $256\times 256$ tile (batch=1 & batch=16, FP16/BF16 & FP32) | Quantifies GAN vs. DDIM (10/20/50/200 steps) throughput trade-off |
| **Scene Throughput** | Wall-clock time & peak VRAM/RAM on a full LISS-IV scene ($\sim 12000\times 12000$ px) with cosine-blended sliding window | Validates operational readiness for ISRO/NRSC NER workflows |
| **GeoTIFF Integrity** | Exact CRS, Affine Transform, NoData, Band Descriptions, and JSON Provenance Log match | Verified by automated `rasterio` regression tests |

### 1.5 Tier 5 — Real-Scene NER India Validation Protocol (Section VI-D)

Because synthetic clouds differ from monsoonal NER clouds:
1. **Near-Date Pseudo-GT Protocol:** Co-registered cloud-free LISS-IV acquisition within $\pm 5\text{--}15$ days over phenologically stable classes (dense evergreen forest, permanent water bodies, urban/roads); compute masked PSNR/SAM/NDVI error on change-filtered stable masks.
2. **Cross-Sensor Sentinel-2 Validation:** Band-pass-adjusted (B3/B4/B8 resampled to 5.8 m) spectral consistency against cloud-free Sentinel-2 acquisitions.
3. **Blind Expert Visual Assessment:** Structured 1–5 Likert rubric across $\ge 3$ remote sensing domain experts evaluating (a) edge continuity, (b) radiometric/color consistency, and (c) absence of hallucinated structures, reported with inter-rater agreement (Fleiss' $\kappa$).
4. **Explicit Failure-Case Taxonomy:** Dedicated catalog of failures (thick cloud over rapid river braiding/floods, steep mountain shadows with DEM mismatch, bright sandbars misclassified as cloud).

---

## 2. PhD Thesis Chapter Architecture & Concrete Outputs

A PhD dissertation based on this framework should produce **7 cohesive chapters** backed by **reproducible software, datasets, and 3–4 peer-reviewed publications**:

| Chapter | Core Research Question / Focus | Concrete PhD Outputs & Artifacts |
| :--- | :--- | :--- |
| **Ch. 1: Introduction & Problem Statement** | Why 3-band 5.8 m LISS-IV in monsoonal NER India breaks existing RGB/Sentinel-2 cloud removal paradigms | Formal problem statement; NER cloud-frequency climatology map; gap taxonomy table (expanding Table I); unified research hypotheses $H_1\text{--}H_4$ |
| **Ch. 2: Literature Review & Theoretical Foundations** | Physics degradation models, SAR-optical fusion, conditional GANs vs. score/diffusion models, uncertainty in inverse problems | Critical synthesis of 80–120 papers; unified mathematical notation; theoretical analysis of identifiability under opaque clouds with vs. without SAR |
| **Ch. 3: LISS-IV NER Benchmark Dataset & Physics-Aware Cloud/Shadow Synthesis** | How to construct leak-free scene-level training/evaluation benchmarks with realistic thin cloud, thick cloud, and terrain-aware shadows | Curated NER LISS-IV + Sentinel-1 SAR + DEM benchmark specification; open-source synthetic degradation simulator; cloud/shadow detector (Rule + U-Net) benchmark |
| **Ch. 4: Coupled Physical Degradation & Multi-Modal Conditioning Architecture** | How per-band atmospheric light $A_c$, SAR-augmented PPN, and modality-dropout cross-attention improve inverse conditioning | Mathematical derivation of 3-band LISS-IV PPN; ablation proof of per-band $A_c$ (NIR vs. Visible) and SAR-in-PPN; cross-attention fusion design |
| **Ch. 5: Generative Reconstruction — Physics-Guided cGAN vs. Structure-Aware Diffusion** | Quantifying the fidelity–speed–hallucination Pareto frontier between GAN and DDPM/DDIM + Structure-Aware Self-Attention (SAS) | Complete Tables II–V (zero `TBD`s); phase-congruency SAS analysis; DDIM step-count & consistency-distillation Pareto curves; multi-seed statistical significance tests |
| **Ch. 6: Epistemic Uncertainty, Hallucination Governance & Downstream LULC Impact** | Can pixel-level uncertainty reliably suppress scientific hallucinations and preserve downstream NDVI / LULC accuracy? | Hallucination Rate (HR@$\tau$), AURC/AUSE sparsification curves, MC Dropout vs. Diffusion variance comparison, K-Means/RF LULC Kappa preservation, Real-Scene NER validation + failure taxonomy |
| **Ch. 7: Operational Scene-Scale System, Conclusion & Future Work** | Deploying analysis-ready, georeferenced, provenance-tracked GeoTIFF reconstruction at ISRO/NRSC scene scale | Open-source GitHub package, CLI/batch pipeline, FastAPI microservice, Streamlit GIS explorer, reproducibility manifest, and roadmap to LISS-III / AWiFS / multi-temporal distillation |

### Recommended Publication Pipeline (PhD Portfolio)
1. **Paper 1 (Conference — IGARSS / IEEE InGARSS):** *LISS-IV Cloud & Shadow Synthesis, Dual Masking, and Exact-Compositing SAR-Opt-cGAN Baseline for North-East India*.
2. **Paper 2 (Flagship Journal — IEEE TGRS or ISPRS JPRS):** *Physics-Guided, Structure-Aware SAR-Optical Diffusion vs. cGAN for 5.8 m LISS-IV Cloud & Shadow Removal with Uncertainty-Bounded Hallucination Control*.
3. **Paper 3 (Applied Remote Sensing Journal — IEEE JSTARS / Remote Sensing Applications):** *Downstream LULC and Vegetation (NDVI) Consistency Analysis of Generative Cloud-Removed LISS-IV Products over Monsoonal North-East India*.

---

## 3. Staged MVP Delivery Roadmap

```mermaid
flowchart LR
    M0["MVP-0: Repo, Env, Skills & CI"] --> M1["MVP-1: Synthetic Data + KPI Engine + U-Net/PPN + GeoTIFF Pipeline"]
    M1 --> M2["MVP-2: SAR-Opt-cGAN + Physics-GAN + FastAPI + Streamlit Viewer"]
    M2 --> M3["MVP-3: Structure-Aware Diffusion (DDIM) + Full Ablations + NER Validation"]
    M3 --> M4["MVP-4: Consistency Distillation + Real LISS-IV/SEN12MS Pretraining + Thesis Release"]
```

| Stage | Scope & Deliverable | Exit Criteria / KPI Gate |
| :--- | :--- | :--- |
| **MVP-0 (Delivered Now)** | Git repository, GitHub Actions CI, Python environment, workspace `/science` & KPI skills, project rules (`AGENTS.md`) | Clean Git history, verified Python stack (`torch`, `rasterio`, `fastapi`, `streamlit`, `pytest`) |
| **MVP-1 (Delivered Now — Core Runnable Engine)** | Installable `liss4_cloud_removal` package: exact KPI suite (all Table II–V metrics + AURC/HR + LaTeX exporter), synthetic LISS-IV+SAR cloud/shadow generator, 3-band PPN, Residual U-Net + MC Dropout, exact compositing, cosine-blended sliding-window GeoTIFF writer, CLI, FastAPI & Streamlit apps, full `pytest` verification | 100% `pytest` pass; `Clear-Pixel Invariance == 0.0`; synthetic end-to-end GeoTIFF + mask + confidence + JSON log generated cleanly |
| **MVP-2 (Training & GAN Benchmark)** | SEN12MS pretraining + LISS-IV fine-tuning scripts (AMP mixed precision, scene-level splits, TensorBoard/MLflow logging); full Residual U-Net, SAR-Opt-cGAN, and Physics-Guided GAN (+SAR, +SAM loss, +perceptual loss) | First real filled rows of Tables II, III, IV across 3 seeds on validation/test scenes; working FastAPI + Streamlit demo on real GeoTIFFs |
| **MVP-3 (Diffusion & Full PhD Ablations)** | Conditional DDPM + DDIM sampler with transmission-guided reverse blending ($x_t = T \odot J_{\text{PPN}} + (1-T) \odot x_t^{\text{out}}$), Phase-Congruency Structure-Aware Self-Attention (SAS), modality-dropout SAR/Temporal/DEM cross-attention, full Table V ablations & statistical significance tests | All Tables II–V populated with multi-seed mean $\pm$ std; AURC/HR curves proving hallucination reduction; real NER scene validation complete |
| **MVP-4 (Operational & Thesis Release)** | Consistency distillation for fast 2–4 step sampling, full-scene benchmark ($\sim 12\text{k}\times 12\text{k}$ LISS-IV tile), Zenodo/GitHub v1.0 release with checkpoints & Docker container | Real-time/operational scene throughput achieved; reproducible thesis artifact package frozen |

---

## 4. Recommended Experimental Hypotheses ($H_1 \text{--} H_4$)

- **$H_1$ (Physics Prior Hypothesis):** Per-band PPN conditioning ($J_{\text{PPN}}, T$) significantly reduces SAM and ERGAS under thin cloud/haze compared to unguided GAN/Diffusion ($p < 0.01$).
- **$H_2$ (SAR & Cloud-Bin Scaling Hypothesis):** The marginal PSNR and NDVI-error gain from Sentinel-1 SAR fusion increases monotonically from Low ($<20\%$) to Medium ($20\text{--}50\%$) to High ($>50\%$) cloud-cover bins.
- **$H_3$ (Fidelity–Speed Pareto Hypothesis):** Structure-aware physics diffusion outperforms GANs on SSIM/SAM/LULC $\kappa$ at higher inference cost, while DDIM step reduction + distillation recovers operational throughput.
- **$H_4$ (Uncertainty Governance Hypothesis):** Pixel-level epistemic uncertainty (MC Dropout / Diffusion variance) combined with exact clear-pixel compositing reduces confident hallucination rate ($\text{HR}@\tau$) while maintaining high coverage on reliable reconstructions.
