---
name: science
description: >-
  PhD-grade scientific research workflow for remote sensing and generative ML
  experiments. Activate when formulating hypotheses, designing ablations,
  auditing claim-evidence alignment, running multi-seed statistical tests,
  or preparing thesis chapters and IEEE/ISPRS journal tables.
---

# Science Research & PhD Rigor Workflow (`/science`)

Use this skill to enforce rigorous, publication-grade scientific execution for the LISS-IV cloud and cloud-shadow removal PhD project.

## Core Scientific Loop

1. **Hypothesis Registration**
   - State a falsifiable hypothesis (e.g., $H_1$: per-band PPN improves SAM under thin clouds; $H_2$: SAR gain scales monotonically across Low/Med/High cloud-cover bins).
   - Identify the exact control baseline, independent variable, and primary/secondary KPIs before editing code.

2. **Experimental Hygiene Checklist**
   - Verify **scene-level splits** (zero spatial overlap across train/val/test).
   - Lock random seeds (`[42, 1337, 2026]`) and record Git commit SHA, PyTorch version, hardware, and config YAML in the run manifest.
   - Verify no radiometric falsification (no histogram equalization; preserve raw CRS/affine/NoData).

3. **KPI & Statistical Validation**
   - Compute both **cloud/shadow region-restricted** and **full-patch** metrics: PSNR, SSIM, RMSE, per-band MAE (B2/B3/B4), SAM ($^\circ$), ERGAS, NDVI error, downstream LULC OA/Kappa, Hallucination Rate ($\text{HR}@\tau$), Uncertainty–Error Spearman $\rho$, and AURC.
   - Run paired Wilcoxon signed-rank tests (or paired $t$-tests with Shapiro–Wilk normality check) across test scenes and report mean $\pm$ std plus $p$-values.

4. **Adversarial Claim–Evidence Audit**
   - Map every quantitative claim in the paper/thesis to a reproducible artifact:
     `Claim | Artifact Path | Metric & p-value | Status (Supported / Needs Evidence / Remove)`
   - Flag and reject any unmeasured placeholder (`TBD`) or unsupported headline percentage (such as uncalibrated hallucination-reduction claims).

5. **Publication & Thesis Output Generation**
   - Export publication-ready LaTeX tables (`booktabs`, minimal ink, bold best / underline second-best) directly from verified JSON logs using `liss4_cloud_removal.metrics`.
   - Pair quantitative tables with failure-case analysis and uncertainty calibration diagnostics.

## Integration with Official Science Plugins
When the Antigravity Marketplace plugins **Science Overview** and **Scientific Literature** are installed, use them for literature synthesis, citation verification, and related-work positioning alongside this local execution skill.
