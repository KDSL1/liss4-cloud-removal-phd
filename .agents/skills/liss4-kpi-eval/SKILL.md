---
name: liss4-kpi-eval
description: >-
  Run and verify the complete LISS-IV cloud/shadow removal KPI suite (region-restricted
  and full-patch PSNR, SSIM, RMSE, MAE, SAM, ERGAS, NDVI error, LULC OA/Kappa,
  Hallucination Rate, AURC, efficiency) and export IEEE LaTeX Tables II-V.
---

# LISS-IV KPI Evaluation & LaTeX Export Skill

Use this skill whenever evaluating a trained checkpoint, comparing models, running ablations, or regenerating thesis/paper tables.

## Procedure

1. **Verify Invariants First**
   Run the automated KPI and exact-compositing test suite:
   ```powershell
   pytest -v tests/test_kpis_and_pipeline.py
   ```
   Confirm `max_clear_pixel_diff == 0.0` for every composited model output.

2. **Execute Standardized Evaluation**
   Run the CLI benchmark on synthetic or real validation scenes:
   ```powershell
   python -m liss4_cloud_removal.cli demo-benchmark --samples 6 --out-dir outputs/eval_run
   ```
   For real scene evaluation, pass the dataset manifest and model checkpoints via `configs/default.yaml`.

3. **Inspect Required Output Artifacts**
   Confirm all four artifacts are produced in `--out-dir`:
   - `kpi_summary.json` (machine-readable per-model, per-bin, and full/masked KPIs + metadata)
   - `table2_cloud_metrics.tex` (IEEE `booktabs` LaTeX for Table II)
   - `table4_cloud_bins.tex` (Low `<20%`, Medium `20–50%`, High `>50%` PSNR/SAM breakdown)
   - `sample_cloud_free.tif`, `sample_mask.tif`, `sample_confidence.tif`, `sample_log.json`

4. **Check PhD Quality Gates**
   - Are metrics reported strictly on the **masked cloud+shadow region**?
   - Are **per-band MAE** (Green B2, Red B3, NIR B4) and **NDVI error** included?
   - Are **uncertainty calibration** (Spearman $\rho$, AURC, Hallucination Rate) and **efficiency** (Params M, tile latency s) recorded?
