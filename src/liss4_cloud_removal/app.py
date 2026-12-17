"""Streamlit interactive viewer for LISS-IV cloud removal & KPI inspection (Section IV-H)."""

from __future__ import annotations

import numpy as np
import streamlit as st
import torch

from liss4_cloud_removal.metrics import compute_ndvi, evaluate_reconstruction
from liss4_cloud_removal.models import ResidualUNet
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene

st.set_page_config(page_title="LISS-IV Cloud & Shadow Removal Viewer", layout="wide")
st.title("LISS-IV Physics-Guided SAR-Optical Cloud & Shadow Removal")
st.caption("Interactive MVP-1 Viewer — Exact Clear-Pixel Compositing, Epistemic Uncertainty & Region-Restricted KPIs")

with st.sidebar:
    st.header("Synthetic NER Scene Controls")
    tile_size = st.selectbox("Patch Size", [128, 256], index=0)
    coverage = st.slider("Target Cloud + Shadow Coverage", 0.10, 0.70, 0.35, 0.05)
    use_sar = st.checkbox("Enable Sentinel-1 SAR Conditioning", value=True)
    mc_passes = st.slider("MC Dropout Passes", 2, 16, 4)
    seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)

clear_opt, sar = synthesize_liss4_sar_scene(tile_size, tile_size, seed=int(seed))
sample = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=float(coverage), seed=int(seed) + 1)

model = ResidualUNet(aux_channels=2, base_channels=16)
opt_t = torch.from_numpy(sample.cloudy_opt).unsqueeze(0)
msk_t = torch.from_numpy(sample.binary_mask).unsqueeze(0).unsqueeze(0)
sar_t = torch.from_numpy(sample.sar).unsqueeze(0) if use_sar else None
pred_t, unc_t = model.predict_with_uncertainty(opt_t, msk_t, aux=sar_t, mc_passes=int(mc_passes))

pred_np = pred_t[0].numpy()
unc_np = unc_t[0, 0].numpy()
report = evaluate_reconstruction(
    method="MVP-1 Smoke Model",
    gt=sample.clear_opt,
    pred_composited=pred_np,
    cloudy_input=sample.cloudy_opt,
    mask=sample.binary_mask,
    uncertainty=unc_np,
)

c1, c2, c3, c4 = st.columns(4)
c1.image(np.transpose(sample.cloudy_opt, (1, 2, 0)), caption="Cloudy LISS-IV (G, R, NIR)", clamp=True)
c2.image(sample.binary_mask, caption=f"Cloud/Shadow Mask ({report.cloud_coverage*100:.1f}%)", clamp=True)
c3.image(np.transpose(pred_np, (1, 2, 0)), caption="Composited Reconstruction", clamp=True)
c4.image(np.transpose(sample.clear_opt, (1, 2, 0)), caption="Clear Ground Truth", clamp=True)

st.subheader("Region-Restricted KPIs & Scientific Trust Audit")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Masked PSNR (dB)", f"{report.masked_psnr_db:.2f}")
m2.metric("Masked SSIM", f"{report.masked_ssim:.4f}")
m3.metric("Masked SAM (deg)", f"{report.masked_sam_deg:.2f}")
m4.metric("NDVI Error", f"{report.masked_ndvi_err:.4f}")
m5.metric("Clear-Pixel Max Diff", f"{report.clear_pixel_max_diff:.1e}")

st.json(report.to_dict())
