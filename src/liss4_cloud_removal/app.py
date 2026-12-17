"""Real-time interactive Streamlit web app for LISS-IV cloud & cloud-shadow removal.

Supports uploading ANY cloudy satellite image (.tif/.tiff GeoTIFF or .png/.jpg) plus optional
Sentinel-1 SAR and Clear Ground Truth, running real-time cloud/shadow detection and exact
clear-pixel composited reconstruction, and downloading the unclouded output + JSON audit log.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
from PIL import Image
import streamlit as st

from liss4_cloud_removal.realtime_engine import RealTimeCloudRemover, load_optical_image, load_optional_sar
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene

st.set_page_config(page_title="LISS-IV Real-Time Cloud Removal", layout="wide")
st.title("LISS-IV Physics-Guided SAR-Optical Cloud & Shadow Removal")
st.caption("Real-Time Interactive Viewer — Upload a Cloudy Satellite Image -> Get Unclouded Clear Output (Exact Clear-Pixel Preservation)")


@st.cache_resource
def _get_engine() -> RealTimeCloudRemover:
    return RealTimeCloudRemover()


def _chw_to_uint8(chw: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(chw, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)


def _uncertainty_rgb(unc: np.ndarray) -> np.ndarray:
    norm = unc / (float(np.max(unc)) + 1e-8) if float(np.max(unc)) > 0 else unc
    return (cm.inferno(np.clip(norm, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.uint8)


engine = _get_engine()

with st.sidebar:
    st.header("1. Upload Cloudy Image")
    uploaded_cloudy = st.file_uploader(
        "Upload Cloudy Satellite Image (.tif, .tiff, .png, .jpg)",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
    )
    uploaded_sar = st.file_uploader(
        "Optional Co-Registered Sentinel-1 SAR (.tif, .png)",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
    )
    uploaded_gt = st.file_uploader(
        "Optional Clear Ground Truth for Live KPIs",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
    )

    st.header("2. Model & Detection Controls")
    model_name = st.selectbox(
        "Reconstruction Backbone",
        options=["instant_physics", "glf_cr", "dsen2cr", "diffcr", "sas_diffusion"],
        index=0,
        help="instant_physics works immediately with zero training; neural backbones use trained/loaded weights.",
    )
    cloud_thr = st.slider("Cloud Detection Threshold", 0.35, 0.90, 0.62, 0.02)
    shadow_thr = st.slider("Shadow Detection Threshold", 0.05, 0.40, 0.20, 0.02)
    sun_az = st.slider("Solar Azimuth (deg)", 0, 360, 135, 5)
    detect_shadows = st.checkbox("Detect & Remove Cloud Shadows", value=True)
    mc_passes = st.slider("MC Dropout / Ensemble Passes", 1, 8, 3)

    st.divider()
    st.header("Synthetic NER Fallback")
    synth_cov = st.slider("Synthetic Cloud Coverage", 0.10, 0.70, 0.35, 0.05)
    synth_seed = st.number_input("Seed", min_value=1, max_value=9999, value=42)

tmp_dir = Path(tempfile.mkdtemp(prefix="liss4_st_"))

if uploaded_cloudy is not None:
    in_path = tmp_dir / uploaded_cloudy.name
    in_path.write_bytes(uploaded_cloudy.getvalue())
    loaded = load_optical_image(in_path)
    cloudy_chw = loaded.array_norm
    h, w = cloudy_chw.shape[1:]

    sar_chw = None
    if uploaded_sar is not None:
        sar_path = tmp_dir / uploaded_sar.name
        sar_path.write_bytes(uploaded_sar.getvalue())
        sar_chw = load_optional_sar(sar_path, (h, w))

    gt_chw = None
    if uploaded_gt is not None:
        gt_path = tmp_dir / uploaded_gt.name
        gt_path.write_bytes(uploaded_gt.getvalue())
        gt_chw = load_optical_image(gt_path).array_norm
    source_label = f"Uploaded File: `{uploaded_cloudy.name}` ({w}×{h})"
else:
    clear_gt, sar_chw = synthesize_liss4_sar_scene(256, 256, seed=int(synth_seed))
    samp = synthesize_clouds_and_shadows(clear_gt, sar_chw, target_coverage=float(synth_cov), seed=int(synth_seed) + 1)
    cloudy_chw = samp.cloudy_opt
    gt_chw = samp.clear_opt
    synth_png = tmp_dir / "synthetic_ner_cloudy.png"
    Image.fromarray(_chw_to_uint8(cloudy_chw)).save(synth_png)
    loaded = load_optical_image(synth_png)
    source_label = f"Synthetic NER LISS-IV Sample (seed={int(synth_seed)})"

st.info(f"**Active Input:** {source_label} | **Backbone:** `{model_name}` | **Device:** `{engine.device}`")

res = engine.remove_clouds_array(
    cloudy_chw=cloudy_chw,
    sar_chw=sar_chw,
    gt_chw=gt_chw,
    model_name=model_name,  # type: ignore[arg-type]
    cloud_threshold=cloud_thr,
    shadow_threshold=shadow_thr,
    sun_azimuth_deg=float(sun_az),
    detect_shadows=detect_shadows,
    mc_passes=int(mc_passes),
)

c1, c2, c3, c4 = st.columns(4)
c1.image(_chw_to_uint8(res.cloudy_chw), caption="Cloudy Input (G, R, NIR)")
c2.image(
    np.stack(
        [res.detection.cloud_mask * 255, res.detection.shadow_mask * 220, np.zeros_like(res.mask_hw)],
        axis=-1,
    ).astype(np.uint8),
    caption=f"Detected Mask ({res.detection.total_fraction*100:.1f}% | Red=Cloud, Green=Shadow)",
)
c3.image(_chw_to_uint8(res.clear_chw), caption="Unclouded Clear Output (Exact Composited)")
c4.image(_uncertainty_rgb(res.uncertainty_hw), caption="Epistemic Uncertainty Heatmap")

st.subheader("Real-Time Scientific Integrity & KPI Audit")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Inference Latency", f"{res.latency_ms:.1f} ms")
m2.metric("Cloud / Shadow %", f"{res.detection.total_fraction*100:.1f}%")
m3.metric("Clear-Pixel Max Diff", f"{res.clear_pixel_max_diff:.1e}")
if res.kpis is not None:
    m4.metric("Masked PSNR (dB)", f"{res.kpis['masked_psnr_db']:.2f}")
    m5.metric("Masked SAM (deg)", f"{res.kpis['masked_sam_deg']:.2f}")
else:
    m4.metric("Params (M)", f"{res.params_m:.3f}")
    m5.metric("Exact Eq. 5 Pass", "PASS" if res.clear_pixel_max_diff == 0.0 else "FAIL")

# Downloads
saved = engine.save_outputs(loaded, res, tmp_dir / "exports")
buf = io.BytesIO()
Image.fromarray(_chw_to_uint8(res.clear_chw)).save(buf, format="PNG")
d1, d2 = st.columns(2)
d1.download_button(
    label="Download Unclouded Clear Image (PNG)",
    data=buf.getvalue(),
    file_name="unclouded_clear.png",
    mime="image/png",
)
d2.download_button(
    label="Download Scientific Audit Log (JSON)",
    data=Path(saved["log_json"]).read_text(encoding="utf-8"),
    file_name="processing_log.json",
    mime="application/json",
)

if res.kpis is not None:
    with st.expander("Detailed Region-Restricted PhD KPIs (JSON)", expanded=False):
        st.json(res.kpis)
