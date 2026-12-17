"""Real-time interactive Streamlit web app for REAL satellite cloud & cloud-shadow removal.

Zero mock / zero synthetic fallbacks:
- Independently upload ANY real cloudy satellite image (.tif/.tiff GeoTIFF or .png/.jpg)
- Optionally upload a co-registered Sentinel-1 SAR image, a clear-date Temporal Reference image,
  a trained PyTorch checkpoint (.pt), or a Clear Ground Truth image for live KPI auditing
- Automatically detects thick clouds, thin haze halos, and cast shadows (with auto shadow-direction
  estimation), removes them using real physics + deshadowing + inpainting/temporal/neural fusion,
  guarantees exact Eq. (5) clear-pixel preservation (0.0 diff), and exports GeoTIFF/PNG + JSON log
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
from PIL import Image
import streamlit as st
import torch

from liss4_cloud_removal.realtime_engine import RealTimeCloudRemover, load_optical_image, load_optional_sar

st.set_page_config(page_title="LISS-IV Real-Data Cloud Removal", layout="wide")
st.title("LISS-IV / Sentinel-2 Real-Time Cloud & Cloud-Shadow Removal")
st.caption("Upload ANY real cloudy satellite image (.tif GeoTIFF or .png/.jpg) -> Get an unclouded clear image with exact clear-pixel preservation")


@st.cache_resource
def _get_engine() -> RealTimeCloudRemover:
    return RealTimeCloudRemover()


def _chw_to_uint8(chw: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(chw, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)


def _display_chw(chw: np.ndarray, is_geotiff: bool) -> np.ndarray:
    """Display reflectance GeoTIFFs cleanly without altering underlying radiometric data."""
    arr = np.transpose(chw, (1, 2, 0))
    if is_geotiff and float(np.percentile(arr, 90)) < 0.45:
        arr = np.clip(arr * 2.8, 0.0, 1.0)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def _uncertainty_rgb(unc: np.ndarray) -> np.ndarray:
    norm = unc / (float(np.max(unc)) + 1e-8) if float(np.max(unc)) > 0 else unc
    return (cm.inferno(np.clip(norm, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.uint8)


engine = _get_engine()
REAL_SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "real_ner_s2" / "ner_assam_cloudy_truecolor_RGB.png"

with st.sidebar:
    st.header("1. Upload Your Real Cloudy Image")
    uploaded_cloudy = st.file_uploader(
        "Cloudy Satellite Image (.tif, .tiff, .png, .jpg)",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
        help="Supports 3-band LISS-IV GeoTIFF, 3/4/13-band Sentinel-2 GeoTIFF, or PNG/JPG satellite imagery.",
    )
    uploaded_temporal = st.file_uploader(
        "Optional Clear-Date Temporal Reference (.tif, .png)",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
        help="Optional clear acquisition of the same footprint for radiometrically matched thick-cloud fusion.",
    )
    uploaded_sar = st.file_uploader(
        "Optional Co-Registered Sentinel-1 SAR (.tif, .png)",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
    )
    uploaded_gt = st.file_uploader(
        "Optional Near-Date Clear Reference for Live KPIs",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
    )

    use_real_sample = False
    if uploaded_cloudy is None and REAL_SAMPLE_PATH.exists():
        st.divider()
        use_real_sample = st.checkbox(
            "Load Real ESA Sentinel-2 Guwahati, Assam Scene (2025-11-06)",
            value=False,
            help="Loads the real Copernicus Sentinel-2 L2A orbital image over Guwahati / Brahmaputra River.",
        )

    st.header("2. Restoration Engine & Controls")
    model_name = st.selectbox(
        "Restoration Method",
        options=["instant_physics", "glf_cr", "dsen2cr", "diffcr", "sas_diffusion"],
        index=0,
        format_func=lambda k: {
            "instant_physics": "Real-Data Physics (Dehaze + Deshadow + Inpaint/Temporal) [Ready Now]",
            "glf_cr": "GLF-CR + PPN Neural Model (Upload Trained .pt)",
            "dsen2cr": "DSen2-CR + UnCRtainTS Neural Model (Upload Trained .pt)",
            "diffcr": "DiffCR Fast DDIM Neural Model (Upload Trained .pt)",
            "sas_diffusion": "Physics-Guided SAS Diffusion (Upload Trained .pt)",
        }[k],
    )
    uploaded_ckpt = None
    if model_name != "instant_physics":
        uploaded_ckpt = st.file_uploader("Upload Trained Checkpoint (.pt)", type=["pt", "pth"])
        if uploaded_ckpt is None:
            st.warning("No trained `.pt` checkpoint uploaded for this neural backbone. Switch to `Real-Data Physics` or upload weights trained on SEN12MS-CR / LISS-IV.")

    cloud_thr = st.slider("Cloud Detection Threshold", 0.30, 0.90, 0.62, 0.02)
    shadow_thr = st.slider("Shadow Detection Threshold", 0.05, 0.40, 0.20, 0.02)
    detect_shadows = st.checkbox("Detect & Deshadow Cast Cloud Shadows", value=True)
    auto_shadow_dir = st.checkbox("Auto-Estimate Sun/Shadow Direction", value=True)
    sun_az = None if auto_shadow_dir else float(st.slider("Manual Solar Azimuth (deg)", 0, 360, 135, 5))
    mc_passes = st.slider("MC Dropout / Ensemble Passes", 1, 8, 3)

if uploaded_cloudy is None and not use_real_sample:
    st.info(
        "**Ready for real satellite imagery.** Upload any cloudy `.tif`/`.tiff` GeoTIFF (LISS-IV / Sentinel-2 / Landsat) "
        "or `.png`/`.jpg` satellite image in the left sidebar to remove clouds and cloud shadows in real time."
    )
    st.stop()

tmp_dir = Path(tempfile.mkdtemp(prefix="liss4_real_"))

if uploaded_cloudy is not None:
    in_path = tmp_dir / uploaded_cloudy.name
    in_path.write_bytes(uploaded_cloudy.getvalue())
    loaded = load_optical_image(in_path)
    source_name = uploaded_cloudy.name
else:
    loaded = load_optical_image(REAL_SAMPLE_PATH)
    source_name = "S2C_46RCP_20251106_0_L2A (Real ESA Sentinel-2 Guwahati, Assam)"

cloudy_chw = loaded.array_norm
h, w = cloudy_chw.shape[1:]

if uploaded_ckpt is not None and model_name != "instant_physics":
    ckpt_path = tmp_dir / uploaded_ckpt.name
    ckpt_path.write_bytes(uploaded_ckpt.getvalue())
    engine.models[model_name].load_state_dict(torch.load(ckpt_path, map_location=engine.device, weights_only=True))
    engine.models[model_name].eval()
    st.success(f"Loaded trained checkpoint `{uploaded_ckpt.name}` into `{model_name}`.")

temporal_chw = None
if uploaded_temporal is not None:
    tp = tmp_dir / uploaded_temporal.name
    tp.write_bytes(uploaded_temporal.getvalue())
    temporal_chw = load_optical_image(tp).array_norm
    if temporal_chw.shape[1:] != (h, w):
        t = torch.from_numpy(temporal_chw).unsqueeze(0)
        temporal_chw = torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0].numpy()

sar_chw = None
if uploaded_sar is not None:
    sp = tmp_dir / uploaded_sar.name
    sp.write_bytes(uploaded_sar.getvalue())
    sar_chw = load_optional_sar(sp, (h, w))

gt_chw = None
if uploaded_gt is not None:
    gp = tmp_dir / uploaded_gt.name
    gp.write_bytes(uploaded_gt.getvalue())
    gt_chw = load_optical_image(gp).array_norm
    if gt_chw.shape[1:] != (h, w):
        t = torch.from_numpy(gt_chw).unsqueeze(0)
        gt_chw = torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0].numpy()

st.info(
    f"**Input:** `{source_name}` ({w}×{h}, GeoTIFF={loaded.is_geotiff}) | "
    f"**Engine:** `{model_name}` | **Device:** `{engine.device}`"
)

res = engine.remove_clouds_array(
    cloudy_chw=cloudy_chw,
    sar_chw=sar_chw,
    gt_chw=gt_chw,
    temporal_ref_chw=temporal_chw,
    valid_mask=loaded.valid_mask,
    model_name=model_name,  # type: ignore[arg-type]
    cloud_threshold=cloud_thr,
    shadow_threshold=shadow_thr,
    sun_azimuth_deg=sun_az,
    detect_shadows=detect_shadows,
    mc_passes=int(mc_passes),
)

mask_rgb = np.stack(
    [
        res.detection.thick_cloud_mask * 255,
        res.detection.shadow_mask * 220,
        res.detection.thin_cloud_mask * 255,
    ],
    axis=-1,
).astype(np.uint8)

c1, c2, c3, c4 = st.columns(4)
c1.image(_display_chw(res.cloudy_chw, loaded.is_geotiff), caption="Uploaded Cloudy Image")
c2.image(
    mask_rgb,
    caption=(
        f"Detected Mask ({res.detection.total_fraction*100:.1f}% | "
        f"Red=Thick, Blue=Thin Haze, Green=Shadow)"
    ),
)
c3.image(_display_chw(res.clear_chw, loaded.is_geotiff), caption="Unclouded Clear Output (Exact Clear Pixels Preserved)")
c4.image(_uncertainty_rgb(res.uncertainty_hw), caption="Epistemic Uncertainty Heatmap")

st.subheader("Real-Time Scientific Integrity & Processing Audit")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Latency", f"{res.latency_ms:.1f} ms")
m2.metric(
    "Cloud + Shadow %",
    f"{res.detection.total_fraction*100:.1f}%",
    help=f"Thick: {np.mean(res.detection.thick_cloud_mask)*100:.1f}% | Thin Haze: {np.mean(res.detection.thin_cloud_mask)*100:.1f}% | Shadow: {np.mean(res.detection.shadow_mask)*100:.1f}%",
)
m3.metric("Clear-Pixel Max Diff", f"{res.clear_pixel_max_diff:.1e}")
if res.kpis is not None:
    m4.metric("Masked PSNR (dB)", f"{res.kpis['masked_psnr_db']:.2f}")
    m5.metric("Masked SAM (deg)", f"{res.kpis['masked_sam_deg']:.2f}")
else:
    m4.metric("Auto Shadow Vec", str(res.detection.estimated_shadow_offset))
    m5.metric("Exact Eq. 5 Pass", "PASS" if res.clear_pixel_max_diff == 0.0 else "FAIL")

saved = engine.save_outputs(loaded, res, tmp_dir / "exports")
cols = st.columns(3 if "clear_geotiff" in saved else 2)
if "clear_geotiff" in saved:
    cols[0].download_button(
        label="Download Unclouded GeoTIFF (.tif, CRS Preserved)",
        data=Path(saved["clear_geotiff"]).read_bytes(),
        file_name="unclouded_clear.tif",
        mime="image/tiff",
    )
    png_col, log_col = cols[1], cols[2]
else:
    png_col, log_col = cols[0], cols[1]

buf = io.BytesIO()
Image.fromarray(_display_chw(res.clear_chw, loaded.is_geotiff)).save(buf, format="PNG")
png_col.download_button(
    label="Download Unclouded Clear Image (PNG)",
    data=buf.getvalue(),
    file_name="unclouded_clear.png",
    mime="image/png",
)
log_col.download_button(
    label="Download Scientific Audit Log (JSON)",
    data=Path(saved["log_json"]).read_text(encoding="utf-8"),
    file_name="processing_log.json",
    mime="application/json",
)

if res.kpis is not None:
    with st.expander("Region-Restricted KPIs Against Uploaded Reference (JSON)", expanded=True):
        st.json(res.kpis)
