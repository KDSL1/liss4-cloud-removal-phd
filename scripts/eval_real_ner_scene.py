"""Evaluate the real-time cloud removal pipeline on REAL ESA Copernicus Sentinel-2 Guwahati, Assam scenes."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from liss4_cloud_removal.figures import save_qualitative_panel
from liss4_cloud_removal.metrics import compute_ndvi_error, compute_psnr, compute_sam_degrees, compute_ssim
from liss4_cloud_removal.realtime_engine import RealTimeCloudRemover, load_optical_image


def main() -> None:
    data_dir = Path(r"b:\gdp\data\real_ner_s2")
    out_dir = Path(r"b:\gdp\outputs\real_ner_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = RealTimeCloudRemover(device="cpu")

    # 1. REAL independent PNG upload (zero auxiliary inputs, auto cloud+shadow detection)
    ld_rgb = load_optical_image(data_dir / "ner_assam_cloudy_truecolor_RGB.png")
    gt_rgb = load_optical_image(data_dir / "ner_assam_clear_gt_truecolor_RGB.png")
    res_rgb = engine.remove_clouds_array(
        ld_rgb.array_norm,
        gt_chw=gt_rgb.array_norm,
        valid_mask=ld_rgb.valid_mask,
        model_name="instant_physics",
    )
    save_qualitative_panel(
        res_rgb.cloudy_chw,
        res_rgb.mask_hw,
        res_rgb.clear_chw,
        gt_rgb.array_norm,
        res_rgb.uncertainty_hw,
        out_dir / "real_guwahati_rgb_single_upload.png",
        title="REAL Sentinel-2 Guwahati, Assam (Single-Image Independent Upload — Zero Aux Data)",
    )
    cld_psnr_rgb = compute_psnr(gt_rgb.array_norm, res_rgb.cloudy_chw, res_rgb.mask_hw)
    cld_ssim_rgb = compute_ssim(gt_rgb.array_norm, res_rgb.cloudy_chw, res_rgb.mask_hw)
    cld_sam_rgb = compute_sam_degrees(gt_rgb.array_norm, res_rgb.cloudy_chw, res_rgb.mask_hw)

    print("=== 1. REAL GUWAHATI TRUE-COLOR RGB (Single-Image Independent Upload) ===")
    print(
        f"Latency: {res_rgb.latency_ms:.1f} ms | Thick: {np.mean(res_rgb.detection.thick_cloud_mask)*100:.1f}% | "
        f"Thin: {np.mean(res_rgb.detection.thin_cloud_mask)*100:.1f}% | Shadow: {np.mean(res_rgb.detection.shadow_mask)*100:.1f}% | "
        f"Auto Shadow Vec: {res_rgb.detection.estimated_shadow_offset}"
    )
    print(
        f"Clear-Pixel Max Diff: {res_rgb.clear_pixel_max_diff} | "
        f"PSNR: {cld_psnr_rgb:.2f} -> {res_rgb.kpis['masked_psnr_db']:.2f} dB | "
        f"SSIM: {cld_ssim_rgb:.4f} -> {res_rgb.kpis['masked_ssim']:.4f} | "
        f"SAM: {cld_sam_rgb:.2f} -> {res_rgb.kpis['masked_sam_deg']:.2f} deg"
    )

    # 2. REAL LISS-IV-Analog GRN GeoTIFF (G, R, NIR) — single-image GeoTIFF round-trip
    ld_grn = load_optical_image(data_dir / "ner_assam_cloudy_liss4_analog_GRN.tif")
    gt_grn = load_optical_image(data_dir / "ner_assam_clear_gt_liss4_analog_GRN.tif")
    res_grn = engine.remove_clouds_array(
        ld_grn.array_norm,
        gt_chw=gt_grn.array_norm,
        valid_mask=ld_grn.valid_mask,
        model_name="instant_physics",
    )
    saved_grn = engine.save_outputs(ld_grn, res_grn, out_dir / "geotiff_grn")
    cld_psnr_g = compute_psnr(gt_grn.array_norm, res_grn.cloudy_chw, res_grn.mask_hw)
    cld_ndvi_g = compute_ndvi_error(gt_grn.array_norm, res_grn.cloudy_chw, res_grn.mask_hw)

    print("\n=== 2. REAL GUWAHATI LISS-IV-ANALOG GRN GeoTIFF (Single-Image) ===")
    print(
        f"Latency: {res_grn.latency_ms:.1f} ms | Clear Diff: {res_grn.clear_pixel_max_diff} | "
        f"PSNR: {cld_psnr_g:.2f} -> {res_grn.kpis['masked_psnr_db']:.2f} dB | "
        f"NDVI Err: {cld_ndvi_g:.4f} -> {res_grn.kpis['masked_ndvi_err']:.4f}"
    )
    print("Exported GeoTIFF:", saved_grn["clear_geotiff"])

    # Stage real cloudy Guwahati PNG for live browser upload test
    upload_stage = Path(r"C:\Users\karad\.gemini\antigravity\brain\b1b3d7a3-9a6f-49b6-b15f-536a6afddd1e\browser_sandbox\uploads")
    upload_stage.mkdir(parents=True, exist_ok=True)
    (upload_stage / "ner_assam_cloudy_truecolor_RGB.png").write_bytes(
        (data_dir / "ner_assam_cloudy_truecolor_RGB.png").read_bytes()
    )

    summary = {
        "mode": "REAL_SENTINEL2_L2A_NER_INDIA",
        "cloudy_scene": "S2C_46RCP_20251106_0_L2A",
        "pseudo_gt_scene": "S2A_46RCP_20251218_0_L2A",
        "rgb_single_upload": {
            "latency_ms": res_rgb.latency_ms,
            "cloudy_masked_psnr_db": cld_psnr_rgb,
            "reconstructed_masked_psnr_db": res_rgb.kpis["masked_psnr_db"],
            "cloudy_masked_ssim": cld_ssim_rgb,
            "reconstructed_masked_ssim": res_rgb.kpis["masked_ssim"],
            "cloudy_masked_sam_deg": cld_sam_rgb,
            "reconstructed_masked_sam_deg": res_rgb.kpis["masked_sam_deg"],
            "clear_pixel_max_diff": res_rgb.clear_pixel_max_diff,
        },
        "liss4_grn_geotiff": {
            "latency_ms": res_grn.latency_ms,
            "cloudy_masked_psnr_db": cld_psnr_g,
            "reconstructed_masked_psnr_db": res_grn.kpis["masked_psnr_db"],
            "cloudy_masked_ndvi_err": cld_ndvi_g,
            "reconstructed_masked_ndvi_err": res_grn.kpis["masked_ndvi_err"],
            "clear_pixel_max_diff": res_grn.clear_pixel_max_diff,
        },
    }
    (out_dir / "real_ner_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
