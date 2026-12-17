"""Automated verification suite for LISS-IV PhD KPIs, exact compositing, models, and GeoTIFF I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import torch

from liss4_cloud_removal.inference import infer_geotiff
from liss4_cloud_removal.metrics import (
    classify_cloud_bin,
    compute_ergas,
    compute_ndvi_error,
    compute_psnr,
    compute_sam_degrees,
    compute_ssim,
    evaluate_reconstruction,
    export_latex_table2,
    export_latex_table4,
    aggregate_reports,
    verify_clear_pixel_invariance,
)
from liss4_cloud_removal.models import (
    PatchGANDiscriminator,
    PhysicalParameterNetwork,
    ResidualUNet,
    masked_l1_loss,
    ppn_regularization_loss,
    spectral_angle_loss,
)
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene


def test_perfect_reconstruction_kpis() -> None:
    clear_opt, sar = synthesize_liss4_sar_scene(64, 64, seed=7)
    sample = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=0.35, seed=8)
    perfect_comp = np.where(sample.binary_mask[None, ...] >= 0.5, sample.clear_opt, sample.cloudy_opt)

    assert compute_psnr(sample.clear_opt, sample.clear_opt, sample.binary_mask) == pytest.approx(100.0)
    assert compute_ssim(sample.clear_opt, sample.clear_opt, sample.binary_mask) == pytest.approx(1.0, abs=1e-4)
    assert compute_sam_degrees(sample.clear_opt, sample.clear_opt, sample.binary_mask) == pytest.approx(0.0, abs=1e-4)
    assert compute_ergas(sample.clear_opt, sample.clear_opt, sample.binary_mask) == pytest.approx(0.0, abs=1e-4)
    assert compute_ndvi_error(sample.clear_opt, sample.clear_opt, sample.binary_mask) == pytest.approx(0.0, abs=1e-6)
    assert verify_clear_pixel_invariance(perfect_comp, sample.cloudy_opt, sample.binary_mask) == 0.0


def test_cloud_cover_bin_classification() -> None:
    assert classify_cloud_bin(0.12) == "low"
    assert classify_cloud_bin(0.20) == "medium"
    assert classify_cloud_bin(0.50) == "medium"
    assert classify_cloud_bin(0.65) == "high"


def test_ppn_and_unet_exact_clear_pixel_preservation() -> None:
    torch.manual_seed(42)
    clear_opt, sar = synthesize_liss4_sar_scene(64, 64, seed=11)
    sample = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=0.40, seed=12)

    opt_t = torch.from_numpy(sample.cloudy_opt).unsqueeze(0)
    gt_t = torch.from_numpy(sample.clear_opt).unsqueeze(0)
    msk_t = torch.from_numpy(sample.binary_mask).unsqueeze(0).unsqueeze(0)
    sar_t = torch.from_numpy(sample.sar).unsqueeze(0)

    ppn = PhysicalParameterNetwork(opt_channels=3, sar_channels=2, dim=16)
    ppn_out = ppn(opt_t, sar_t)
    assert ppn_out.atm_light_hat.shape == (1, 3, 1, 1)  # Per-band A for G, R, NIR
    loss_ppn = ppn_regularization_loss(ppn_out, opt_t, gt_t)
    assert torch.isfinite(loss_ppn)

    unet = ResidualUNet(aux_channels=2, base_channels=16)
    pred_t, unc_t = unet.predict_with_uncertainty(opt_t, msk_t, aux=sar_t, mc_passes=4)
    pred_np = pred_t[0].numpy()
    unc_np = unc_t[0, 0].numpy()

    # Exact Eq. (5) clear-pixel invariance must hold identically
    assert verify_clear_pixel_invariance(pred_np, sample.cloudy_opt, sample.binary_mask) == 0.0
    # Uncertainty on clear pixels must be 0.0
    clear_pixels = sample.binary_mask < 0.5
    assert float(np.max(unc_np[clear_pixels])) == 0.0

    # Verify GAN losses and PatchGAN discriminator
    l_m1 = masked_l1_loss(pred_t, gt_t, msk_t)
    l_sam = spectral_angle_loss(pred_t, gt_t, msk_t)
    assert torch.isfinite(l_m1) and torch.isfinite(l_sam)

    disc = PatchGANDiscriminator(in_channels=9, base_channels=16)
    d_in = torch.cat([opt_t, msk_t, sar_t, pred_t], dim=1)
    d_out = disc(d_in)
    assert d_out.ndim == 4 and d_out.shape[1] == 1


def test_geotiff_sliding_window_roundtrip_and_latex_export(tmp_path: Path) -> None:
    clear_opt, sar = synthesize_liss4_sar_scene(96, 96, seed=21)
    sample = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=0.30, seed=22)

    transform = from_origin(91.70, 26.15, 5.8, 5.8)
    base_prof = {
        "driver": "GTiff",
        "height": 96,
        "width": 96,
        "crs": "EPSG:32646",
        "transform": transform,
        "dtype": "float32",
        "nodata": -9999.0,
    }
    opt_tif = tmp_path / "cloudy.tif"
    msk_tif = tmp_path / "mask.tif"
    sar_tif = tmp_path / "sar.tif"

    with rasterio.open(opt_tif, "w", count=3, **base_prof) as dst:
        dst.write(sample.cloudy_opt)
        dst.set_band_description(1, "B2_Green")
        dst.set_band_description(2, "B3_Red")
        dst.set_band_description(3, "B4_NIR")
    with rasterio.open(msk_tif, "w", count=1, **base_prof) as dst:
        dst.write(sample.binary_mask[None, ...])
    with rasterio.open(sar_tif, "w", count=2, **base_prof) as dst:
        dst.write(sample.sar)

    model = ResidualUNet(aux_channels=2, base_channels=16)
    out_dir = tmp_path / "geotiff_results"
    log = infer_geotiff(
        model=model,
        opt_tif_path=opt_tif,
        mask_tif_path=msk_tif,
        sar_tif_path=sar_tif,
        out_dir=out_dir,
        tile_size=64,
        stride=48,
        mc_passes=3,
    )

    assert log["scientific_audit"]["clear_pixel_max_abs_diff"] == 0.0
    assert (out_dir / "processing_log.json").exists()

    with rasterio.open(out_dir / "cloud_free.tif") as cf_src:
        assert str(cf_src.crs) == "EPSG:32646"
        assert cf_src.transform == transform
        assert cf_src.nodata == -9999.0
        assert cf_src.descriptions == ("B2_Green", "B3_Red", "B4_NIR")
        cf_arr = cf_src.read()

    rep = evaluate_reconstruction(
        method="TestModel",
        gt=sample.clear_opt,
        pred_composited=cf_arr,
        cloudy_input=sample.cloudy_opt,
        mask=sample.binary_mask,
    )
    tex2 = export_latex_table2(aggregate_reports([rep]))
    tex4 = export_latex_table4([rep])
    assert r"\toprule" in tex2 and "TestModel" in tex2
    assert r"\toprule" in tex4 and "TestModel" in tex4
