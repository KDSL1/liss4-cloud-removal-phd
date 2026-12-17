"""Automated tests for MVP-2 scene-level datasets, zero-leakage guard, Tables II-V, and 300 DPI figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from liss4_cloud_removal.datasets import (
    LISS4ScenePatchDataset,
    SEN12MSCRDataset,
    SceneSplitManifest,
    create_scene_level_splits,
)
from liss4_cloud_removal.experiments import run_comparative_and_ablation_suite
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene


def test_scene_level_split_zero_leakage_and_guard() -> None:
    scenes = [f"SCENE_{i:02d}" for i in range(10)]
    manifest = create_scene_level_splits(scenes, train_ratio=0.6, val_ratio=0.2, seed=42)
    manifest.verify_zero_leakage()
    assert len(manifest.train_scenes) + len(manifest.val_scenes) + len(manifest.test_scenes) == 10

    # Verify overlapping scene triggers AssertionError
    bad = SceneSplitManifest(seed=42, train_scenes=["S1", "S2"], val_scenes=["S2"], test_scenes=["S3"])
    with pytest.raises(AssertionError, match="SCENE LEAKAGE"):
        bad.verify_zero_leakage()


def test_sen12ms_and_liss4_geotiff_datasets(tmp_path: Path) -> None:
    clear, sar = synthesize_liss4_sar_scene(128, 128, seed=77)
    samp = synthesize_clouds_and_shadows(clear, sar, target_coverage=0.30, seed=78)
    transform = from_origin(91.7, 26.1, 5.8, 5.8)
    prof = {
        "driver": "GTiff",
        "height": 128,
        "width": 128,
        "crs": "EPSG:32646",
        "transform": transform,
        "dtype": "float32",
    }

    # 1. SEN12MS-CR directory layout test
    for sub in ("s1", "s2", "s2_cloudy"):
        (tmp_path / "sen12ms" / sub).mkdir(parents=True)
    with rasterio.open(tmp_path / "sen12ms/s2/ROI11_s2_p01.tif", "w", count=3, **prof) as dst:
        dst.write(clear)
    with rasterio.open(tmp_path / "sen12ms/s2_cloudy/ROI11_s2_cloudy_p01.tif", "w", count=3, **prof) as dst:
        dst.write(samp.cloudy_opt)
    with rasterio.open(tmp_path / "sen12ms/s1/ROI11_s1_p01.tif", "w", count=2, **prof) as dst:
        dst.write(sar)

    ds_sen = SEN12MSCRDataset(tmp_path / "sen12ms", allowed_scene_ids=["ROI11"], augment=True)
    assert len(ds_sen) == 1
    row = ds_sen[0]
    assert row["scene_id"] == "ROI11"
    assert row["clear_opt"].shape == (3, 128, 128)
    assert row["sar"].shape == (2, 128, 128)

    # 2. LISS-IV scene patch tiling dataset test
    opt_p = tmp_path / "liss4_scene.tif"
    sar_p = tmp_path / "s1_scene.tif"
    with rasterio.open(opt_p, "w", count=3, **prof) as dst:
        dst.write(clear)
    with rasterio.open(sar_p, "w", count=2, **prof) as dst:
        dst.write(sar)

    ds_l4 = LISS4ScenePatchDataset([("L4_ASSAM_01", opt_p, sar_p)], patch_size=64, stride=64, augment=True)
    assert len(ds_l4) == 4
    item = ds_l4[0]
    assert item["scene_id"] == "L4_ASSAM_01"
    assert item["cloudy_opt"].shape == (3, 64, 64)


def test_full_phd_tables_ablations_and_figures_suite(tmp_path: Path) -> None:
    audit = run_comparative_and_ablation_suite(
        out_dir=tmp_path / "phd_out",
        seeds=(42, 1337),
        patch_size=64,
        device="cpu",
        mode_label="SYNTHETIC_DEMO_ONLY",
    )
    out_p = tmp_path / "phd_out"
    for fname in (
        "scene_split_manifest.json",
        "table2_cloud_metrics.tex",
        "table3_model_efficiency.tex",
        "table4_cloud_bins.tex",
        "table5_ablation.tex",
        "claim_evidence_audit.json",
        "claim_evidence_audit.md",
        "fig_qualitative_panel.png",
        "fig_spectral_profiles.png",
        "fig_cloud_bin_scaling.png",
    ):
        assert (out_p / fname).exists(), f"Missing expected PhD deliverable: {fname}"

    assert audit["zero_scene_leakage_verified"] is True
    # Exact compositing guarantees 0.0 clear-pixel diff; ablating compositing must show non-zero drift
    assert audit["comparative_summary"]["This framework (GLF+PPN+SAR)"]["clear_pixel_max_diff"] == 0.0
    assert audit["ablation_summary"]["Without compositing (Eq. 5)"]["clear_pixel_max_diff"] > 0.0
    assert audit["wilcoxon_instant_vs_cloudy_psnr"]["p_value"] < 0.05
