"""Tests for replicated SOTA GitHub backbones, cloud/shadow detector, real-time engine, and Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from liss4_cloud_removal.cloud_detector import detect_clouds_and_shadows
from liss4_cloud_removal.realtime_engine import RealTimeCloudRemover, load_optical_image
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene
from liss4_cloud_removal.trainer import quick_train_synthetic_gpu


def test_cloud_and_shadow_detector_recovers_mask() -> None:
    clear_opt, sar = synthesize_liss4_sar_scene(96, 96, seed=31)
    samp = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=0.35, seed=32)
    det = detect_clouds_and_shadows(samp.cloudy_opt, cloud_threshold=0.58, shadow_threshold=0.22)
    assert det.binary_mask.shape == (96, 96)
    assert 0.0 < det.total_fraction < 1.0
    assert det.cloud_fraction > 0.05


@pytest.mark.parametrize("model_name", ["instant_physics", "dsen2cr", "glf_cr", "diffcr"])
def test_realtime_engine_all_sota_backbones_preserve_clear_pixels(model_name: str, tmp_path: Path) -> None:
    torch.manual_seed(42)
    clear_opt, sar = synthesize_liss4_sar_scene(64, 64, seed=51)
    samp = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=0.30, seed=52)

    engine = RealTimeCloudRemover(device="cpu")
    res = engine.remove_clouds_array(
        cloudy_chw=samp.cloudy_opt,
        sar_chw=samp.sar,
        mask_hw=samp.binary_mask,
        gt_chw=samp.clear_opt,
        model_name=model_name,  # type: ignore[arg-type]
        tile_size=64,
        stride=64,
        mc_passes=2,
        ddim_steps=5,
    )
    # Non-negotiable Eq. (5) clear-pixel invariance
    assert res.clear_pixel_max_diff == 0.0
    assert res.clear_chw.shape == (3, 64, 64)
    assert res.kpis is not None
    assert np.isfinite(res.kpis["masked_psnr_db"])

    # Instant physics solver should improve masked PSNR over raw cloudy input immediately!
    if model_name == "instant_physics":
        from liss4_cloud_removal.metrics import compute_psnr
        cloudy_psnr = compute_psnr(samp.clear_opt, samp.cloudy_opt, samp.binary_mask)
        assert res.kpis["masked_psnr_db"] > cloudy_psnr

    # Verify PNG save & JSON log export
    png_in = tmp_path / f"{model_name}_in.png"
    Image.fromarray((np.transpose(samp.cloudy_opt, (1, 2, 0)) * 255).astype(np.uint8)).save(png_in)
    loaded = load_optical_image(png_in)
    paths = engine.save_outputs(loaded, res, tmp_path / f"out_{model_name}")
    assert Path(paths["clear_png"]).exists()
    assert Path(paths["log_json"]).exists()


def test_quick_train_gpu_cpu_helper() -> None:
    model, hist = quick_train_synthetic_gpu(
        architecture="dsen2cr",
        epochs=1,
        steps_per_epoch=2,
        batch_size=2,
        patch_size=64,
        device="cpu",
        seed=42,
    )
    assert len(hist.losses) == 1
    assert np.isfinite(hist.losses[0])
    assert model is not None


def test_colab_notebook_valid_structure_and_python_syntax() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb"
    assert nb_path.exists(), "Run scripts/build_colab_notebook.py to generate the Colab GPU notebook."

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert len(nb["cells"]) >= 8

    # Verify every Python code cell parses cleanly as pure Python
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        ast.parse(src, filename=f"colab_cell_{idx}.py")
