"""Seam-free sliding-window GeoTIFF inference pipeline with metadata preservation.

Implements Section IV-H:
- Overlapping tile processing with 2D cosine blending weights
- Exact clear-pixel compositing (Eq. 5)
- Preserves CRS, affine transform, NoData value, and band descriptions
- Exports cloud-free GeoTIFF, mask GeoTIFF, confidence/uncertainty GeoTIFF, and JSON log
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
import torch

from liss4_cloud_removal.metrics import verify_clear_pixel_invariance
from liss4_cloud_removal.models import ResidualUNet, count_parameters_millions


def cosine_window_2d(tile_size: int) -> np.ndarray:
    """Return a positive 2D raised-cosine window for seam-free tile blending."""
    axis = np.hanning(tile_size + 2)[1:-1]
    win = np.outer(axis, axis).astype(np.float32)
    return np.clip(win, 1e-3, 1.0)


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


@torch.no_grad()
def sliding_window_infer(
    model: ResidualUNet,
    opt_image: np.ndarray,
    mask: np.ndarray,
    sar_image: Optional[np.ndarray] = None,
    tile_size: int = 256,
    stride: int = 192,
    mc_passes: int = 4,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run cosine-blended sliding-window inference over an arbitrary (3, H, W) scene."""
    t0 = time.perf_counter()
    _, h, w = opt_image.shape
    eff_tile = min(tile_size, h, w)
    eff_stride = min(stride, eff_tile)

    win = cosine_window_2d(eff_tile)
    acc_pred = np.zeros((3, h, w), dtype=np.float64)
    acc_unc = np.zeros((h, w), dtype=np.float64)
    acc_w = np.zeros((h, w), dtype=np.float64)

    y_starts = _tile_starts(h, eff_tile, eff_stride)
    x_starts = _tile_starts(w, eff_tile, eff_stride)

    model = model.to(device)
    for ys in y_starts:
        for xs in x_starts:
            ye, xe = ys + eff_tile, xs + eff_tile
            opt_t = torch.from_numpy(opt_image[:, ys:ye, xs:xe]).unsqueeze(0).to(device=device, dtype=torch.float32)
            msk_t = torch.from_numpy(mask[ys:ye, xs:xe]).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
            sar_t = (
                torch.from_numpy(sar_image[:, ys:ye, xs:xe]).unsqueeze(0).to(device=device, dtype=torch.float32)
                if sar_image is not None
                else None
            )

            pred_t, unc_t = model.predict_with_uncertainty(opt_t, msk_t, sar_t, mc_passes=mc_passes)
            pred_np = pred_t[0].cpu().numpy()
            unc_np = unc_t[0, 0].cpu().numpy()

            acc_pred[:, ys:ye, xs:xe] += pred_np * win[None, ...]
            acc_unc[ys:ye, xs:xe] += unc_np * win
            acc_w[ys:ye, xs:xe] += win

    blended = (acc_pred / np.maximum(acc_w[None, ...], 1e-8)).astype(np.float32)
    uncertainty = (acc_unc / np.maximum(acc_w, 1e-8)).astype(np.float32)

    # Final scene-level exact clear-pixel compositing guarantee (Eq. 5)
    m_bin = mask >= 0.5
    cloud_free = np.where(m_bin[None, ...], blended, opt_image.astype(np.float32)).astype(np.float32)
    uncertainty = np.where(m_bin, uncertainty, 0.0).astype(np.float32)

    elapsed = time.perf_counter() - t0
    return cloud_free, uncertainty, elapsed


def infer_geotiff(
    model: ResidualUNet,
    opt_tif_path: Path | str,
    mask_tif_path: Path | str,
    out_dir: Path | str,
    sar_tif_path: Optional[Path | str] = None,
    tile_size: int = 256,
    stride: int = 192,
    mc_passes: int = 4,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Read georeferenced GeoTIFFs, reconstruct cloudy regions, and write GeoTIFF + JSON artifacts."""
    opt_path = Path(opt_tif_path)
    msk_path = Path(mask_tif_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with rasterio.open(opt_path) as src:
        opt_arr = src.read().astype(np.float32)
        profile = src.profile.copy()
        band_descriptions = src.descriptions
        crs_str = str(src.crs) if src.crs else None
        transform_tuple = tuple(src.transform)[:6]
        nodata_val = src.nodata

    with rasterio.open(msk_path) as msrc:
        mask_arr = msrc.read(1).astype(np.float32)

    sar_arr = None
    if sar_tif_path is not None:
        with rasterio.open(sar_tif_path) as ssrc:
            sar_arr = ssrc.read().astype(np.float32)

    cloud_free, uncertainty, elapsed = sliding_window_infer(
        model=model,
        opt_image=opt_arr,
        mask=mask_arr,
        sar_image=sar_arr,
        tile_size=tile_size,
        stride=stride,
        mc_passes=mc_passes,
        device=device,
    )

    clear_diff = verify_clear_pixel_invariance(cloud_free, opt_arr, mask_arr)

    cf_path = out_path / "cloud_free.tif"
    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=3)
    with rasterio.open(cf_path, "w", **out_profile) as dst:
        dst.write(cloud_free)
        if band_descriptions:
            for idx, desc in enumerate(band_descriptions[:3], start=1):
                if desc:
                    dst.set_band_description(idx, desc)

    single_profile = profile.copy()
    single_profile.update(dtype="float32", count=1)

    mask_out_path = out_path / "mask.tif"
    with rasterio.open(mask_out_path, "w", **single_profile) as dst:
        dst.write(mask_arr[None, ...])
        dst.set_band_description(1, "cloud_shadow_mask")

    # Confidence map = 1 / (1 + uncertainty) in (0, 1], with 1.0 on observed clear pixels
    confidence = (1.0 / (1.0 + uncertainty)).astype(np.float32)
    conf_out_path = out_path / "confidence.tif"
    with rasterio.open(conf_out_path, "w", **single_profile) as dst:
        dst.write(confidence[None, ...])
        dst.set_band_description(1, "reconstruction_confidence")

    log_data: Dict[str, Any] = {
        "input_optical": str(opt_path),
        "input_mask": str(msk_path),
        "input_sar": str(sar_tif_path) if sar_tif_path else None,
        "outputs": {
            "cloud_free_geotiff": str(cf_path),
            "mask_geotiff": str(mask_out_path),
            "confidence_geotiff": str(conf_out_path),
        },
        "geospatial_metadata": {
            "crs": crs_str,
            "transform": transform_tuple,
            "nodata": nodata_val,
            "shape": list(opt_arr.shape),
        },
        "scientific_audit": {
            "cloud_shadow_coverage": float(np.mean(mask_arr >= 0.5)),
            "clear_pixel_max_abs_diff": clear_diff,
            "mc_dropout_passes": mc_passes,
            "params_m": count_parameters_millions(model),
            "inference_seconds": elapsed,
            "reconstructed_pixels_flagged": True,
        },
    }
    log_path = out_path / "processing_log.json"
    log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
    return log_data
