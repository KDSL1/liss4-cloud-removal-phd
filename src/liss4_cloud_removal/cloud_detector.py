"""Real-data Cloud, Thin-Haze & Cloud-Shadow Detector for 3-band LISS-IV / Sentinel-2 / RGB imagery.

Designed specifically for real orbital satellite imagery:
- Excludes NoData swath borders from cloud and shadow masks
- Distinguishes spectrally neutral bright clouds from warm bright sandbars / bare soil
- Separates thick opaque cloud cores, semi-transparent thin cloud/haze halos, and cast shadows
- Auto-estimates the dominant cloud-to-shadow projection vector directly from image correlation
  when solar azimuth is unknown (works across any season, latitude, or uploaded satellite image)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, gaussian_filter


@dataclass
class DetectionResult:
    soft_mask: np.ndarray            # (H, W) float32 in [0, 1]
    binary_mask: np.ndarray          # (H, W) float32 in {0, 1}
    cloud_mask: np.ndarray           # (H, W) bool (thick | thin)
    thick_cloud_mask: np.ndarray     # (H, W) bool (opaque cores requiring inpainting/SAR/temporal)
    thin_cloud_mask: np.ndarray      # (H, W) bool (translucent haze recoverable via scattering inversion)
    shadow_mask: np.ndarray          # (H, W) bool (dark cast shadows recoverable via illumination boost)
    cloud_fraction: float
    shadow_fraction: float
    total_fraction: float
    estimated_shadow_offset: Tuple[int, int] = (0, 0)


def _shift_bool(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    shifted = np.roll(mask, shift=(dy, dx), axis=(0, 1))
    if dy > 0:
        shifted[:dy, :] = False
    elif dy < 0:
        shifted[dy:, :] = False
    if dx > 0:
        shifted[:, :dx] = False
    elif dx < 0:
        shifted[:, dx:] = False
    return shifted


def _estimate_shadow_vector(
    cloud_mask: np.ndarray,
    dark_candidates: np.ndarray,
    max_offset: int = 28,
) -> Tuple[int, int]:
    """Find the (dy, dx) offset where shifted clouds overlap most strongly with dark shadow pixels."""
    best_score = -1.0
    best_vec = (10, -10)
    # Search 16 azimuth directions and 3 radii
    for angle_deg in range(0, 360, 22):
        rad = np.deg2rad(angle_deg)
        for radius in (8, 16, min(24, max_offset)):
            dy = int(round(np.sin(rad) * radius))
            dx = int(round(np.cos(rad) * radius))
            if dy == 0 and dx == 0:
                continue
            proj = _shift_bool(cloud_mask, dy, dx) & (~cloud_mask)
            n_proj = int(np.sum(proj))
            if n_proj < 10:
                continue
            overlap = float(np.sum(proj & dark_candidates)) / (n_proj + 1e-6)
            if overlap > best_score:
                best_score = overlap
                best_vec = (dy, dx)
    return best_vec


def detect_clouds_and_shadows(
    image_chw: np.ndarray,
    cloud_threshold: float = 0.62,
    shadow_threshold: float = 0.20,
    sun_azimuth_deg: Optional[float] = None,
    max_shadow_offset_px: int = 28,
    dilation_px: int = 3,
    detect_shadows: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> DetectionResult:
    """Detect thick clouds, thin haze halos, and cast cloud shadows on real (3, H, W) imagery in [0, 1]."""
    img = np.asarray(image_chw, dtype=np.float32)
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) array, got {img.shape}")

    _, h, w = img.shape
    if valid_mask is None:
        valid = np.all(np.isfinite(img), axis=0) & (np.max(img, axis=0) > 1e-5)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
    if not np.any(valid):
        valid = np.ones((h, w), dtype=bool)

    c0, c1, c2 = img[0], img[1], img[2]
    brightness = (c0 + c1 + c2) / 3.0
    max_c = np.maximum(np.maximum(c0, c1), c2)
    min_c = np.minimum(np.minimum(c0, c1), c2)
    chroma = max_c - min_c
    rel_sat = chroma / (max_c + 1e-5)

    # Adaptive land baseline brightness so dark forest and bright urban scenes both work cleanly
    val_bright = brightness[valid]
    med_bright = float(np.percentile(val_bright, 50))
    p90_bright = float(np.percentile(val_bright, 90))

    # Sandbars have noticeably warm/colored tint (higher relative saturation), while real clouds
    # are both bright AND spectrally neutral (low rel_sat, high min_c)
    whiteness = np.clip(min_c - 0.35 * chroma, 0.0, 1.0)
    eff_core_thr = min(cloud_threshold, max(0.45, med_bright + 0.32))
    if p90_bright < 0.45:
        # Raw reflectance scale (e.g. Sentinel-2 / LISS-IV in [0, 1] where clear land ~0.08-0.25)
        eff_core_thr = min(eff_core_thr, max(0.32, med_bright + 0.22))

    raw_thick = valid & (min_c > eff_core_thr) & (rel_sat < 0.22)
    if np.any(raw_thick):
        thick_clean = binary_opening(raw_thick, iterations=1)
        thick_clean = binary_closing(thick_clean, iterations=2)
        if dilation_px > 0:
            thick_clean = binary_dilation(thick_clean, iterations=max(1, dilation_px)) & valid
    else:
        thick_clean = np.zeros((h, w), dtype=bool)

    # Thin clouds / hazy fringes around thick clouds or bright low-saturation haze veils
    halo_zone = binary_dilation(thick_clean, iterations=max(4, dilation_px * 3)) & (~thick_clean) & valid
    thin_thr = max(0.18, eff_core_thr - 0.16)
    raw_thin = (
        halo_zone & (brightness > thin_thr) & (rel_sat < 0.38)
    ) | (
        valid & (~thick_clean) & (min_c > eff_core_thr - 0.08) & (rel_sat < 0.25)
    )
    if np.any(raw_thin):
        thin_clean = binary_closing(raw_thin, iterations=1)
        thin_clean = binary_dilation(thin_clean, iterations=1) & (~thick_clean) & valid
    else:
        thin_clean = np.zeros((h, w), dtype=bool)

    cloud_clean = thick_clean | thin_clean

    # Shadow detection: adaptive dark threshold relative to clear-land median + directional cloud projection
    shadow_clean = np.zeros((h, w), dtype=bool)
    est_vec = (0, 0)
    if detect_shadows and np.any(cloud_clean):
        clear_est = valid & (~cloud_clean)
        clear_med = float(np.median(brightness[clear_est])) if np.any(clear_est) else med_bright
        eff_shadow_thr = min(shadow_threshold, max(0.06, clear_med * 0.62))
        dark_pix = valid & (~cloud_clean) & (brightness < eff_shadow_thr)

        search_zone = np.zeros((h, w), dtype=bool)
        if sun_azimuth_deg is None:
            est_vec = _estimate_shadow_vector(cloud_clean, dark_pix, max_offset=max_shadow_offset_px)
            # Search along the estimated shadow vector + local neighborhood
            for frac in (0.35, 0.65, 1.0, 1.35):
                dy = int(round(est_vec[0] * frac))
                dx = int(round(est_vec[1] * frac))
                search_zone |= _shift_bool(cloud_clean, dy, dx)
            search_zone = binary_dilation(search_zone, iterations=4)
        else:
            rad = np.deg2rad(sun_azimuth_deg)
            est_vec = (int(round(np.sin(rad) * 14)), int(round(np.cos(rad) * 14)))
            for step in range(4, max(5, max_shadow_offset_px + 1), 4):
                dy = int(round(np.sin(rad) * step))
                dx = int(round(np.cos(rad) * step))
                search_zone |= _shift_bool(cloud_clean, dy, dx)

        raw_shadow = search_zone & dark_pix & (~cloud_clean)
        if np.any(raw_shadow):
            shadow_clean = binary_opening(raw_shadow, iterations=1)
            shadow_clean = binary_closing(shadow_clean, iterations=2)
            shadow_clean = binary_dilation(shadow_clean, iterations=max(1, dilation_px // 2)) & (~cloud_clean) & valid

    combined_bin = (cloud_clean | shadow_clean) & valid

    # Smooth soft probability map (thick=1.0, thin/shadow=0.6-0.85, feathered edges)
    soft = np.zeros((h, w), dtype=np.float32)
    soft[shadow_clean] = 0.70
    soft[thin_clean] = 0.80
    soft[thick_clean] = 1.00
    soft = np.clip(gaussian_filter(soft, sigma=1.5), 0.0, 1.0)
    soft = np.where(combined_bin, np.maximum(soft, 0.55), np.minimum(soft, 0.35)).astype(np.float32)
    soft = np.where(valid, soft, 0.0).astype(np.float32)

    return DetectionResult(
        soft_mask=soft,
        binary_mask=combined_bin.astype(np.float32),
        cloud_mask=cloud_clean,
        thick_cloud_mask=thick_clean,
        thin_cloud_mask=thin_clean,
        shadow_mask=shadow_clean,
        cloud_fraction=float(np.mean(cloud_clean[valid])),
        shadow_fraction=float(np.mean(shadow_clean[valid])),
        total_fraction=float(np.mean(combined_bin[valid])),
        estimated_shadow_offset=est_vec,
    )
