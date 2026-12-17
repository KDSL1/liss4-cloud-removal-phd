"""Rule-based and geometry-aware Cloud & Cloud-Shadow Detector for 3-band LISS-IV / RGB imagery.

Implements Section IV-B of the paper:
- Brightness + visible/NIR whiteness & low-chroma cloud probability
- Geometric shadow offset search along solar azimuth + low-NIR / low-luminance heuristic
- Morphological cleanup & soft dilation returning both soft probability and binary masks
- Radiometry-preserving: operates without histogram equalization or contrast falsification
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, gaussian_filter


@dataclass
class DetectionResult:
    soft_mask: np.ndarray        # (H, W) float32 in [0, 1]
    binary_mask: np.ndarray      # (H, W) float32 in {0, 1}
    cloud_mask: np.ndarray       # (H, W) bool
    shadow_mask: np.ndarray      # (H, W) bool
    cloud_fraction: float
    shadow_fraction: float
    total_fraction: float


def detect_clouds_and_shadows(
    image_chw: np.ndarray,
    cloud_threshold: float = 0.62,
    shadow_threshold: float = 0.20,
    sun_azimuth_deg: float = 135.0,
    max_shadow_offset_px: int = 24,
    dilation_px: int = 3,
    detect_shadows: bool = True,
) -> DetectionResult:
    """Detect thin/thick clouds and geometrically paired cloud shadows from a (3, H, W) image in [0, 1].

    Works seamlessly for both LISS-IV (G, R, NIR) and standard RGB satellite images.
    """
    img = np.asarray(image_chw, dtype=np.float32)
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) array, got {img.shape}")

    c0, c1, c2 = img[0], img[1], img[2]
    brightness = (c0 + c1 + c2) / 3.0
    max_c = np.maximum(np.maximum(c0, c1), c2)
    min_c = np.minimum(np.minimum(c0, c1), c2)
    chroma = max_c - min_c  # Clouds are bright AND spectrally flat (low chroma)

    # Whiteness / cloud score: high brightness + low inter-band spread
    whiteness = np.clip(brightness - 0.55 * chroma, 0.0, 1.0)
    # Adaptive boost for high-reflectance opaque cores
    bright_core = (min_c > cloud_threshold) & (chroma < 0.28)
    thin_haze = (whiteness > max(0.35, cloud_threshold - 0.08)) & (brightness > cloud_threshold)
    raw_cloud = bright_core | thin_haze

    # Morphological cleanup (remove isolated salt noise, close tiny holes)
    if np.any(raw_cloud):
        cloud_clean = binary_opening(raw_cloud, iterations=1)
        cloud_clean = binary_closing(cloud_clean, iterations=2)
        if dilation_px > 0:
            cloud_clean = binary_dilation(cloud_clean, iterations=dilation_px)
    else:
        cloud_clean = raw_cloud

    # Shadow detection: geometric offset from detected clouds + low reflectance heuristic
    shadow_clean = np.zeros_like(cloud_clean, dtype=bool)
    if detect_shadows and np.any(cloud_clean):
        rad = np.deg2rad(sun_azimuth_deg)
        search_zone = np.zeros_like(cloud_clean, dtype=bool)
        for step in range(4, max(5, max_shadow_offset_px + 1), 4):
            dy = int(round(np.sin(rad) * step))
            dx = int(round(np.cos(rad) * step))
            shifted = np.roll(cloud_clean, shift=(dy, dx), axis=(0, 1))
            if dy > 0:
                shifted[:dy, :] = False
            elif dy < 0:
                shifted[dy:, :] = False
            if dx > 0:
                shifted[:, :dx] = False
            elif dx < 0:
                shifted[:, dx:] = False
            search_zone |= shifted

        # Low-NIR / low-luminance candidate inside geometric shadow projection zone
        dark_pix = (brightness < shadow_threshold) & (c2 < shadow_threshold + 0.12)
        raw_shadow = search_zone & dark_pix & (~cloud_clean)
        if np.any(raw_shadow):
            shadow_clean = binary_closing(raw_shadow, iterations=1)
            shadow_clean = binary_dilation(shadow_clean, iterations=max(1, dilation_px // 2)) & (~cloud_clean)

    combined_bin = cloud_clean | shadow_clean
    # Soft probability map for loss weighting and smooth blending transitions
    cloud_prob = np.clip((whiteness - (cloud_threshold - 0.20)) / 0.35, 0.0, 1.0)
    soft = np.where(combined_bin, np.maximum(cloud_prob, 0.75), cloud_prob * 0.25)
    soft = np.clip(gaussian_filter(soft.astype(np.float32), sigma=1.2), 0.0, 1.0)
    soft = np.where(combined_bin, np.maximum(soft, 0.55), soft).astype(np.float32)

    return DetectionResult(
        soft_mask=soft,
        binary_mask=combined_bin.astype(np.float32),
        cloud_mask=cloud_clean,
        shadow_mask=shadow_clean,
        cloud_fraction=float(np.mean(cloud_clean)),
        shadow_fraction=float(np.mean(shadow_clean)),
        total_fraction=float(np.mean(combined_bin)),
    )
