"""Synthetic LISS-IV (G, R, NIR) + Sentinel-1 SAR (VV, VH) and coupled cloud/shadow generator.

Implements Section IV-G of the paper:
- Thin cloud & haze via multi-octave fractal noise with atmospheric scattering Eq. (3)
- Thick opaque cloud regions
- Geometrically offset cloud shadows along a sampled solar azimuth with surface darkening
- Controllable cloud+shadow coverage in [10%, 70%]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class SyntheticSample:
    clear_opt: np.ndarray        # (3, H, W) [G, R, NIR] in [0, 1]
    cloudy_opt: np.ndarray       # (3, H, W) [G, R, NIR] in [0, 1]
    sar: np.ndarray              # (2, H, W) [VV, VH] normalized in [0, 1]
    soft_mask: np.ndarray        # (H, W) in [0, 1]
    binary_mask: np.ndarray      # (H, W) in {0.0, 1.0}
    transmission: np.ndarray     # (H, W) in [0, 1]
    cloud_type_map: np.ndarray   # (H, W) 0=clear, 1=thin, 2=thick, 3=shadow
    coverage: float


def generate_fractal_noise(height: int, width: int, seed: int = 42, octaves: int = 4) -> np.ndarray:
    """Generate smooth Perlin-style multi-octave fractal noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), dtype=np.float64)
    amplitude = 1.0
    total_amp = 0.0
    base_sigma = max(height, width) / 10.0

    for i in range(octaves):
        sigma = max(1.5, base_sigma / (2 ** i))
        white = rng.standard_normal((height, width))
        smooth = gaussian_filter(white, sigma=sigma, mode="reflect")
        acc += amplitude * smooth
        total_amp += amplitude
        amplitude *= 0.5

    acc /= total_amp
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
    return acc.astype(np.float32)


def synthesize_liss4_sar_scene(height: int = 256, width: int = 256, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Create a physically plausible synthetic NER LISS-IV (G, R, NIR) scene and paired SAR (VV, VH).

    Includes four distinct NER land-cover signatures:
      - Dense forest (moderate G, low R, high NIR -> high NDVI)
      - River/water channel (low NIR, low SAR backscatter)
      - Agricultural fields (moderate G/R, medium-high NIR)
      - Roads / settlements (higher G/R, strong SAR double-bounce VV/VH)
    """
    rng = np.random.default_rng(seed)
    n1 = generate_fractal_noise(height, width, seed=seed + 1, octaves=4)
    n2 = generate_fractal_noise(height, width, seed=seed + 2, octaves=3)

    # Start with dense NER forest background (G, R, NIR)
    opt = np.zeros((3, height, width), dtype=np.float32)
    opt[0] = 0.22 + 0.10 * n1  # B2 Green
    opt[1] = 0.14 + 0.08 * n1  # B3 Red
    opt[2] = 0.62 + 0.18 * n2  # B4 NIR

    # Agricultural parcels (blocky patches)
    ag_mask = n2 > 0.58
    opt[0, ag_mask] = 0.34 + 0.08 * n1[ag_mask]
    opt[1, ag_mask] = 0.28 + 0.08 * n1[ag_mask]
    opt[2, ag_mask] = 0.52 + 0.10 * n2[ag_mask]

    # Winding river floodplain
    yy, xx = np.mgrid[0:height, 0:width]
    river_center = width * 0.45 + 0.18 * width * np.sin(2.0 * np.pi * yy / max(height, 1) + rng.uniform(0, 2))
    river_mask = np.abs(xx - river_center) < max(4.0, width * 0.045)
    opt[0, river_mask] = 0.16
    opt[1, river_mask] = 0.12
    opt[2, river_mask] = 0.06

    # Road / built-up corridor
    road_y = int(height * rng.uniform(0.3, 0.7))
    road_mask = np.abs(yy - road_y) < max(2, height // 64)
    opt[0, road_mask] = 0.48
    opt[1, road_mask] = 0.46
    opt[2, road_mask] = 0.42

    # Mild sensor texture
    opt = np.clip(opt + rng.normal(0.0, 0.012, size=opt.shape), 0.01, 0.99).astype(np.float32)

    # Co-registered Sentinel-1 SAR (VV, VH) structural proxy (cloud-independent)
    sar = np.zeros((2, height, width), dtype=np.float32)
    sar[0] = 0.45 + 0.18 * n2  # VV forest volume/surface scatter
    sar[1] = 0.38 + 0.20 * n1  # VH cross-pol vegetation structure
    sar[0, ag_mask] = 0.32 + 0.10 * n1[ag_mask]
    sar[1, ag_mask] = 0.24 + 0.08 * n2[ag_mask]
    sar[0, river_mask] = 0.08  # Specular dark water
    sar[1, river_mask] = 0.05
    sar[0, road_mask] = 0.82   # High double-bounce/corner reflection
    sar[1, road_mask] = 0.65
    # Multiplicative speckle proxy
    speckle = rng.gamma(shape=8.0, scale=1.0 / 8.0, size=sar.shape).astype(np.float32)
    sar = np.clip(sar * speckle, 0.0, 1.0).astype(np.float32)
    return opt, sar


def synthesize_clouds_and_shadows(
    clear_opt: np.ndarray,
    sar: np.ndarray,
    target_coverage: float = 0.35,
    sun_azimuth_deg: float = 135.0,
    shadow_offset_px: int = 12,
    shadow_darkening: float = 0.45,
    seed: int = 42,
) -> SyntheticSample:
    """Apply coupled haze, thick opaque cloud, and geometrically offset cloud shadow."""
    rng = np.random.default_rng(seed)
    _, h, w = clear_opt.shape
    target_coverage = float(np.clip(target_coverage, 0.08, 0.75))

    cloud_field = generate_fractal_noise(h, w, seed=seed + 101, octaves=4)
    # Allocate ~75% of target coverage to clouds (thin + thick), remainder to offset shadows
    cloud_quantile = 1.0 - min(0.72, target_coverage * 0.78)
    thr_thin = float(np.quantile(cloud_field, cloud_quantile))
    thr_thick = float(np.quantile(cloud_field, min(0.98, cloud_quantile + (1.0 - cloud_quantile) * 0.55)))

    alpha_cloud = np.clip((cloud_field - thr_thin) / (1.0 - thr_thin + 1e-6), 0.0, 1.0)
    thick_mask = cloud_field >= thr_thick
    thin_mask = (cloud_field >= thr_thin) & (~thick_mask)

    # Geometric shadow offset along solar azimuth
    rad = np.deg2rad(sun_azimuth_deg)
    dy = int(round(np.sin(rad) * shadow_offset_px))
    dx = int(round(np.cos(rad) * shadow_offset_px))
    cloud_bin = cloud_field >= thr_thin
    shifted = np.roll(cloud_bin, shift=(dy, dx), axis=(0, 1))
    # Clear wrapped edges
    if dy > 0:
        shifted[:dy, :] = False
    elif dy < 0:
        shifted[dy:, :] = False
    if dx > 0:
        shifted[:, :dx] = False
    elif dx < 0:
        shifted[:, dx:] = False

    shadow_mask = shifted & (~cloud_bin)
    shadow_soft = gaussian_filter(shadow_mask.astype(np.float32), sigma=1.5)
    shadow_soft = np.where(cloud_bin, 0.0, np.clip(shadow_soft, 0.0, 1.0))

    # Coupled degradation Eq. (3) with per-band atmospheric light A_c (G, R, NIR)
    A_band = np.array([0.88, 0.90, 0.84], dtype=np.float32)[:, None, None]
    transmission = np.clip(1.0 - 0.85 * alpha_cloud, 0.05, 1.0).astype(np.float32)
    transmission = np.where(thick_mask, 0.02, transmission).astype(np.float32)

    # Shadow darkening applied to surface reflectance before atmospheric scattering
    darkened = clear_opt * (1.0 - shadow_darkening * shadow_soft[None, ...])

    # Thin haze + cloud component C
    C = np.where(thick_mask[None, ...], 0.92 + rng.uniform(-0.03, 0.03, size=(3, 1, 1)), 0.0).astype(np.float32)
    hazy = darkened * transmission[None, ...] + A_band * (1.0 - transmission[None, ...])
    cloudy_opt = np.where(thick_mask[None, ...], np.clip(0.05 * darkened + C, 0.0, 1.0), hazy)
    cloudy_opt = np.clip(cloudy_opt, 0.0, 1.0).astype(np.float32)

    soft_mask = np.clip(np.maximum(alpha_cloud, shadow_soft), 0.0, 1.0).astype(np.float32)
    binary_mask = (cloud_bin | shadow_mask).astype(np.float32)

    cloud_type = np.zeros((h, w), dtype=np.uint8)
    cloud_type[thin_mask] = 1
    cloud_type[thick_mask] = 2
    cloud_type[shadow_mask] = 3

    return SyntheticSample(
        clear_opt=clear_opt.astype(np.float32),
        cloudy_opt=cloudy_opt,
        sar=sar.astype(np.float32),
        soft_mask=soft_mask,
        binary_mask=binary_mask,
        transmission=transmission,
        cloud_type_map=cloud_type,
        coverage=float(np.mean(binary_mask)),
    )
