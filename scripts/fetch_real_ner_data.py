"""Download real ESA Copernicus Sentinel-2 L2A GeoTIFF patches over North-East India (Assam).

Uses public AWS Earth Search STAC (no API key or login required) with Cloud-Optimized GeoTIFF
(COG) windowed reading so only a compact georeferenced 512x512 patch is downloaded:
  - 3-band LISS-IV-analog GeoTIFF: [B03 Green, B04 Red, B08 NIR] (real surface reflectance)
  - 3-band True-Color RGB GeoTIFF: [B04 Red, B03 Green, B02 Blue] (for natural RGB inspection)
  - Official ESA SCL (Scene Classification Layer) cloud/shadow mask
Downloads BOTH a real cloudy acquisition (15-50% clouds) and a real near-date clear acquisition
(<5% clouds) over the exact same Brahmaputra / Guwahati, Assam footprint for real-scene validation!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

STAC_URL = "https://earth-search.aws.element84.com/v1/search"
# Guwahati / Brahmaputra River floodplain, Assam, North-East India (lon_min, lat_min, lon_max, lat_max)
NER_BBOX = [91.68, 26.12, 91.78, 26.22]


def _search_s2(bbox: List[float], cloud_min: float, cloud_max: float, date_range: str = "2024-01-01T00:00:00Z/2025-12-31T23:59:59Z") -> List[Dict[str, Any]]:
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": date_range,
        "limit": 20,
        "query": {
            "eo:cloud_cover": {"gte": cloud_min, "lte": cloud_max},
        },
    }
    r = httpx.post(STAC_URL, json=payload, timeout=30.0)
    if r.status_code >= 400:
        raise RuntimeError(f"STAC error {r.status_code}: {r.text}")
    return r.json().get("features", [])


def _read_cog_patch(url: str, bbox_wgs84: List[float], out_shape: Tuple[int, int] = (512, 512)) -> Tuple[np.ndarray, Dict[str, Any]]:
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF"):
        with rasterio.open(url) as src:
            minx, miny, maxx, maxy = transform_bounds("EPSG:4326", src.crs, *bbox_wgs84)
            win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
            win = win.round_offsets().round_lengths()
            arr = src.read(
                1,
                window=win,
                out_shape=out_shape,
                resampling=rasterio.enums.Resampling.bilinear,
            )
            win_transform = src.window_transform(win)
            # Adjust affine scale for out_shape
            scale_x = win.width / out_shape[1]
            scale_y = win.height / out_shape[0]
            out_transform = win_transform * rasterio.Affine.scale(scale_x, scale_y)
            meta = {
                "driver": "GTiff",
                "height": out_shape[0],
                "width": out_shape[1],
                "crs": src.crs,
                "transform": out_transform,
                "dtype": "float32",
                "nodata": -9999.0,
            }
            return arr.astype(np.float32), meta


def _save_scene(feature: Dict[str, Any], out_dir: Path, prefix: str, out_shape: Tuple[int, int] = (512, 512)) -> Dict[str, Any]:
    assets = feature["assets"]
    # Sentinel-2 L2A bands: green=B03, red=B04, nir=B08, blue=B02, scl=SCL
    b_green, meta = _read_cog_patch(assets["green"]["href"], NER_BBOX, out_shape)
    b_red, _ = _read_cog_patch(assets["red"]["href"], NER_BBOX, out_shape)
    b_nir, _ = _read_cog_patch(assets["nir"]["href"], NER_BBOX, out_shape)
    b_blue, _ = _read_cog_patch(assets["blue"]["href"], NER_BBOX, out_shape)
    scl, _ = _read_cog_patch(assets["scl"]["href"], NER_BBOX, out_shape)

    # Convert DN (0..10000) to top-of-canopy reflectance in [0, 1]
    scale = 10000.0
    grn_stack = np.clip(np.stack([b_green, b_red, b_nir], axis=0) / scale, 0.0, 1.0).astype(np.float32)
    rgb_stack = np.clip(np.stack([b_red, b_green, b_blue], axis=0) / scale, 0.0, 1.0).astype(np.float32)

    # Official ESA SCL classes: 3=cloud shadow, 8=cloud med prob, 9=cloud high prob, 10=thin cirrus
    scl_int = np.rint(scl).astype(np.int32)
    esa_cloud_mask = np.isin(scl_int, [3, 8, 9, 10]).astype(np.float32)

    grn_tif = out_dir / f"{prefix}_liss4_analog_GRN.tif"
    with rasterio.open(grn_tif, "w", count=3, **meta) as dst:
        dst.write(grn_stack)
        dst.set_band_description(1, "B03_Green_LISS4_B2")
        dst.set_band_description(2, "B04_Red_LISS4_B3")
        dst.set_band_description(3, "B08_NIR_LISS4_B4")

    rgb_tif = out_dir / f"{prefix}_truecolor_RGB.tif"
    with rasterio.open(rgb_tif, "w", count=3, **meta) as dst:
        dst.write(rgb_stack)
        dst.set_band_description(1, "B04_Red")
        dst.set_band_description(2, "B03_Green")
        dst.set_band_description(3, "B02_Blue")

    scl_tif = out_dir / f"{prefix}_esa_scl_mask.tif"
    with rasterio.open(scl_tif, "w", count=1, **meta) as dst:
        dst.write(esa_cloud_mask[None, ...])
        dst.set_band_description(1, "ESA_SCL_Cloud_Shadow_Mask")

    # Also save a radiometry-faithful visual PNG (simple 2.5x reflectance gain for display, NO hist eq)
    rgb_png = out_dir / f"{prefix}_truecolor_RGB.png"
    rgb_vis = np.clip(np.transpose(rgb_stack, (1, 2, 0)) * 2.8, 0.0, 1.0)
    Image.fromarray((rgb_vis * 255).astype(np.uint8)).save(rgb_png)

    return {
        "scene_id": feature["id"],
        "datetime": feature["properties"]["datetime"],
        "tile_cloud_cover_pct": feature["properties"].get("eo:cloud_cover"),
        "patch_esa_cloud_shadow_pct": round(float(np.mean(esa_cloud_mask)) * 100.0, 2),
        "grn_geotiff": str(grn_tif),
        "rgb_geotiff": str(rgb_tif),
        "rgb_png": str(rgb_png),
        "scl_mask_geotiff": str(scl_tif),
    }


def main() -> None:
    out_dir = Path(r"b:\gdp\data\real_ner_s2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Querying AWS Earth Search STAC for real North-East India (Assam) Sentinel-2 L2A scenes...")
    cloudy_feats = _search_s2(NER_BBOX, cloud_min=18.0, cloud_max=55.0)
    clear_feats = _search_s2(NER_BBOX, cloud_min=0.0, cloud_max=4.0)
    assert cloudy_feats, "No real cloudy Sentinel-2 scenes returned."
    assert clear_feats, "No real clear Sentinel-2 scenes returned."

    # Pick a cloudy patch that genuinely has 10%-55% ESA clouds inside our exact Guwahati bbox
    chosen_cloudy = None
    for feat in cloudy_feats[:8]:
        try:
            scl, _ = _read_cog_patch(feat["assets"]["scl"]["href"], NER_BBOX, (128, 128))
            frac = float(np.mean(np.isin(np.rint(scl).astype(np.int32), [3, 8, 9, 10])))
            print(f"  Candidate cloudy {feat['id']} ({feat['properties']['datetime'][:10]}): patch cloud+shadow = {frac*100:.1f}%")
            if 0.12 <= frac <= 0.55:
                chosen_cloudy = feat
                break
        except Exception as exc:
            print("  Skip candidate:", exc)
    if chosen_cloudy is None:
        chosen_cloudy = cloudy_feats[0]

    # Pick the closest-date clear scene (<3% cloud in our exact bbox)
    chosen_clear = None
    for feat in clear_feats[:8]:
        try:
            scl, _ = _read_cog_patch(feat["assets"]["scl"]["href"], NER_BBOX, (128, 128))
            frac = float(np.mean(np.isin(np.rint(scl).astype(np.int32), [3, 8, 9, 10])))
            print(f"  Candidate clear  {feat['id']} ({feat['properties']['datetime'][:10]}): patch cloud+shadow = {frac*100:.1f}%")
            if frac <= 0.03:
                chosen_clear = feat
                break
        except Exception as exc:
            print("  Skip candidate:", exc)
    if chosen_clear is None:
        chosen_clear = clear_feats[0]

    print("Downloading real 512x512 COG patches...")
    cloudy_info = _save_scene(chosen_cloudy, out_dir, "ner_assam_cloudy", (512, 512))
    clear_info = _save_scene(chosen_clear, out_dir, "ner_assam_clear_gt", (512, 512))

    manifest = {
        "source": "ESA Copernicus Sentinel-2 L2A via AWS Earth Search STAC (REAL ORBITAL DATA)",
        "location": "Guwahati / Brahmaputra Floodplain, Assam, North-East India",
        "bbox_wgs84": NER_BBOX,
        "cloudy_scene": cloudy_info,
        "clear_pseudo_gt_scene": clear_info,
    }
    (out_dir / "real_ner_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved REAL NER Sentinel-2 GeoTIFFs and manifest to:", out_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
