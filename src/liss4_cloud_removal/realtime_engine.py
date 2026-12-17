"""Unified real-time cloud & shadow removal engine for Colab GPU, Gradio, and GeoTIFF I/O.

Handles both georeferenced GeoTIFFs (preserving CRS/affine/NoData/radiometry via per-band
2nd-98th percentile normalization without histogram equalization) and standard PNG/JPG images.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
from PIL import Image
import rasterio
import torch

from liss4_cloud_removal.cloud_detector import DetectionResult, detect_clouds_and_shadows
from liss4_cloud_removal.inference import cosine_window_2d, _tile_starts
from liss4_cloud_removal.metrics import evaluate_reconstruction, verify_clear_pixel_invariance
from liss4_cloud_removal.models import PhysicalParameterNetwork, count_parameters_millions
from liss4_cloud_removal.sas_attention import PhysicsGuidedSASDiffusion
from liss4_cloud_removal.sota_backbones import (
    DiffCRFastModel,
    DSen2CRNet,
    GLFFusionNet,
    InstantPhysicsCloudRemover,
)

ModelName = Literal["instant_physics", "dsen2cr", "glf_cr", "diffcr", "sas_diffusion"]


@dataclass
class LoadedImage:
    array_norm: np.ndarray            # (3, H, W) float32 in [0, 1]
    band_low: np.ndarray              # (3, 1, 1) percentile lower bound for inverse scaling
    band_high: np.ndarray             # (3, 1, 1) percentile upper bound for inverse scaling
    is_geotiff: bool
    profile: Optional[Dict[str, Any]]
    band_descriptions: Optional[Tuple[Optional[str], ...]]
    orig_dtype: str
    valid_mask: Optional[np.ndarray] = None  # (H, W) bool excluding NoData swath borders


def normalize_per_band_percentile(
    arr_chw: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radiometry-safe per-band percentile normalization (Section III-C, NO histogram equalization)."""
    arr = np.asarray(arr_chw, dtype=np.float32)
    lows = np.zeros((arr.shape[0], 1, 1), dtype=np.float32)
    highs = np.ones((arr.shape[0], 1, 1), dtype=np.float32)
    norm = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[0]):
        band = arr[c]
        mask = np.isfinite(band) if valid_mask is None else (np.isfinite(band) & valid_mask)
        finite = band[mask]
        if finite.size == 0:
            continue
        lo = float(np.percentile(finite, p_low))
        hi = float(np.percentile(finite, p_high))
        if hi - lo < 1e-6:
            lo = float(np.min(finite))
            hi = float(np.max(finite)) + 1e-6
        lows[c, 0, 0] = lo
        highs[c, 0, 0] = hi
        norm[c] = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    return norm, lows, highs


def load_optical_image(path: str | Path) -> LoadedImage:
    """Load a real GeoTIFF (LISS-IV 3-band, Sentinel-2 3/4/13-band) or PNG/JPG into (3, H, W)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".tif", ".tiff"}:
        with rasterio.open(p) as src:
            nodata = src.nodata
            if src.count >= 12:
                # Standard 12/13-band Sentinel-2 stack: select B03 (Green), B04 (Red), B08 (NIR)
                raw = src.read([3, 4, 8])
            elif src.count >= 3:
                raw = src.read([1, 2, 3])
            else:
                raw = np.repeat(src.read([1]), 3, axis=0)
            profile = src.profile.copy()
            descs = src.descriptions

        valid = np.all(np.isfinite(raw), axis=0)
        if nodata is not None and np.isfinite(nodata):
            valid &= ~np.all(raw == nodata, axis=0)
        valid &= np.max(raw, axis=0) > 0

        if raw.dtype == np.uint8:
            norm = raw.astype(np.float32) / 255.0
            lows = np.zeros((3, 1, 1), dtype=np.float32)
            highs = np.full((3, 1, 1), 255.0, dtype=np.float32)
        elif float(np.nanmax(raw[np.isfinite(raw)])) <= 1.05 and float(np.nanmin(raw[np.isfinite(raw)])) >= -0.05:
            norm = np.clip(raw.astype(np.float32), 0.0, 1.0)
            lows = np.zeros((3, 1, 1), dtype=np.float32)
            highs = np.ones((3, 1, 1), dtype=np.float32)
        else:
            norm, lows, highs = normalize_per_band_percentile(raw, valid_mask=valid)
        norm = np.where(valid[None, ...], norm, 0.0).astype(np.float32)
        return LoadedImage(
            array_norm=norm,
            band_low=lows,
            band_high=highs,
            is_geotiff=True,
            profile=profile,
            band_descriptions=descs,
            orig_dtype=str(raw.dtype),
            valid_mask=valid,
        )

    pil_img = Image.open(p).convert("RGB")
    arr_hwc = np.asarray(pil_img, dtype=np.float32) / 255.0
    arr_chw = np.transpose(arr_hwc, (2, 0, 1))
    valid = np.ones(arr_chw.shape[1:], dtype=bool)
    return LoadedImage(
        array_norm=arr_chw,
        band_low=np.zeros((3, 1, 1), dtype=np.float32),
        band_high=np.full((3, 1, 1), 255.0, dtype=np.float32),
        is_geotiff=False,
        profile=None,
        band_descriptions=("Band1", "Band2", "Band3"),
        orig_dtype="uint8",
        valid_mask=valid,
    )


def load_optional_sar(path: Optional[str | Path], target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path:
        return None
    p = Path(path)
    h, w = target_hw
    if p.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(p) as src:
            raw = src.read().astype(np.float32)
    else:
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        raw = np.stack([arr, arr], axis=0)
    if raw.shape[0] == 1:
        raw = np.repeat(raw, 2, axis=0)
    elif raw.shape[0] > 2:
        raw = raw[:2]
    norm, _, _ = normalize_per_band_percentile(raw)
    if norm.shape[1:] != (h, w):
        t = torch.from_numpy(norm).unsqueeze(0)
        t = torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        norm = t[0].numpy()
    return norm.astype(np.float32)


@dataclass
class RealTimeOutput:
    cloudy_chw: np.ndarray
    clear_chw: np.ndarray
    mask_hw: np.ndarray
    soft_mask_hw: np.ndarray
    uncertainty_hw: np.ndarray
    confidence_hw: np.ndarray
    detection: DetectionResult
    clear_pixel_max_diff: float
    latency_ms: float
    device: str
    model_name: str
    params_m: float
    kpis: Optional[Dict[str, Any]] = None


class RealTimeCloudRemover:
    """Real-time GPU/CPU multi-backbone cloud removal engine with exact Eq. (5) compositing."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models: Dict[str, torch.nn.Module] = {
            "instant_physics": InstantPhysicsCloudRemover(diffusion_iters=40).to(self.device).eval(),
            "dsen2cr": DSen2CRNet(feature_dim=64, num_blocks=6).to(self.device).eval(),
            "glf_cr": GLFFusionNet(dim=48).to(self.device).eval(),
            "diffcr": DiffCRFastModel(dim=48).to(self.device).eval(),
            "sas_diffusion": PhysicsGuidedSASDiffusion(dim=32, use_sas=True).to(self.device).eval(),
        }
        self.ppn_helper = PhysicalParameterNetwork(opt_channels=3, sar_channels=2, dim=24).to(self.device).eval()

    def register_model(self, name: str, model: torch.nn.Module) -> None:
        """Hot-swap a trained or downloaded SOTA checkpoint into the live real-time engine."""
        self.models[name] = model.to(self.device).eval()

    @torch.no_grad()
    def _infer_tile(
        self,
        model_name: str,
        opt_t: torch.Tensor,
        msk_t: torch.Tensor,
        sar_t: Optional[torch.Tensor],
        mc_passes: int = 4,
        ddim_steps: int = 10,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        model = self.models[model_name]
        if isinstance(model, PhysicsGuidedSASDiffusion):
            return model.predict_with_uncertainty(
                opt_t, msk_t, aux=sar_t, mc_passes=max(1, min(mc_passes, 4)), ddim_steps=ddim_steps
            )
        if isinstance(model, DiffCRFastModel):
            ppn_out = self.ppn_helper(opt_t, sar_t)
            return model.sample_ddim(
                opt_t,
                msk_t,
                sar=sar_t,
                steps=ddim_steps,
                j_ppn=ppn_out.j_ppn,
                transmission=ppn_out.transmission_hat,
                ensemble_k=max(1, min(mc_passes, 4)),
            )
        return model.predict_with_uncertainty(opt_t, msk_t, aux=sar_t, mc_passes=mc_passes)

    @torch.no_grad()
    def remove_clouds_array(
        self,
        cloudy_chw: np.ndarray,
        sar_chw: Optional[np.ndarray] = None,
        mask_hw: Optional[np.ndarray] = None,
        gt_chw: Optional[np.ndarray] = None,
        temporal_ref_chw: Optional[np.ndarray] = None,
        valid_mask: Optional[np.ndarray] = None,
        model_name: ModelName = "instant_physics",
        cloud_threshold: float = 0.62,
        shadow_threshold: float = 0.20,
        sun_azimuth_deg: Optional[float] = None,
        detect_shadows: bool = True,
        tile_size: int = 256,
        stride: int = 192,
        mc_passes: int = 4,
        ddim_steps: int = 10,
    ) -> RealTimeOutput:
        t0 = time.perf_counter()
        if mask_hw is None:
            det = detect_clouds_and_shadows(
                cloudy_chw,
                cloud_threshold=cloud_threshold,
                shadow_threshold=shadow_threshold,
                sun_azimuth_deg=sun_azimuth_deg,
                detect_shadows=detect_shadows,
                valid_mask=valid_mask,
            )
            soft_m = det.soft_mask
            bin_m = det.binary_mask
        else:
            soft_m = np.clip(mask_hw.astype(np.float32), 0.0, 1.0)
            bin_m = (soft_m >= 0.5).astype(np.float32)
            thick_b = bin_m >= 0.5
            det = DetectionResult(
                soft_mask=soft_m,
                binary_mask=bin_m,
                cloud_mask=thick_b,
                thick_cloud_mask=thick_b,
                thin_cloud_mask=np.zeros_like(thick_b, dtype=bool),
                shadow_mask=np.zeros_like(thick_b, dtype=bool),
                cloud_fraction=float(np.mean(thick_b)),
                shadow_fraction=0.0,
                total_fraction=float(np.mean(thick_b)),
            )

        _, h, w = cloudy_chw.shape

        # Fast-path full-scene real-data physics + deshadowing + thick-cloud / temporal restoration
        if model_name == "instant_physics":
            clear_out, unc = InstantPhysicsCloudRemover.restore_real_scene(
                cloudy_chw=cloudy_chw,
                thick_mask=det.thick_cloud_mask,
                thin_mask=det.thin_cloud_mask,
                shadow_mask=det.shadow_mask,
                sar_chw=sar_chw,
                temporal_ref_chw=temporal_ref_chw,
            )
        else:
            eff_tile = min(tile_size, h, w)
            eff_stride = min(stride, eff_tile)
            win = cosine_window_2d(eff_tile)

            acc_pred = np.zeros((3, h, w), dtype=np.float64)
            acc_unc = np.zeros((h, w), dtype=np.float64)
            acc_w = np.zeros((h, w), dtype=np.float64)

            use_amp = self.device.startswith("cuda")
            for ys in _tile_starts(h, eff_tile, eff_stride):
                for xs in _tile_starts(w, eff_tile, eff_stride):
                    ye, xe = ys + eff_tile, xs + eff_tile
                    opt_t = torch.from_numpy(cloudy_chw[:, ys:ye, xs:xe]).unsqueeze(0).to(self.device, dtype=torch.float32)
                    msk_t = torch.from_numpy(soft_m[ys:ye, xs:xe]).unsqueeze(0).unsqueeze(0).to(self.device, dtype=torch.float32)
                    sar_t = (
                        torch.from_numpy(sar_chw[:, ys:ye, xs:xe]).unsqueeze(0).to(self.device, dtype=torch.float32)
                        if sar_chw is not None
                        else None
                    )
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        pred_t, unc_t = self._infer_tile(
                            model_name, opt_t, msk_t, sar_t, mc_passes=mc_passes, ddim_steps=ddim_steps
                        )
                    acc_pred[:, ys:ye, xs:xe] += pred_t[0].float().cpu().numpy() * win[None, ...]
                    acc_unc[ys:ye, xs:xe] += unc_t[0, 0].float().cpu().numpy() * win
                    acc_w[ys:ye, xs:xe] += win

            blended = (acc_pred / np.maximum(acc_w[None, ...], 1e-8)).astype(np.float32)
            unc = (acc_unc / np.maximum(acc_w, 1e-8)).astype(np.float32)
            m_bool = bin_m >= 0.5
            clear_out = np.where(m_bool[None, ...], np.clip(blended, 0.0, 1.0), cloudy_chw.astype(np.float32)).astype(np.float32)
            unc = np.where(m_bool, unc, 0.0).astype(np.float32)

        conf = (1.0 / (1.0 + unc)).astype(np.float32)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        clear_diff = verify_clear_pixel_invariance(clear_out, cloudy_chw, bin_m)
        params_m = count_parameters_millions(self.models[model_name])

        kpis = None
        if gt_chw is not None:
            rep = evaluate_reconstruction(
                method=model_name,
                gt=gt_chw,
                pred_composited=clear_out,
                cloudy_input=cloudy_chw,
                mask=bin_m,
                uncertainty=unc,
                params_m=params_m,
                time_per_tile_s=latency_ms / 1000.0,
            )
            kpis = rep.to_dict()

        return RealTimeOutput(
            cloudy_chw=cloudy_chw.astype(np.float32),
            clear_chw=clear_out,
            mask_hw=bin_m,
            soft_mask_hw=soft_m,
            uncertainty_hw=unc,
            confidence_hw=conf,
            detection=det,
            clear_pixel_max_diff=clear_diff,
            latency_ms=latency_ms,
            device=self.device,
            model_name=model_name,
            params_m=params_m,
            kpis=kpis,
        )

    def save_outputs(
        self,
        loaded: LoadedImage,
        result: RealTimeOutput,
        out_dir: str | Path,
    ) -> Dict[str, str]:
        """Export reconstructed GeoTIFF (or PNG), mask, confidence map, and JSON audit log."""
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, str] = {}

        if loaded.is_geotiff and loaded.profile is not None:
            # Rescale back to native radiometric range
            denorm = result.clear_chw * (loaded.band_high - loaded.band_low) + loaded.band_low
            prof = loaded.profile.copy()
            prof.update(dtype="float32", count=3)
            cf_path = out_p / "unclouded_clear.tif"
            with rasterio.open(cf_path, "w", **prof) as dst:
                dst.write(denorm.astype(np.float32))
                if loaded.band_descriptions:
                    for idx, desc in enumerate(loaded.band_descriptions[:3], start=1):
                        if desc:
                            dst.set_band_description(idx, desc)
            s_prof = loaded.profile.copy()
            s_prof.update(dtype="float32", count=1)
            m_path = out_p / "cloud_shadow_mask.tif"
            with rasterio.open(m_path, "w", **s_prof) as dst:
                dst.write(result.mask_hw[None, ...].astype(np.float32))
            c_path = out_p / "confidence_map.tif"
            with rasterio.open(c_path, "w", **s_prof) as dst:
                dst.write(result.confidence_hw[None, ...].astype(np.float32))
            paths.update({"clear_geotiff": str(cf_path), "mask_geotiff": str(m_path), "confidence_geotiff": str(c_path)})

        # Always save quick-view PNGs for browser/Colab visualization
        clear_png = out_p / "unclouded_clear.png"
        Image.fromarray(np.clip(np.transpose(result.clear_chw, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)).save(clear_png)
        paths["clear_png"] = str(clear_png)

        log_path = out_p / "processing_log.json"
        log_payload = {
            "model_name": result.model_name,
            "device": result.device,
            "params_m": result.params_m,
            "latency_ms": result.latency_ms,
            "cloud_fraction": result.detection.cloud_fraction,
            "shadow_fraction": result.detection.shadow_fraction,
            "total_masked_fraction": result.detection.total_fraction,
            "clear_pixel_max_abs_diff": result.clear_pixel_max_diff,
            "kpis": result.kpis,
            "outputs": paths,
        }
        log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
        paths["log_json"] = str(log_path)
        return paths
