"""Leak-free scene-level dataset loaders for ISRO LISS-IV, SEN12MS-CR, and NER synthetic benchmarks.

Enforces AGENTS.md scientific guardrails:
1. Strict scene-level partitioning (train, val, test scene IDs are provably disjoint).
2. Per-band 2nd-98th percentile normalization only (NO histogram equalization / colorization).
3. Augmentation strictly limited to flips, 90-degree rotations, and mild radiometric jitter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from liss4_cloud_removal.realtime_engine import normalize_per_band_percentile
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene


@dataclass
class SceneSplitManifest:
    seed: int
    train_scenes: List[str]
    val_scenes: List[str]
    test_scenes: List[str]

    def verify_zero_leakage(self) -> None:
        tr, va, te = set(self.train_scenes), set(self.val_scenes), set(self.test_scenes)
        if (tr & va) or (tr & te) or (va & te):
            raise AssertionError("SCENE LEAKAGE DETECTED: overlapping scene IDs across splits!")

    def save(self, path: str | Path) -> None:
        self.verify_zero_leakage()
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def create_scene_level_splits(
    scene_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> SceneSplitManifest:
    """Partition unique scene IDs into strictly disjoint train/val/test splits."""
    unique = sorted(set(scene_ids))
    if len(unique) < 3:
        raise ValueError(f"Need at least 3 distinct scenes for train/val/test split, got {len(unique)}")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(unique))
    n = len(perm)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    manifest = SceneSplitManifest(
        seed=seed,
        train_scenes=sorted(perm[:n_train]),
        val_scenes=sorted(perm[n_train : n_train + n_val]),
        test_scenes=sorted(perm[n_train + n_val :]),
    )
    manifest.verify_zero_leakage()
    return manifest


def _apply_radiometry_safe_augmentation(
    clear: np.ndarray,
    cloudy: np.ndarray,
    sar: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply paper Section III-C augmentations: flips, 90-deg rotations, mild radiometric jitter."""
    k = int(rng.integers(0, 4))
    if k > 0:
        clear = np.rot90(clear, k, axes=(1, 2)).copy()
        cloudy = np.rot90(cloudy, k, axes=(1, 2)).copy()
        sar = np.rot90(sar, k, axes=(1, 2)).copy()
        mask = np.rot90(mask, k, axes=(0, 1)).copy()
    if rng.random() < 0.5:
        clear = clear[:, :, ::-1].copy()
        cloudy = cloudy[:, :, ::-1].copy()
        sar = sar[:, :, ::-1].copy()
        mask = mask[:, ::-1].copy()
    if rng.random() < 0.5:
        clear = clear[:, ::-1, :].copy()
        cloudy = cloudy[:, ::-1, :].copy()
        sar = sar[:, ::-1, :].copy()
        mask = mask[::-1, :].copy()
    # Mild multiplicative radiometric jitter (+/- 3%) applied identically to clear & cloudy optical
    jitter = rng.uniform(0.97, 1.03, size=(3, 1, 1)).astype(np.float32)
    clear = np.clip(clear * jitter, 0.0, 1.0)
    cloudy = np.clip(cloudy * jitter, 0.0, 1.0)
    return clear, cloudy, sar, mask


class SyntheticNERSceneDataset(Dataset):
    """Scene-partitioned synthetic LISS-IV + Sentinel-1 SAR dataset with zero scene leakage."""

    def __init__(
        self,
        scene_ids: Sequence[str],
        patches_per_scene: int = 3,
        patch_size: int = 128,
        augment: bool = False,
        base_seed: int = 42,
    ) -> None:
        self.scene_ids = list(scene_ids)
        self.patches_per_scene = patches_per_scene
        self.patch_size = patch_size
        self.augment = augment
        self.base_seed = base_seed
        # Distribute coverages evenly across Low (<20%), Medium (20-50%), High (>50%)
        self._coverages = [0.15, 0.35, 0.60]

    def __len__(self) -> int:
        return len(self.scene_ids) * self.patches_per_scene

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_idx = idx // self.patches_per_scene
        patch_idx = idx % self.patches_per_scene
        scene_id = self.scene_ids[scene_idx]
        # Deterministic seed tied strictly to scene_id + patch_idx
        h_seed = abs(hash((scene_id, self.base_seed))) % 100000
        clear, sar = synthesize_liss4_sar_scene(self.patch_size, self.patch_size, seed=h_seed + patch_idx * 7)
        cov = self._coverages[patch_idx % len(self._coverages)]
        samp = synthesize_clouds_and_shadows(clear, sar, target_coverage=cov, seed=h_seed + patch_idx * 19 + 3)

        clr, cld, sr, msk = samp.clear_opt, samp.cloudy_opt, samp.sar, samp.binary_mask
        if self.augment:
            rng = np.random.default_rng(h_seed + idx * 101)
            clr, cld, sr, msk = _apply_radiometry_safe_augmentation(clr, cld, sr, msk, rng)

        return {
            "scene_id": scene_id,
            "clear_opt": torch.from_numpy(clr.astype(np.float32)),
            "cloudy_opt": torch.from_numpy(cld.astype(np.float32)),
            "sar": torch.from_numpy(sr.astype(np.float32)),
            "mask": torch.from_numpy(msk[None, ...].astype(np.float32)),
            "soft_mask": torch.from_numpy(samp.soft_mask[None, ...].astype(np.float32)),
            "coverage": float(samp.coverage),
        }


class SEN12MSCRDataset(Dataset):
    """SEN12MS-CR GeoTIFF pretraining loader mapped to LISS-IV bands (S2 B3 Green, B4 Red, B8 NIR + S1 VV/VH).

    Expected layout (standard PatrickTUM/SEN12MS-CR-TS):
        root_dir/
          s1/<ROI_ID>_s1_<patch>.tif       (2 bands: VV, VH in dB)
          s2_cloudy/<ROI_ID>_s2_cloudy_<patch>.tif (13 bands; uses 1-based [3, 4, 8] -> G, R, NIR)
          s2/<ROI_ID>_s2_<patch>.tif       (13 bands; uses 1-based [3, 4, 8] -> G, R, NIR)
    """

    def __init__(
        self,
        root_dir: str | Path,
        allowed_scene_ids: Optional[Sequence[str]] = None,
        s2_band_indices: Tuple[int, int, int] = (3, 4, 8),
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.root = Path(root_dir)
        self.s2_bands = s2_band_indices
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        s2_dir = self.root / "s2"
        s2_cloudy_dir = self.root / "s2_cloudy"
        s1_dir = self.root / "s1"
        allowed = set(allowed_scene_ids) if allowed_scene_ids is not None else None

        self.triplets: List[Tuple[str, Path, Path, Path]] = []
        if s2_dir.exists():
            for clear_p in sorted(s2_dir.rglob("*.tif")):
                # Scene/ROI identifier is prefix before `_s2_`
                stem = clear_p.stem
                scene_id = stem.split("_s2_")[0] if "_s2_" in stem else clear_p.parent.name
                if allowed is not None and scene_id not in allowed:
                    continue
                cloudy_p = s2_cloudy_dir / clear_p.relative_to(s2_dir).as_posix().replace("_s2_", "_s2_cloudy_")
                sar_p = s1_dir / clear_p.relative_to(s2_dir).as_posix().replace("_s2_", "_s1_")
                if cloudy_p.exists() and sar_p.exists():
                    self.triplets.append((scene_id, clear_p, cloudy_p, sar_p))

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_id, clear_p, cloudy_p, sar_p = self.triplets[idx]
        with rasterio.open(clear_p) as src:
            clear_raw = src.read(list(self.s2_bands)).astype(np.float32) if src.count >= max(self.s2_bands) else src.read([1, 2, 3]).astype(np.float32)
        with rasterio.open(cloudy_p) as src:
            cloudy_raw = src.read(list(self.s2_bands)).astype(np.float32) if src.count >= max(self.s2_bands) else src.read([1, 2, 3]).astype(np.float32)
        with rasterio.open(sar_p) as src:
            sar_raw = src.read([1, 2]).astype(np.float32) if src.count >= 2 else np.repeat(src.read([1]).astype(np.float32), 2, axis=0)

        clear, _, _ = normalize_per_band_percentile(clear_raw)
        cloudy, _, _ = normalize_per_band_percentile(cloudy_raw)
        sar, _, _ = normalize_per_band_percentile(sar_raw)

        # Estimate mask from radiometric cloud deviation where ground truth is paired
        diff = np.mean(np.abs(cloudy - clear), axis=0)
        mask = (diff > 0.12).astype(np.float32)

        if self.augment:
            clear, cloudy, sar, mask = _apply_radiometry_safe_augmentation(clear, cloudy, sar, mask, self.rng)

        return {
            "scene_id": scene_id,
            "clear_opt": torch.from_numpy(clear),
            "cloudy_opt": torch.from_numpy(cloudy),
            "sar": torch.from_numpy(sar),
            "mask": torch.from_numpy(mask[None, ...]),
            "soft_mask": torch.from_numpy(mask[None, ...]),
            "coverage": float(np.mean(mask)),
        }


class LISS4ScenePatchDataset(Dataset):
    """ISRO Bhoonidhi LISS-IV (5.8 m, B2/B3/B4) tiled scene dataset with synthetic cloud supervision.

    Tiles clear LISS-IV GeoTIFF scenes (+ optional co-registered Sentinel-1 SAR GeoTIFFs) into
    256x256 patches with overlap while preserving strict scene-level split boundaries.
    """

    def __init__(
        self,
        scene_entries: Sequence[Tuple[str, Path, Optional[Path]]],
        patch_size: int = 256,
        stride: int = 192,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.patch_size = patch_size
        self.augment = augment
        self.seed = seed
        self.index: List[Tuple[str, Path, Optional[Path], int, int]] = []

        for scene_id, opt_path, sar_path in scene_entries:
            with rasterio.open(opt_path) as src:
                h, w = src.height, src.width
            ys_list = list(range(0, max(1, h - patch_size + 1), stride))
            xs_list = list(range(0, max(1, w - patch_size + 1), stride))
            for ys in ys_list:
                for xs in xs_list:
                    if ys + patch_size <= h and xs + patch_size <= w:
                        self.index.append((scene_id, opt_path, sar_path, ys, xs))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_id, opt_path, sar_path, ys, xs = self.index[idx]
        win = rasterio.windows.Window(xs, ys, self.patch_size, self.patch_size)
        with rasterio.open(opt_path) as src:
            clear_raw = src.read([1, 2, 3], window=win).astype(np.float32)
        clear, _, _ = normalize_per_band_percentile(clear_raw)

        if sar_path is not None and sar_path.exists():
            with rasterio.open(sar_path) as ssrc:
                sar_raw = ssrc.read([1, 2], window=win).astype(np.float32)
            sar, _, _ = normalize_per_band_percentile(sar_raw)
        else:
            sar = np.zeros((2, self.patch_size, self.patch_size), dtype=np.float32)

        cov = [0.15, 0.35, 0.60][idx % 3]
        samp = synthesize_clouds_and_shadows(clear, sar, target_coverage=cov, seed=self.seed + idx * 17)
        clr, cld, sr, msk = samp.clear_opt, samp.cloudy_opt, samp.sar, samp.binary_mask

        if self.augment:
            rng = np.random.default_rng(self.seed + idx * 37)
            clr, cld, sr, msk = _apply_radiometry_safe_augmentation(clr, cld, sr, msk, rng)

        return {
            "scene_id": scene_id,
            "clear_opt": torch.from_numpy(clr),
            "cloudy_opt": torch.from_numpy(cld),
            "sar": torch.from_numpy(sr),
            "mask": torch.from_numpy(msk[None, ...]),
            "soft_mask": torch.from_numpy(samp.soft_mask[None, ...]),
            "coverage": float(samp.coverage),
        }
