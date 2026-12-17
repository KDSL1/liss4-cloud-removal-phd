"""Publication-grade IEEE/ISPRS qualitative figures and spectral profile plots (Section VI-E)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from liss4_cloud_removal.metrics import KPIReport


def _to_hwc(chw: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(chw, (1, 2, 0)), 0.0, 1.0)


def save_qualitative_panel(
    cloudy_chw: np.ndarray,
    mask_hw: np.ndarray,
    pred_chw: np.ndarray,
    gt_chw: np.ndarray,
    uncertainty_hw: np.ndarray,
    out_path: str | Path,
    title: str = "LISS-IV Cloud & Cloud-Shadow Reconstruction",
) -> Path:
    """Save a 6-panel IEEE comparison figure: Cloudy, Mask, Output, GT, Abs Error, Uncertainty."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    abs_err = np.mean(np.abs(gt_chw - pred_chw), axis=0)

    fig, axes = plt.subplots(1, 6, figsize=(18, 3.3), dpi=300)
    axes[0].imshow(_to_hwc(cloudy_chw))
    axes[0].set_title("Cloudy Input\n(G, R, NIR)", fontsize=9)
    axes[1].imshow(mask_hw, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Cloud/Shadow Mask\n({np.mean(mask_hw >= 0.5)*100:.1f}%)", fontsize=9)
    axes[2].imshow(_to_hwc(pred_chw))
    axes[2].set_title("Reconstructed\n(Exact Composited)", fontsize=9)
    axes[3].imshow(_to_hwc(gt_chw))
    axes[3].set_title("Clear Ground Truth", fontsize=9)
    im4 = axes[4].imshow(abs_err, cmap="magma", vmin=0.0, vmax=max(0.25, float(np.percentile(abs_err, 99))))
    axes[4].set_title("Absolute Error\nMap", fontsize=9)
    fig.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)
    im5 = axes[5].imshow(uncertainty_hw, cmap="inferno")
    axes[5].set_title("Epistemic\nUncertainty", fontsize=9)
    fig.colorbar(im5, ax=axes[5], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return p


def save_spectral_profiles(
    cloudy_chw: np.ndarray,
    pred_chw: np.ndarray,
    gt_chw: np.ndarray,
    mask_hw: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Plot mean B2 (Green), B3 (Red), B4 (NIR) spectral profiles inside the masked region."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = mask_hw >= 0.5
    bands = ["B2 Green\n(520-590 nm)", "B3 Red\n(620-680 nm)", "B4 NIR\n(770-860 nm)"]
    x = np.arange(3)

    if not np.any(m):
        m = np.ones_like(m, dtype=bool)
    gt_mean = [float(np.mean(gt_chw[c][m])) for c in range(3)]
    cld_mean = [float(np.mean(cloudy_chw[c][m])) for c in range(3)]
    pr_mean = [float(np.mean(pred_chw[c][m])) for c in range(3)]

    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)
    ax.plot(x, gt_mean, "o-", linewidth=2.2, label="Clear Ground Truth", color="#1b7837")
    ax.plot(x, cld_mean, "s--", linewidth=1.8, label="Cloudy Input", color="#b2182b")
    ax.plot(x, pr_mean, "^-", linewidth=2.2, label="Reconstructed Output", color="#2166ac")
    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylabel("Normalized Reflectance")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Masked-Region LISS-IV Spectral Profile Consistency")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return p


def save_cloud_bin_scaling_chart(
    reports: Sequence[KPIReport],
    out_path: str | Path,
) -> Path:
    """Plot Masked PSNR across Low (<20%), Medium (20-50%), and High (>50%) cloud-cover bins."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(r.method for r in reports))
    bins = ["low", "medium", "high"]
    bin_labels = ["Low (<20%)", "Medium (20-50%)", "High (>50%)"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    x = np.arange(len(bins))
    width = 0.8 / max(1, len(methods))

    for i, method in enumerate(methods):
        vals = []
        for b in bins:
            sub = [r.masked_psnr_db for r in reports if r.method == method and r.cloud_bin == b]
            vals.append(float(np.nanmean(sub)) if sub else 0.0)
        ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, vals, width=width * 0.92, label=method)

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=9)
    ax.set_ylabel("Cloud-Region PSNR (dB)")
    ax.set_title("Reconstruction Fidelity Across Cloud-Cover Bins (Hypothesis H2)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return p
