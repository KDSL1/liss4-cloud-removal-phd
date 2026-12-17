"""Fast GPU/CPU AMP training utilities for Colab GPU quick-training and PhD experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np
import torch
import torch.nn as nn

from liss4_cloud_removal.models import ResidualUNet, masked_l1_loss, spectral_angle_loss
from liss4_cloud_removal.sota_backbones import (
    DiffCRFastModel,
    DSen2CRNet,
    GLFFusionNet,
    carl_uncertainty_loss,
)
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene


@dataclass
class TrainHistory:
    architecture: str
    device: str
    epochs: int
    losses: List[float]


def build_model(
    architecture: Literal["dsen2cr", "glf_cr", "diffcr", "unet"] = "glf_cr",
    device: str = "cpu",
) -> nn.Module:
    if architecture == "dsen2cr":
        model: nn.Module = DSen2CRNet(feature_dim=64, num_blocks=6)
    elif architecture == "glf_cr":
        model = GLFFusionNet(dim=48)
    elif architecture == "diffcr":
        model = DiffCRFastModel(dim=48)
    elif architecture == "unet":
        model = ResidualUNet(base_channels=32)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    return model.to(device)


def quick_train_synthetic_gpu(
    architecture: Literal["dsen2cr", "glf_cr", "diffcr", "unet"] = "glf_cr",
    epochs: int = 8,
    steps_per_epoch: int = 12,
    batch_size: int = 4,
    patch_size: int = 128,
    lr: float = 2e-4,
    device: Optional[str] = None,
    seed: int = 42,
) -> tuple[nn.Module, TrainHistory]:
    """Train any replicated SOTA architecture on GPU (AMP FP16) or CPU for rapid Colab demos."""
    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.startswith("cuda")

    model = build_model(architecture=architecture, device=dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    losses: List[float] = []
    model.train()

    for ep in range(epochs):
        ep_loss = 0.0
        for step in range(steps_per_epoch):
            clear_b, cloudy_b, sar_b, mask_b = [], [], [], []
            for b in range(batch_size):
                s_id = seed + ep * 1000 + step * 31 + b
                cov = 0.15 + 0.45 * ((s_id % 7) / 6.0)
                c_opt, sar = synthesize_liss4_sar_scene(patch_size, patch_size, seed=s_id)
                samp = synthesize_clouds_and_shadows(c_opt, sar, target_coverage=cov, seed=s_id + 17)
                clear_b.append(samp.clear_opt)
                cloudy_b.append(samp.cloudy_opt)
                sar_b.append(samp.sar)
                mask_b.append(samp.binary_mask[None, ...])

            gt_t = torch.from_numpy(np.stack(clear_b)).to(dev)
            in_t = torch.from_numpy(np.stack(cloudy_b)).to(dev)
            sar_t = torch.from_numpy(np.stack(sar_b)).to(dev)
            msk_t = torch.from_numpy(np.stack(mask_b)).to(dev)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if isinstance(model, DSen2CRNet):
                    pred, logvar = model.forward_with_logvar(in_t, msk_t, sar_t, apply_compositing=False)
                    loss = carl_uncertainty_loss(pred, logvar, gt_t, in_t, msk_t)
                elif isinstance(model, DiffCRFastModel):
                    loss = model.training_loss(gt_t, in_t, msk_t, sar_t)
                else:
                    pred = model(in_t, msk_t, sar_t, apply_compositing=False)
                    loss = masked_l1_loss(pred, gt_t, msk_t) + 0.15 * spectral_angle_loss(pred, gt_t, msk_t)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item())

        losses.append(ep_loss / max(steps_per_epoch, 1))

    model.eval()
    return model, TrainHistory(architecture=architecture, device=dev, epochs=epochs, losses=losses)
