"""Unified generative backbones, Physical Parameter Network (PPN), and exact compositing.

Implements Section IV of:
"A Generative Framework for Cloud and Cloud-Shadow Removal in Satellite Imagery"
- Exact clear-pixel compositing (Eq. 5): J_out = M * J_hat + (1 - M) * I
- Coupled Physical Parameter Network (PPN) adapted to 3-band LISS-IV (per-band A_c + SAR input)
- Residual U-Net baseline with MC Dropout epistemic uncertainty
- SAR-Opt-cGAN generator & PatchGAN discriminator + masked L1 & spectral angle (SAM) losses
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters_millions(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def composite_clear_pixels(
    j_hat: torch.Tensor,
    cloudy_input: torch.Tensor,
    mask: torch.Tensor,
    hard_threshold: Optional[float] = 0.5,
) -> torch.Tensor:
    """Eq. (5): J_out = M * J_hat + (1 - M) * I.

    When `hard_threshold` is set, binary masking guarantees exact bit-for-bit
    preservation of all clear pixels (max_abs_diff == 0.0).
    """
    m = mask
    if m.ndim == 3:
        m = m.unsqueeze(1)
    if hard_threshold is not None:
        m = (m >= hard_threshold).to(dtype=cloudy_input.dtype)
    return m * j_hat + (1.0 - m) * cloudy_input


@dataclass
class PPNOutputs:
    mask_hat: torch.Tensor          # (B, 1, H, W)
    transmission_hat: torch.Tensor  # (B, 1, H, W)
    atm_light_hat: torch.Tensor     # (B, 3, 1, 1) per-band A for G, R, NIR
    cloud_comp_hat: torch.Tensor    # (B, 3, H, W)
    j_ppn: torch.Tensor             # (B, 3, H, W) inverted physical surface estimate


class PhysicalParameterNetwork(nn.Module):
    """Lightweight PPN predicting M, T, per-band A, and C from cloudy LISS-IV (+ optional SAR)."""

    def __init__(self, opt_channels: int = 3, sar_channels: int = 2, dim: int = 32) -> None:
        super().__init__()
        self.sar_channels = sar_channels
        in_ch = opt_channels + sar_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, dim),
            nn.GELU(),
        )
        # Lightweight attention refinement at downsampled tokens
        self.down = nn.Conv2d(dim, dim, kernel_size=4, stride=4)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.head_m = nn.Conv2d(dim, 1, kernel_size=1)
        self.head_t = nn.Conv2d(dim, 1, kernel_size=1)
        self.head_c = nn.Conv2d(dim, opt_channels, kernel_size=1)
        self.head_a = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, opt_channels, kernel_size=1),
        )

    def forward(self, cloudy_opt: torch.Tensor, sar: Optional[torch.Tensor] = None) -> PPNOutputs:
        b, _, h, w = cloudy_opt.shape
        if sar is None:
            sar = torch.zeros((b, self.sar_channels, h, w), device=cloudy_opt.device, dtype=cloudy_opt.dtype)
        x = torch.cat([cloudy_opt, sar], dim=1)
        feat = self.stem(x)

        tok = self.down(feat)
        th, tw = tok.shape[2], tok.shape[3]
        seq = tok.flatten(2).transpose(1, 2)
        seq = self.transformer(seq)
        ctx = seq.transpose(1, 2).reshape(b, -1, th, tw)
        ctx = F.interpolate(ctx, size=(h, w), mode="bilinear", align_corners=False)
        fused = feat + ctx

        m_hat = torch.sigmoid(self.head_m(fused))
        t_hat = torch.clamp(torch.sigmoid(self.head_t(fused)), min=0.05, max=1.0)
        a_hat = torch.sigmoid(self.head_a(fused))  # (B, 3, 1, 1) per-band
        c_hat = torch.sigmoid(self.head_c(fused))

        # Physical inversion from Eq. (3): J_PPN = clip(((I - C) - A*(1 - T)) / T, 0, 1)
        j_ppn = torch.clamp(((cloudy_opt - c_hat * m_hat) - a_hat * (1.0 - t_hat)) / t_hat, 0.0, 1.0)
        return PPNOutputs(
            mask_hat=m_hat,
            transmission_hat=t_hat,
            atm_light_hat=a_hat,
            cloud_comp_hat=c_hat,
            j_ppn=j_ppn,
        )


def ppn_regularization_loss(
    ppn_out: PPNOutputs,
    cloudy_opt: torch.Tensor,
    clear_gt: torch.Tensor,
    reg_weight: float = 0.01,
) -> torch.Tensor:
    """PPN loss: L1 + L2 reconstruction plus variance/mean regularizers (weight 0.01)."""
    l1 = F.l1_loss(ppn_out.j_ppn, clear_gt)
    l2 = F.mse_loss(ppn_out.j_ppn, clear_gt)
    # Reconstruct degraded image via coupled Eq. (3)
    coupled = ppn_out.mask_hat * (
        clear_gt * ppn_out.transmission_hat + ppn_out.atm_light_hat * (1.0 - ppn_out.transmission_hat)
    ) + ppn_out.cloud_comp_hat
    fwd_loss = F.l1_loss(coupled, cloudy_opt)
    # Variance & mean regularizers discourage trivial constant M/T solutions
    t_var_reg = torch.relu(0.05 - torch.var(ppn_out.transmission_hat))
    m_mean_reg = (torch.mean(ppn_out.mask_hat) - 0.5).pow(2)
    return l1 + l2 + 0.5 * fwd_loss + reg_weight * (t_var_reg + m_mean_reg)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout2d(dropout_p))
        self.net = nn.Sequential(*layers)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class ResidualUNet(nn.Module):
    """Unified G(I, M, S) Residual U-Net with modality dropout & MC Dropout uncertainty."""

    def __init__(
        self,
        opt_channels: int = 3,
        mask_channels: int = 1,
        aux_channels: int = 2,
        base_channels: int = 32,
        dropout_p: float = 0.15,
        modality_dropout_p: float = 0.25,
    ) -> None:
        super().__init__()
        self.aux_channels = aux_channels
        self.modality_dropout_p = modality_dropout_p
        in_ch = opt_channels + mask_channels + aux_channels

        self.enc1 = ConvBlock(in_ch, base_channels, dropout_p=0.0)
        self.enc2 = ConvBlock(base_channels, base_channels * 2, dropout_p=dropout_p)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4, dropout_p=dropout_p)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 4, dropout_p=dropout_p)

        self.dec3 = ConvBlock(base_channels * 8, base_channels * 2, dropout_p=dropout_p)
        self.dec2 = ConvBlock(base_channels * 4, base_channels, dropout_p=0.0)
        self.head = nn.Conv2d(base_channels * 2, opt_channels, kernel_size=1)

    def _prepare_inputs(
        self,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = cloudy_opt.shape
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if aux is None:
            aux = torch.zeros((b, self.aux_channels, h, w), device=cloudy_opt.device, dtype=cloudy_opt.dtype)
        elif self.training and self.modality_dropout_p > 0.0:
            keep = (torch.rand((b, 1, 1, 1), device=cloudy_opt.device) >= self.modality_dropout_p).to(aux.dtype)
            aux = aux * keep
        return torch.cat([cloudy_opt, mask, aux], dim=1)

    def forward(
        self,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        apply_compositing: bool = True,
    ) -> torch.Tensor:
        x = self._prepare_inputs(cloudy_opt, mask, aux)
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        bn = self.bottleneck(F.max_pool2d(e3, 2))

        u3 = F.interpolate(bn, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        delta = self.head(torch.cat([u1, e1], dim=1))

        j_hat = torch.clamp(cloudy_opt + delta, 0.0, 1.0)
        if apply_compositing:
            return composite_clear_pixels(j_hat, cloudy_opt, mask, hard_threshold=0.5)
        return j_hat

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        mc_passes: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run MC Dropout passes to return (composited_mean, pixel_uncertainty_std)."""
        was_training = self.training
        self.eval()
        # Enable dropout layers only for epistemic variance estimation
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

        preds = []
        for _ in range(max(1, mc_passes)):
            preds.append(self.forward(cloudy_opt, mask, aux, apply_compositing=False))
        stacked = torch.stack(preds, dim=0)  # (K, B, 3, H, W)
        mean_pred = stacked.mean(dim=0)
        std_map = stacked.std(dim=0, unbiased=False).mean(dim=1, keepdim=True)  # (B, 1, H, W)

        # Mask uncertainty to 0 on untouched clear pixels
        m_bin = (mask.unsqueeze(1) if mask.ndim == 3 else mask) >= 0.5
        std_map = std_map * m_bin.to(std_map.dtype)
        composited = composite_clear_pixels(mean_pred, cloudy_opt, mask, hard_threshold=0.5)

        if was_training:
            self.train()
        else:
            self.eval()
        return composited, std_map


class PatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator for SAR-Opt-cGAN and Physics-Guided GAN variants."""

    def __init__(self, in_channels: int = 9, base_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, 1, 4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, soft_mask: torch.Tensor, cloud_weight: float = 5.0) -> torch.Tensor:
    """Cloud-region-weighted L1 loss L_1^M from Eq. (6)."""
    if soft_mask.ndim == 3:
        soft_mask = soft_mask.unsqueeze(1)
    weights = 1.0 + (cloud_weight - 1.0) * soft_mask
    return torch.mean(weights * torch.abs(pred - target))


def spectral_angle_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Differentiable Spectral Angle Mapper loss L_SAM protecting inter-band ratios (NDVI)."""
    dot = torch.sum(pred * target, dim=1)
    norms = torch.norm(pred, dim=1) * torch.norm(target, dim=1) + 1e-6
    cos_sim = torch.clamp(dot / norms, -0.9999, 0.9999)
    angle = torch.acos(cos_sim)  # radians
    if mask is not None:
        m = mask.squeeze(1) if mask.ndim == 4 else mask
        denom = torch.clamp(m.sum(), min=1.0)
        return (angle * m).sum() / denom
    return angle.mean()
