"""Phase-Congruency Structure-Aware Self-Attention (SAS), Auxiliary Cross-Attention, and Eq. 6-7 Losses.

Implements the core methodological innovations of Sections II-B, IV-D, IV-E, and IV-F:
- Phase-congruency-weighted gradient covariance anisotropy map separating edges/structure from texture
- Structure-Aware Self-Attention (SAS) preserving 5.8 m LISS-IV roads, rivers, and field boundaries
- Bottleneck Auxiliary Cross-Attention fusing SAR + temporal reference + DEM with modality dropout
- PhysicsGuidedSASDiffusion (Eq. 7: noise L1 + TV + FSIM-proxy loss + transmission-guided DDIM)
- PhysicsGuidedGAN (Eq. 6: PatchGAN adversarial + masked L1 + multi-scale perceptual + SAM loss)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from liss4_cloud_removal.models import (
    PatchGANDiscriminator,
    PhysicalParameterNetwork,
    composite_clear_pixels,
    masked_l1_loss,
    spectral_angle_loss,
)
from liss4_cloud_removal.sota_backbones import TCFBlock, _SinusoidalTimeEmb


class PhaseCongruencyStructureMap(nn.Module):
    """Differentiable phase-congruency-weighted gradient covariance anisotropy extractor.

    Computes multi-orientation Sobel/Gabor-like directional gradients, weights the local
    structure tensor J = [[G_xx, G_xy], [G_xy, G_yy]] by local energy coherence, and
    returns normalized anisotropy A = (lambda_1 - lambda_2) / (lambda_1 + lambda_2 + eps) in [0, 1].
    """

    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.t()
        gauss = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
        self.register_buffer("kx", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("ky", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("kg", gauss.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return structure anisotropy map of shape (B, 1, H, W) in [0, 1]."""
        gray = x.mean(dim=1, keepdim=True)
        kx = self.kx.to(device=x.device, dtype=x.dtype)
        ky = self.ky.to(device=x.device, dtype=x.dtype)
        kg = self.kg.to(device=x.device, dtype=x.dtype)

        gx = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), kx)
        gy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), ky)

        # Multi-scale local phase-congruency proxy: ratio of coherent vector gradient sum to energy sum
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        sum_gx = F.conv2d(F.pad(gx, (1, 1, 1, 1), mode="reflect"), kg)
        sum_gy = F.conv2d(F.pad(gy, (1, 1, 1, 1), mode="reflect"), kg)
        sum_mag = F.conv2d(F.pad(mag, (1, 1, 1, 1), mode="reflect"), kg)
        pc_weight = torch.sqrt(sum_gx * sum_gx + sum_gy * sum_gy + 1e-8) / (sum_mag + 1e-4)

        # Phase-congruency-weighted gradient covariance matrix entries
        w_xx = F.conv2d(F.pad(pc_weight * gx * gx, (1, 1, 1, 1), mode="reflect"), kg)
        w_yy = F.conv2d(F.pad(pc_weight * gy * gy, (1, 1, 1, 1), mode="reflect"), kg)
        w_xy = F.conv2d(F.pad(pc_weight * gx * gy, (1, 1, 1, 1), mode="reflect"), kg)

        trace = w_xx + w_yy
        diff = w_xx - w_yy
        disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * w_xy * w_xy, min=1e-12))
        anisotropy = disc / (trace + 1e-5)
        return torch.clamp(anisotropy, 0.0, 1.0)


class StructureAwareSelfAttention(nn.Module):
    """Structure-Aware Self-Attention (SAS) modulating token attention with anisotropy map A."""

    def __init__(self, dim: int, num_heads: int = 4, pool_stride: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.pool_stride = pool_stride
        self.struct_extractor = PhaseCongruencyStructureMap()
        self.down = nn.Conv2d(dim, dim, kernel_size=pool_stride, stride=pool_stride)
        self.struct_proj = nn.Conv2d(1, dim, kernel_size=1)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, feat: torch.Tensor, ref_image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = feat.shape
        struct_map = self.struct_extractor(ref_image)  # (B, 1, H, W)
        tok = self.down(feat)
        th, tw = tok.shape[2], tok.shape[3]
        s_down = F.interpolate(struct_map, size=(th, tw), mode="bilinear", align_corners=False)
        s_bias = self.struct_proj(s_down)

        q_in = (tok + s_bias).flatten(2).transpose(1, 2)  # (B, N, C)
        k_in = tok.flatten(2).transpose(1, 2)
        q_n = self.norm1(q_in)
        attn_out, _ = self.attn(q_n, k_in, k_in, need_weights=False)
        out_seq = q_in + attn_out
        out_seq = out_seq + self.ffn(out_seq)

        out_map = out_seq.transpose(1, 2).reshape(b, c, th, tw)
        out_up = F.interpolate(out_map, size=(h, w), mode="bilinear", align_corners=False)
        return feat + out_up, struct_map


class AuxiliaryCrossAttention(nn.Module):
    """Bottleneck Cross-Attention fusing SAR + optional temporal/DEM features with modality dropout."""

    def __init__(self, dim: int, aux_channels: int = 2, num_heads: int = 4, modality_dropout_p: float = 0.25) -> None:
        super().__init__()
        self.aux_channels = aux_channels
        self.modality_dropout_p = modality_dropout_p
        self.aux_enc = nn.Sequential(
            nn.Conv2d(aux_channels, dim, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, dim), dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=4, stride=4),
        )
        self.opt_down = nn.Conv2d(dim, dim, kernel_size=4, stride=4)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, opt_feat: torch.Tensor, aux: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, c, h, w = opt_feat.shape
        if aux is None:
            return opt_feat
        if self.training and self.modality_dropout_p > 0.0:
            keep = (torch.rand((b, 1, 1, 1), device=opt_feat.device) >= self.modality_dropout_p).to(aux.dtype)
            aux = aux * keep
        q_tok = self.opt_down(opt_feat)
        th, tw = q_tok.shape[2], q_tok.shape[3]
        kv_tok = F.interpolate(self.aux_enc(aux), size=(th, tw), mode="bilinear", align_corners=False)

        q = self.norm_q(q_tok.flatten(2).transpose(1, 2))
        kv = self.norm_kv(kv_tok.flatten(2).transpose(1, 2))
        fused, _ = self.cross_attn(q, kv, kv, need_weights=False)
        fused_map = fused.transpose(1, 2).reshape(b, c, th, tw)
        fused_up = F.interpolate(fused_map, size=(h, w), mode="bilinear", align_corners=False)
        return opt_feat + self.gate * fused_up


# ---------------------------------------------------------------------------
# Eq. (7) Diffusion Auxiliary Losses: Total Variation + Differentiable FSIM-Proxy
# ---------------------------------------------------------------------------

def total_variation_loss(img: torch.Tensor) -> torch.Tensor:
    """Isotropic Total Variation regularizer TV(J_hat) from Eq. (7)."""
    dy = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).mean()
    dx = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
    return dy + dx


def fsim_proxy_loss(pred: torch.Tensor, target: torch.Tensor, extractor: PhaseCongruencyStructureMap) -> torch.Tensor:
    """Differentiable Feature Similarity (1 - FSIM) proxy combining phase-congruency & gradient similarity."""
    pc_p = extractor(pred)
    pc_t = extractor(target)
    s_pc = (2.0 * pc_p * pc_t + 0.01) / (pc_p * pc_p + pc_t * pc_t + 0.01)

    gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    gm_p = torch.sqrt(torch.mean(gx_p * gx_p, dim=1, keepdim=True) + 1e-8)
    gm_t = torch.sqrt(torch.mean(gx_t * gx_t, dim=1, keepdim=True) + 1e-8)
    s_g = (2.0 * gm_p * gm_t + 0.01) / (gm_p * gm_p + gm_t * gm_t + 0.01)
    s_g = F.interpolate(s_g, size=pc_p.shape[2:], mode="bilinear", align_corners=False)

    w = torch.maximum(pc_p, pc_t) + 1e-4
    fsim = (w * s_pc * s_g).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3))
    return torch.mean(1.0 - fsim)


def multiscale_perceptual_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Lightweight multi-scale gradient & band-triplet perceptual loss L_perc for Eq. (6) without external VGG downloads."""
    loss = F.l1_loss(pred, target)
    for scale in (2, 4):
        p_s = F.avg_pool2d(pred, kernel_size=scale, stride=scale)
        t_s = F.avg_pool2d(target, kernel_size=scale, stride=scale)
        loss = loss + 0.5 * F.l1_loss(p_s, t_s)
    # Edge/gradient consistency
    loss = loss + 0.25 * F.l1_loss(pred[:, :, 1:, :] - pred[:, :, :-1, :], target[:, :, 1:, :] - target[:, :, :-1, :])
    loss = loss + 0.25 * F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1], target[:, :, :, 1:] - target[:, :, :, :-1])
    return loss


# ---------------------------------------------------------------------------
# Flagship Models: PhysicsGuidedSASDiffusion & PhysicsGuidedGAN
# ---------------------------------------------------------------------------

class PhysicsGuidedSASDiffusion(nn.Module):
    """Flagship Paper Model: PPN + Auxiliary Cross-Attention + Structure-Aware Self-Attention + Fast DDIM."""

    def __init__(
        self,
        opt_channels: int = 3,
        aux_channels: int = 2,
        dim: int = 48,
        timesteps: int = 1000,
        use_sas: bool = True,
    ) -> None:
        super().__init__()
        self.aux_channels = aux_channels
        self.timesteps = timesteps
        self.use_sas = use_sas
        time_dim = dim * 2

        self.ppn = PhysicalParameterNetwork(opt_channels=opt_channels, sar_channels=aux_channels, dim=24)
        self.time_emb = nn.Sequential(
            _SinusoidalTimeEmb(dim),
            nn.Linear(dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.cond_enc = nn.Sequential(
            nn.Conv2d(opt_channels * 2 + 2, dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.aux_xattn = AuxiliaryCrossAttention(dim=dim, aux_channels=aux_channels, num_heads=4)
        self.sas = StructureAwareSelfAttention(dim=dim, num_heads=4, pool_stride=4)
        self.x_in = nn.Conv2d(opt_channels, dim, kernel_size=3, padding=1)
        self.tcf1 = TCFBlock(dim, time_dim)
        self.tcf2 = TCFBlock(dim, time_dim)
        self.x_out = nn.Conv2d(dim, opt_channels, kernel_size=3, padding=1)

        betas = torch.linspace(1e-4, 0.02, timesteps)
        alphas = 1.0 - betas
        self.register_buffer("alpha_bar", torch.cumprod(alphas, dim=0))

    def predict_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = mask.unsqueeze(1) if mask.ndim == 3 else mask
        ppn_out = self.ppn(cloudy_opt, aux)
        cond = self.cond_enc(torch.cat([cloudy_opt, ppn_out.j_ppn, ppn_out.transmission_hat, m], dim=1))
        cond = self.aux_xattn(cond, aux)
        if self.use_sas:
            cond, _ = self.sas(cond, ppn_out.j_ppn)

        t_e = self.time_emb(t)
        h = self.x_in(x_t)
        h = self.tcf1(h, cond, t_e)
        h = self.tcf2(h, cond, t_e)
        return self.x_out(h), ppn_out.j_ppn, ppn_out.transmission_hat

    def training_loss_eq7(
        self,
        clear_gt: torch.Tensor,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        lambda_tv: float = 0.02,
        lambda_fsim: float = 0.10,
    ) -> torch.Tensor:
        """Full Eq. (7) objective: ||eps - eps_theta||_1 + lambda_4 TV(J_hat) + lambda_5 (1 - FSIM(J_hat, J))."""
        b = clear_gt.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=clear_gt.device)
        noise = torch.randn_like(clear_gt)
        ab = self.alpha_bar[t].view(b, 1, 1, 1)
        x_t = torch.sqrt(ab) * clear_gt + torch.sqrt(1.0 - ab) * noise

        eps_hat, _, _ = self.predict_noise(x_t, t, cloudy_opt, mask, aux)
        x0_hat = torch.clamp((x_t - torch.sqrt(1.0 - ab) * eps_hat) / torch.sqrt(ab + 1e-8), 0.0, 1.0)

        l_noise = F.l1_loss(eps_hat, noise)
        l_tv = total_variation_loss(x0_hat)
        l_fsim = fsim_proxy_loss(x0_hat, clear_gt, self.sas.struct_extractor)
        return l_noise + lambda_tv * l_tv + lambda_fsim * l_fsim

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        mc_passes: int = 2,
        ddim_steps: int = 10,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        b = cloudy_opt.shape[0]
        step_indices = torch.linspace(self.timesteps - 1, 0, max(2, ddim_steps), device=cloudy_opt.device).long()
        samples = []

        for _ in range(max(1, mc_passes)):
            x = torch.randn_like(cloudy_opt)
            for i in range(len(step_indices)):
                t_val = step_indices[i]
                t_batch = torch.full((b,), int(t_val.item()), device=cloudy_opt.device, dtype=torch.long)
                eps, j_ppn, trans = self.predict_noise(x, t_batch, cloudy_opt, mask, aux)
                ab_t = self.alpha_bar[t_val]
                x0_pred = torch.clamp((x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t + 1e-8), 0.0, 1.0)
                # Transmission-guided blend from Ma & Liu [3]
                x0_pred = trans * j_ppn + (1.0 - trans) * x0_pred
                if i + 1 < len(step_indices):
                    ab_prev = self.alpha_bar[step_indices[i + 1]]
                    x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * eps
                else:
                    x = x0_pred
            samples.append(x)

        stacked = torch.stack(samples, dim=0)
        mean_pred = stacked.mean(dim=0)
        std_map = stacked.std(dim=0, unbiased=False).mean(dim=1, keepdim=True)
        m_bin = (mask.unsqueeze(1) if mask.ndim == 3 else mask) >= 0.5
        std_map = std_map * m_bin.to(std_map.dtype)
        composited = composite_clear_pixels(mean_pred, cloudy_opt, mask, hard_threshold=0.5)
        return composited, std_map


class PhysicsGuidedGAN(nn.Module):
    """Flagship GAN Variant: PPN + Auxiliary Cross-Attention + PatchGAN + Eq. (6) Generator Objective."""

    def __init__(self, opt_channels: int = 3, aux_channels: int = 2, dim: int = 48, dropout_p: float = 0.15) -> None:
        super().__init__()
        self.aux_channels = aux_channels
        self.ppn = PhysicalParameterNetwork(opt_channels=opt_channels, sar_channels=aux_channels, dim=24)
        self.enc = nn.Sequential(
            nn.Conv2d(opt_channels * 2 + 2, dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.aux_xattn = AuxiliaryCrossAttention(dim=dim, aux_channels=aux_channels, num_heads=4)
        self.drop = nn.Dropout2d(dropout_p)
        self.dec = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, opt_channels, kernel_size=3, padding=1),
        )
        self.discriminator = PatchGANDiscriminator(in_channels=opt_channels * 2 + 1 + aux_channels, base_channels=32)

    def forward(
        self,
        cloudy_opt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        apply_compositing: bool = True,
    ) -> torch.Tensor:
        m = mask.unsqueeze(1) if mask.ndim == 3 else mask
        ppn_out = self.ppn(cloudy_opt, aux)
        feat = self.enc(torch.cat([cloudy_opt, ppn_out.j_ppn, ppn_out.transmission_hat, m], dim=1))
        feat = self.aux_xattn(feat, aux)
        j_hat = torch.clamp(cloudy_opt + self.dec(self.drop(feat)), 0.0, 1.0)
        if apply_compositing:
            return composite_clear_pixels(j_hat, cloudy_opt, m, hard_threshold=0.5)
        return j_hat

    def generator_loss_eq6(
        self,
        cloudy_opt: torch.Tensor,
        clear_gt: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        lambda_l1: float = 100.0,
        lambda_perc: float = 1.0,
        lambda_sam: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Eq. (6): L_G = L_adv + lambda_1 * L_1^M + lambda_2 * L_perc + lambda_3 * L_SAM."""
        b, _, h, w = cloudy_opt.shape
        m = mask.unsqueeze(1) if mask.ndim == 3 else mask
        sar_in = aux if aux is not None else torch.zeros((b, self.aux_channels, h, w), device=cloudy_opt.device, dtype=cloudy_opt.dtype)
        pred = self.forward(cloudy_opt, m, aux, apply_compositing=False)

        d_fake = self.discriminator(torch.cat([cloudy_opt, m, sar_in, pred], dim=1))
        l_adv = F.mse_loss(d_fake, torch.ones_like(d_fake))
        l_m1 = masked_l1_loss(pred, clear_gt, m)
        l_perc = multiscale_perceptual_loss(pred, clear_gt)
        l_sam = spectral_angle_loss(pred, clear_gt, m)
        return l_adv + lambda_l1 * l_m1 + lambda_perc * l_perc + lambda_sam * l_sam, pred

    def discriminator_loss(
        self,
        cloudy_opt: torch.Tensor,
        clear_gt: torch.Tensor,
        fake_pred: torch.Tensor,
        mask: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = cloudy_opt.shape
        m = mask.unsqueeze(1) if mask.ndim == 3 else mask
        sar_in = aux if aux is not None else torch.zeros((b, self.aux_channels, h, w), device=cloudy_opt.device, dtype=cloudy_opt.dtype)
        d_real = self.discriminator(torch.cat([cloudy_opt, m, sar_in, clear_gt], dim=1))
        d_fake = self.discriminator(torch.cat([cloudy_opt, m, sar_in, fake_pred.detach()], dim=1))
        return 0.5 * (F.mse_loss(d_real, torch.ones_like(d_real)) + F.mse_loss(d_fake, torch.zeros_like(d_fake)))
