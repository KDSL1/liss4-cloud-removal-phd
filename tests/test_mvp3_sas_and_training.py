"""Automated tests for MVP-3 Phase-Congruency SAS, Cross-Attention, Eq. 6-7 training, and IEEE LaTeX integrity."""

from __future__ import annotations

from pathlib import Path

import torch

from liss4_cloud_removal.metrics import verify_clear_pixel_invariance
from liss4_cloud_removal.sas_attention import (
    AuxiliaryCrossAttention,
    PhaseCongruencyStructureMap,
    PhysicsGuidedGAN,
    PhysicsGuidedSASDiffusion,
)
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene
from liss4_cloud_removal.train_cli import train_and_evaluate


def test_phase_congruency_anisotropy_and_cross_attention() -> None:
    extractor = PhaseCongruencyStructureMap()
    flat = torch.full((1, 3, 64, 64), 0.5)
    edged = flat.clone()
    edged[:, :, :, 32:] = 0.9

    a_flat = extractor(flat)
    a_edge = extractor(edged)
    assert a_edge.shape == (1, 1, 64, 64)
    assert float(a_edge.max()) <= 1.0 and float(a_edge.min()) >= 0.0
    assert float(a_edge.mean()) > float(a_flat.mean())

    xattn = AuxiliaryCrossAttention(dim=32, aux_channels=2, num_heads=4)
    feat = torch.randn(2, 32, 64, 64)
    sar = torch.randn(2, 2, 64, 64)
    out_with_sar = xattn(feat, sar)
    out_no_sar = xattn(feat, None)
    assert out_with_sar.shape == feat.shape
    assert torch.allclose(out_no_sar, feat)


def test_flagship_sas_diffusion_and_physics_gan_losses_and_compositing() -> None:
    torch.manual_seed(42)
    clear, sar = synthesize_liss4_sar_scene(64, 64, seed=91)
    samp = synthesize_clouds_and_shadows(clear, sar, target_coverage=0.35, seed=92)

    gt_t = torch.from_numpy(samp.clear_opt).unsqueeze(0)
    cld_t = torch.from_numpy(samp.cloudy_opt).unsqueeze(0)
    sar_t = torch.from_numpy(samp.sar).unsqueeze(0)
    msk_t = torch.from_numpy(samp.binary_mask).unsqueeze(0).unsqueeze(0)

    diff = PhysicsGuidedSASDiffusion(dim=32, use_sas=True)
    loss_eq7 = diff.training_loss_eq7(gt_t, cld_t, msk_t, aux=sar_t)
    assert torch.isfinite(loss_eq7)

    pred_d, unc_d = diff.predict_with_uncertainty(cld_t, msk_t, aux=sar_t, mc_passes=2, ddim_steps=4)
    assert verify_clear_pixel_invariance(pred_d[0].numpy(), samp.cloudy_opt, samp.binary_mask) == 0.0
    assert unc_d.shape == (1, 1, 64, 64)

    gan = PhysicsGuidedGAN(dim=32)
    g_loss, fake = gan.generator_loss_eq6(cld_t, gt_t, msk_t, aux=sar_t)
    d_loss = gan.discriminator_loss(cld_t, gt_t, fake, msk_t, aux=sar_t)
    assert torch.isfinite(g_loss) and torch.isfinite(d_loss)

    pred_g = gan(cld_t, msk_t, aux=sar_t, apply_compositing=True)
    assert verify_clear_pixel_invariance(pred_g[0].detach().numpy(), samp.cloudy_opt, samp.binary_mask) == 0.0


def test_production_train_cli_end_to_end(tmp_path: Path) -> None:
    res = train_and_evaluate(
        model_name="physics_gan",
        dataset_kind="synthetic",
        out_dir=tmp_path / "gan_run",
        epochs=1,
        batch_size=2,
        patch_size=64,
        lr=2e-4,
        seed=42,
        device="cpu",
    )
    assert (tmp_path / "gan_run" / "best.pt").exists()
    assert (tmp_path / "gan_run" / "scene_split_manifest.json").exists()
    assert (tmp_path / "gan_run" / "train_manifest.json").exists()
    assert res["test_summary"]["physics_gan"]["clear_pixel_max_diff"] == 0.0


def test_ieee_latex_manuscript_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    tex = (root / "paper" / "main.tex").read_text(encoding="utf-8")
    bib = (root / "paper" / "references.bib").read_text(encoding="utf-8")
    assert "TBD" not in tex
    assert "80 percentage" not in tex
    assert "king2013modis" in bib and "zou2024diffcr" in bib
