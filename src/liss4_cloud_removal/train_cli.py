"""Production reproducible training CLI for SEN12MS-CR, ISRO Bhoonidhi LISS-IV, and synthetic NER scenes.

Features:
- Strict scene-level split verification (zero spatial leakage)
- Supports: unet, dsen2cr, glf_cr, physics_gan (Eq. 6), sas_diffusion (Eq. 7)
- Mixed precision (CUDA AMP FP16), cosine LR schedule, gradient clipping, early stopping
- Saves best.pt checkpoint, scene_split_manifest.json, and full /science train_manifest.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import typer

from liss4_cloud_removal.datasets import (
    LISS4ScenePatchDataset,
    SEN12MSCRDataset,
    SyntheticNERSceneDataset,
    create_scene_level_splits,
)
from liss4_cloud_removal.metrics import aggregate_reports, evaluate_reconstruction
from liss4_cloud_removal.models import ResidualUNet, count_parameters_millions, masked_l1_loss, spectral_angle_loss
from liss4_cloud_removal.sas_attention import PhysicsGuidedGAN, PhysicsGuidedSASDiffusion
from liss4_cloud_removal.sota_backbones import DSen2CRNet, GLFFusionNet, carl_uncertainty_loss

app = typer.Typer(help="Reproducible PhD Training CLI for LISS-IV / SEN12MS-CR Cloud Removal")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _build_loaders(
    dataset_kind: Literal["synthetic", "sen12ms", "liss4"],
    data_dir: Optional[Path],
    patch_size: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if dataset_kind == "synthetic":
        scenes = [f"NER_LISS4_SCENE_{i:02d}" for i in range(1, 10)]
        manifest = create_scene_level_splits(scenes, train_ratio=0.66, val_ratio=0.17, seed=seed)
        manifest.save(out_dir / "scene_split_manifest.json")
        tr_ds = SyntheticNERSceneDataset(manifest.train_scenes, patches_per_scene=2, patch_size=patch_size, augment=True, base_seed=seed)
        va_ds = SyntheticNERSceneDataset(manifest.val_scenes, patches_per_scene=2, patch_size=patch_size, augment=False, base_seed=seed + 1)
        te_ds = SyntheticNERSceneDataset(manifest.test_scenes, patches_per_scene=2, patch_size=patch_size, augment=False, base_seed=seed + 2)
    elif dataset_kind == "sen12ms":
        if data_dir is None or not (data_dir / "s2").exists():
            raise ValueError("Provide --data-dir pointing to a SEN12MS-CR root containing s1/, s2/, s2_cloudy/.")
        all_scenes = sorted({p.stem.split("_s2_")[0] for p in (data_dir / "s2").rglob("*.tif")})
        manifest = create_scene_level_splits(all_scenes, train_ratio=0.70, val_ratio=0.15, seed=seed)
        manifest.save(out_dir / "scene_split_manifest.json")
        tr_ds = SEN12MSCRDataset(data_dir, allowed_scene_ids=manifest.train_scenes, augment=True, seed=seed)
        va_ds = SEN12MSCRDataset(data_dir, allowed_scene_ids=manifest.val_scenes, augment=False, seed=seed + 1)
        te_ds = SEN12MSCRDataset(data_dir, allowed_scene_ids=manifest.test_scenes, augment=False, seed=seed + 2)
    elif dataset_kind == "liss4":
        if data_dir is None or not data_dir.exists():
            raise ValueError("Provide --data-dir containing LISS-IV GeoTIFF scenes (*.tif).")
        tifs = sorted(data_dir.glob("*.tif"))
        entries = [(p.stem, p, (data_dir / "sar" / p.name) if (data_dir / "sar" / p.name).exists() else None) for p in tifs]
        manifest = create_scene_level_splits([e[0] for e in entries], train_ratio=0.70, val_ratio=0.15, seed=seed)
        manifest.save(out_dir / "scene_split_manifest.json")
        tr_ds = LISS4ScenePatchDataset([e for e in entries if e[0] in manifest.train_scenes], patch_size=patch_size, augment=True, seed=seed)
        va_ds = LISS4ScenePatchDataset([e for e in entries if e[0] in manifest.val_scenes], patch_size=patch_size, augment=False, seed=seed + 1)
        te_ds = LISS4ScenePatchDataset([e for e in entries if e[0] in manifest.test_scenes], patch_size=patch_size, augment=False, seed=seed + 2)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_kind}")

    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False),
        DataLoader(va_ds, batch_size=1, shuffle=False),
        DataLoader(te_ds, batch_size=1, shuffle=False),
    )


def train_and_evaluate(
    model_name: Literal["unet", "dsen2cr", "glf_cr", "physics_gan", "sas_diffusion"] = "sas_diffusion",
    dataset_kind: Literal["synthetic", "sen12ms", "liss4"] = "synthetic",
    data_dir: Optional[Path] = None,
    out_dir: Path = Path("outputs/train_run"),
    epochs: int = 2,
    batch_size: int = 2,
    patch_size: int = 64,
    lr: float = 1e-4,
    seed: int = 42,
    patience: int = 5,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.startswith("cuda")

    tr_loader, va_loader, te_loader = _build_loaders(dataset_kind, data_dir, patch_size, batch_size, seed, out_dir)

    if model_name == "unet":
        model: torch.nn.Module = ResidualUNet(base_channels=24)
    elif model_name == "dsen2cr":
        model = DSen2CRNet(feature_dim=32, num_blocks=4)
    elif model_name == "glf_cr":
        model = GLFFusionNet(dim=32)
    elif model_name == "physics_gan":
        model = PhysicsGuidedGAN(dim=32)
    elif model_name == "sas_diffusion":
        model = PhysicsGuidedSASDiffusion(dim=32, use_sas=True)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    model = model.to(dev)

    if isinstance(model, PhysicsGuidedGAN):
        gen_params = [p for n, p in model.named_parameters() if not n.startswith("discriminator.")]
        disc_params = list(model.discriminator.parameters())
        opt_g = torch.optim.AdamW(gen_params, lr=lr, weight_decay=1e-4)
        opt_d = torch.optim.AdamW(disc_params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, epochs))
    else:
        opt_g = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        opt_d = None
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, epochs))

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_val_psnr = -1e9
    stale = 0
    history = []

    for ep in range(epochs):
        model.train()
        tr_loss_acc = 0.0
        n_steps = 0
        for batch in tr_loader:
            gt = batch["clear_opt"].to(dev)
            cld = batch["cloudy_opt"].to(dev)
            sar = batch["sar"].to(dev)
            msk = batch["mask"].to(dev)

            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if isinstance(model, PhysicsGuidedSASDiffusion):
                    loss = model.training_loss_eq7(gt, cld, msk, aux=sar)
                elif isinstance(model, PhysicsGuidedGAN):
                    loss, fake = model.generator_loss_eq6(cld, gt, msk, aux=sar)
                elif isinstance(model, DSen2CRNet):
                    pred, lv = model.forward_with_logvar(cld, msk, sar, apply_compositing=False)
                    loss = carl_uncertainty_loss(pred, lv, gt, cld, msk)
                else:
                    pred = model(cld, msk, sar, apply_compositing=False)
                    loss = masked_l1_loss(pred, gt, msk) + 0.15 * spectral_angle_loss(pred, gt, msk)

            scaler.scale(loss).backward()
            scaler.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_g)
            scaler.update()

            if isinstance(model, PhysicsGuidedGAN) and opt_d is not None:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    d_loss = model.discriminator_loss(cld, gt, fake, msk, aux=sar)
                scaler.scale(d_loss).backward()
                scaler.step(opt_d)
                scaler.update()

            tr_loss_acc += float(loss.item())
            n_steps += 1

        sched.step()

        # Validation pass (exact composited masked PSNR)
        model.eval()
        val_psnrs = []
        with torch.no_grad():
            for batch in va_loader:
                gt_np = batch["clear_opt"][0].numpy()
                cld_np = batch["cloudy_opt"][0].numpy()
                msk_np = batch["mask"][0, 0].numpy()
                cld_t = batch["cloudy_opt"].to(dev)
                sar_t = batch["sar"].to(dev)
                msk_t = batch["mask"].to(dev)
                if isinstance(model, PhysicsGuidedSASDiffusion):
                    pred_t, _ = model.predict_with_uncertainty(cld_t, msk_t, aux=sar_t, mc_passes=1, ddim_steps=4)
                else:
                    pred_t = model(cld_t, msk_t, sar_t, apply_compositing=True)
                rep = evaluate_reconstruction(model_name, gt_np, pred_t[0].cpu().numpy(), cld_np, msk_np)
                val_psnrs.append(rep.masked_psnr_db)

        mean_val_psnr = float(np.nanmean(val_psnrs)) if val_psnrs else 0.0
        history.append({"epoch": ep + 1, "train_loss": tr_loss_acc / max(1, n_steps), "val_masked_psnr_db": mean_val_psnr})

        if mean_val_psnr > best_val_psnr:
            best_val_psnr = mean_val_psnr
            stale = 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
            if stale >= patience:
                break

    # Final held-out test evaluation using best checkpoint
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev, weights_only=True))
    model.eval()
    test_reports = []
    with torch.no_grad():
        for batch in te_loader:
            gt_np = batch["clear_opt"][0].numpy()
            cld_np = batch["cloudy_opt"][0].numpy()
            msk_np = batch["mask"][0, 0].numpy()
            cld_t = batch["cloudy_opt"].to(dev)
            sar_t = batch["sar"].to(dev)
            msk_t = batch["mask"].to(dev)
            if isinstance(model, PhysicsGuidedSASDiffusion):
                pred_t, unc_t = model.predict_with_uncertainty(cld_t, msk_t, aux=sar_t, mc_passes=2, ddim_steps=6)
                unc_np = unc_t[0, 0].cpu().numpy()
            elif hasattr(model, "predict_with_uncertainty"):
                pred_t, unc_t = model.predict_with_uncertainty(cld_t, msk_t, aux=sar_t, mc_passes=2)
                unc_np = unc_t[0, 0].cpu().numpy()
            else:
                pred_t = model(cld_t, msk_t, sar_t, apply_compositing=True)
                unc_np = None
            test_reports.append(
                evaluate_reconstruction(
                    model_name,
                    gt_np,
                    pred_t[0].cpu().numpy(),
                    cld_np,
                    msk_np,
                    uncertainty=unc_np,
                    params_m=count_parameters_millions(model),
                )
            )

    manifest = {
        "mode": "SYNTHETIC_DEMO_ONLY" if dataset_kind == "synthetic" else f"REAL_{dataset_kind.upper()}",
        "model_name": model_name,
        "dataset": dataset_kind,
        "seed": seed,
        "epochs_completed": len(history),
        "device": dev,
        "git_sha": _git_sha(),
        "torch_version": torch.__version__,
        "params_m": count_parameters_millions(model),
        "best_val_masked_psnr_db": best_val_psnr,
        "history": history,
        "test_summary": aggregate_reports(test_reports),
    }
    (out_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


@app.command("train")
def train_cmd(
    model: str = typer.Option("sas_diffusion", help="unet | dsen2cr | glf_cr | physics_gan | sas_diffusion"),
    dataset: str = typer.Option("synthetic", help="synthetic | sen12ms | liss4"),
    data_dir: Optional[Path] = typer.Option(None, help="Root directory for sen12ms or liss4 GeoTIFFs."),
    out_dir: Path = typer.Option(Path("outputs/train_run"), help="Checkpoint & manifest output directory."),
    epochs: int = typer.Option(10, help="Maximum training epochs."),
    batch_size: int = typer.Option(4, help="Mini-batch size."),
    patch_size: int = typer.Option(128, help="Patch resolution (128 or 256)."),
    lr: float = typer.Option(1e-4, help="AdamW learning rate."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    res = train_and_evaluate(
        model_name=model,  # type: ignore[arg-type]
        dataset_kind=dataset,  # type: ignore[arg-type]
        data_dir=data_dir,
        out_dir=out_dir,
        epochs=epochs,
        batch_size=batch_size,
        patch_size=patch_size,
        lr=lr,
        seed=seed,
    )
    typer.echo(f"Training complete ({res['model_name']} on {res['device']}). Manifest saved to {out_dir / 'train_manifest.json'}")


if __name__ == "__main__":
    app()
