"""Command-line interface for LISS-IV cloud removal KPI benchmarking and GeoTIFF inference."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch
import typer

from liss4_cloud_removal.experiments import run_comparative_and_ablation_suite
from liss4_cloud_removal.inference import infer_geotiff
from liss4_cloud_removal.metrics import (
    aggregate_reports,
    evaluate_reconstruction,
    export_latex_table2,
    export_latex_table4,
)
from liss4_cloud_removal.models import PhysicalParameterNetwork, ResidualUNet, count_parameters_millions
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene

app = typer.Typer(help="LISS-IV Physics-Guided SAR-Optical Cloud & Shadow Removal CLI")


@app.command("demo-benchmark")
def demo_benchmark(
    samples: int = typer.Option(6, help="Number of synthetic NER tiles covering Low/Med/High cloud bins."),
    tile_size: int = typer.Option(128, help="Patch size for quick CPU smoke benchmark."),
    out_dir: Path = typer.Option(Path("outputs/mvp1_demo"), help="Directory to save KPI JSON, LaTeX tables, and sample GeoTIFF."),
) -> None:
    """Run an end-to-end SYNTHETIC_DEMO_ONLY MVP-1 benchmark (untrained weights for pipeline verification)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    unet_opt = ResidualUNet(aux_channels=2, base_channels=16)
    unet_sar = ResidualUNet(aux_channels=2, base_channels=16)
    ppn = PhysicalParameterNetwork(opt_channels=3, sar_channels=2, dim=16)

    coverages = np.linspace(0.14, 0.62, num=max(3, samples))
    reports = []

    for idx, cov in enumerate(coverages):
        clear_opt, sar = synthesize_liss4_sar_scene(tile_size, tile_size, seed=100 + idx)
        sample = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=float(cov), seed=200 + idx)

        # 1. Cloudy input reference
        reports.append(
            evaluate_reconstruction(
                method="Cloudy input",
                gt=sample.clear_opt,
                pred_composited=sample.cloudy_opt,
                cloudy_input=sample.cloudy_opt,
                mask=sample.binary_mask,
                uncertainty=None,
            )
        )

        opt_t = torch.from_numpy(sample.cloudy_opt).unsqueeze(0)
        msk_t = torch.from_numpy(sample.binary_mask).unsqueeze(0).unsqueeze(0)
        sar_t = torch.from_numpy(sample.sar).unsqueeze(0)

        # 2. PPN physical estimate (composited)
        t0 = time.perf_counter()
        with torch.no_grad():
            ppn_out = ppn(opt_t, sar_t)
            j_ppn = ppn_out.j_ppn[0].numpy()
            j_ppn_comp = np.where(sample.binary_mask[None, ...] >= 0.5, j_ppn, sample.cloudy_opt)
        t_ppn = time.perf_counter() - t0
        reports.append(
            evaluate_reconstruction(
                method="PPN prior (untrained smoke)",
                gt=sample.clear_opt,
                pred_composited=j_ppn_comp,
                cloudy_input=sample.cloudy_opt,
                mask=sample.binary_mask,
                params_m=count_parameters_millions(ppn),
                time_per_tile_s=t_ppn,
            )
        )

        # 3. Residual U-Net (Optical only + MC Dropout)
        t0 = time.perf_counter()
        pred_opt, unc_opt = unet_opt.predict_with_uncertainty(opt_t, msk_t, aux=None, mc_passes=4)
        t_opt = time.perf_counter() - t0
        reports.append(
            evaluate_reconstruction(
                method="Residual U-Net (smoke)",
                gt=sample.clear_opt,
                pred_composited=pred_opt[0].numpy(),
                cloudy_input=sample.cloudy_opt,
                mask=sample.binary_mask,
                uncertainty=unc_opt[0, 0].numpy(),
                params_m=count_parameters_millions(unet_opt),
                time_per_tile_s=t_opt,
            )
        )

        # 4. Residual U-Net + SAR (+ MC Dropout)
        t0 = time.perf_counter()
        pred_sar, unc_sar = unet_sar.predict_with_uncertainty(opt_t, msk_t, aux=sar_t, mc_passes=4)
        t_sar = time.perf_counter() - t0
        reports.append(
            evaluate_reconstruction(
                method="U-Net + SAR (smoke)",
                gt=sample.clear_opt,
                pred_composited=pred_sar[0].numpy(),
                cloudy_input=sample.cloudy_opt,
                mask=sample.binary_mask,
                uncertainty=unc_sar[0, 0].numpy(),
                params_m=count_parameters_millions(unet_sar),
                time_per_tile_s=t_sar,
            )
        )

        # Export one full GeoTIFF round-trip artifact on the first sample
        if idx == 0:
            transform = from_origin(91.70, 26.15, 5.8, 5.8)  # NER Guwahati/Assam UTM-like grid
            in_opt_tif = out_dir / "sample_cloudy_liss4.tif"
            in_msk_tif = out_dir / "sample_cloud_mask.tif"
            in_sar_tif = out_dir / "sample_sentinel1_sar.tif"
            base_prof = {
                "driver": "GTiff",
                "height": tile_size,
                "width": tile_size,
                "crs": "EPSG:32646",
                "transform": transform,
                "dtype": "float32",
                "nodata": -9999.0,
            }
            with rasterio.open(in_opt_tif, "w", count=3, **base_prof) as dst:
                dst.write(sample.cloudy_opt)
                dst.set_band_description(1, "B2_Green")
                dst.set_band_description(2, "B3_Red")
                dst.set_band_description(3, "B4_NIR")
            with rasterio.open(in_msk_tif, "w", count=1, **base_prof) as dst:
                dst.write(sample.binary_mask[None, ...])
            with rasterio.open(in_sar_tif, "w", count=2, **base_prof) as dst:
                dst.write(sample.sar)

            infer_geotiff(
                model=unet_sar,
                opt_tif_path=in_opt_tif,
                mask_tif_path=in_msk_tif,
                sar_tif_path=in_sar_tif,
                out_dir=out_dir / "geotiff_out",
                tile_size=min(128, tile_size),
                stride=min(96, tile_size),
                mc_passes=4,
            )

    summary = aggregate_reports(reports)
    payload = {
        "mode": "SYNTHETIC_DEMO_ONLY_UNTRAINED_PIPELINE_VERIFICATION",
        "samples": samples,
        "summary_by_method": summary,
        "per_sample_reports": [r.to_dict() for r in reports],
    }
    (out_dir / "kpi_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "table2_cloud_metrics.tex").write_text(
        export_latex_table2(summary, caption_suffix=" [SYNTHETIC DEMO ONLY]"), encoding="utf-8"
    )
    (out_dir / "table4_cloud_bins.tex").write_text(
        export_latex_table4(reports, caption_suffix=" [SYNTHETIC DEMO ONLY]"), encoding="utf-8"
    )
    typer.echo(f"Saved KPI summary, LaTeX tables, and GeoTIFF outputs to {out_dir}")


@app.command("infer-geotiff")
def infer_geotiff_cmd(
    opt_tif: Path = typer.Argument(..., help="Input cloudy 3-band LISS-IV GeoTIFF."),
    mask_tif: Path = typer.Argument(..., help="Input binary/soft cloud+shadow mask GeoTIFF."),
    out_dir: Path = typer.Option(Path("outputs/infer"), help="Output directory."),
    sar_tif: Optional[Path] = typer.Option(None, help="Optional co-registered 2-band Sentinel-1 SAR GeoTIFF."),
    tile_size: int = typer.Option(256, help="Sliding-window tile size."),
    stride: int = typer.Option(192, help="Sliding-window stride."),
    mc_passes: int = typer.Option(8, help="MC Dropout passes for confidence estimation."),
) -> None:
    """Run sliding-window GeoTIFF cloud removal preserving CRS, affine transform, and clear pixels."""
    model = ResidualUNet(aux_channels=2, base_channels=32)
    log = infer_geotiff(
        model=model,
        opt_tif_path=opt_tif,
        mask_tif_path=mask_tif,
        out_dir=out_dir,
        sar_tif_path=sar_tif,
        tile_size=tile_size,
        stride=stride,
        mc_passes=mc_passes,
    )
    typer.echo(json.dumps(log, indent=2))


@app.command("run-phd-suite")
def run_phd_suite_cmd(
    out_dir: Path = typer.Option(Path("outputs/phd_suite"), help="Output directory for Tables II-V, figures, and Claim-Evidence audit."),
    patch_size: int = typer.Option(128, help="Patch size (128 for CPU smoke, 256 for GPU)."),
) -> None:
    """Run full /science multi-seed Tables II-V benchmark, ablations, figures, and Claim-Evidence audit."""
    audit = run_comparative_and_ablation_suite(out_dir=out_dir, patch_size=patch_size)
    typer.echo(f"Exported Tables II-V, 300 DPI figures, and Claim-Evidence audit to {out_dir}")
    typer.echo(f"Wilcoxon test (Instant Physics vs Cloudy PSNR): p={audit['wilcoxon_instant_vs_cloudy_psnr']['p_value']:.3e}")


if __name__ == "__main__":
    app()
