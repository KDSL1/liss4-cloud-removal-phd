"""FastAPI microservice for LISS-IV cloud & cloud-shadow removal (Section IV-H)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from liss4_cloud_removal.metrics import evaluate_reconstruction
from liss4_cloud_removal.models import ResidualUNet, count_parameters_millions
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene

app = FastAPI(
    title="LISS-IV Cloud & Cloud-Shadow Removal API",
    version="0.1.0",
    description="Physics-guided, SAR-aided generative cloud removal with exact clear-pixel compositing and uncertainty.",
)

_MODEL = ResidualUNet(aux_channels=2, base_channels=16)


class SyntheticEvalRequest(BaseModel):
    tile_size: int = Field(default=128, ge=64, le=512)
    target_coverage: float = Field(default=0.35, ge=0.10, le=0.70)
    mc_passes: int = Field(default=4, ge=1, le=32)
    use_sar: bool = True
    seed: int = 42


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": "ResidualUNet-MC-Dropout",
        "params_m": count_parameters_millions(_MODEL),
        "exact_clear_pixel_compositing": True,
    }


@app.post("/demo/evaluate-synthetic")
def evaluate_synthetic(req: SyntheticEvalRequest) -> Dict[str, Any]:
    clear_opt, sar = synthesize_liss4_sar_scene(req.tile_size, req.tile_size, seed=req.seed)
    sample = synthesize_clouds_and_shadows(clear_opt, sar, target_coverage=req.target_coverage, seed=req.seed + 1)

    opt_t = torch.from_numpy(sample.cloudy_opt).unsqueeze(0)
    msk_t = torch.from_numpy(sample.binary_mask).unsqueeze(0).unsqueeze(0)
    sar_t = torch.from_numpy(sample.sar).unsqueeze(0) if req.use_sar else None

    pred_t, unc_t = _MODEL.predict_with_uncertainty(opt_t, msk_t, aux=sar_t, mc_passes=req.mc_passes)
    report = evaluate_reconstruction(
        method="ResidualUNet+SAR" if req.use_sar else "ResidualUNet-OptOnly",
        gt=sample.clear_opt,
        pred_composited=pred_t[0].numpy(),
        cloudy_input=sample.cloudy_opt,
        mask=sample.binary_mask,
        uncertainty=unc_t[0, 0].numpy(),
        params_m=count_parameters_millions(_MODEL),
    )
    return {
        "mode": "SYNTHETIC_DEMO_ONLY",
        "kpis": report.to_dict(),
    }
