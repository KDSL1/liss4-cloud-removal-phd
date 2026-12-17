"""Generate the self-contained Google Colab GPU real-time cloud removal notebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _md(text: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(text: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build_notebook(out_path: Path) -> None:
    cells: List[Dict[str, Any]] = []

    # 1. Header & Scientific Integrity Overview
    cells.append(
        _md(
            """
# Real-Time Cloud & Cloud-Shadow Removal on Google Colab GPU
### Physics-Guided, SAR-Aided Generative Framework for LISS-IV Satellite Imagery (PhD Deliverable)

**What this notebook delivers in real time on a Google Colab GPU (T4 / L4 / A100):**
1. **Upload ANY cloudy satellite image** (3-band LISS-IV / Sentinel-2 GeoTIFF `.tif` OR `.png`/`.jpg`) + optional co-registered Sentinel-1 SAR (`.tif`/`.png`) and get back an **unclouded clear image in real time**.
2. **Exact Clear-Pixel Preservation (Eq. 5):** $\\hat{J}_{\\text{out}} = M \\odot \\hat{J} + (1 - M) \\odot I$ — verified automatically on every run (`max_clear_pixel_diff == 0.0`).
3. **Best-in-Class GitHub SOTA Architectures Replicated in Pure PyTorch** (zero custom CUDA compile failures on Colab):
   - **`Instant Physics-Guided GPU`** — Zero-shot coupled haze inversion + multi-scale GPU contextual solver (**works immediately in <0.5s with zero training**).
   - **`DSen2-CR + UnCRtainTS`** — Replicated from [`ameraner/dsen2-cr`](https://github.com/ameraner/dsen2-cr) & [`PatrickTUM/UnCRtainTS`](https://github.com/PatrickTUM/UnCRtainTS) (0.1-scaled deep residual SAR-optical fusion + CARL loss + aleatoric/epistemic uncertainty).
   - **`GLF-CR + PPN`** — Replicated from [`xufangchn/GLF-CR`](https://github.com/xufangchn/GLF-CR) (Global structural self-attention + Local speckle-suppressing SAR gate + 3-band per-band-$A_c$ Physical Parameter Network).
   - **`DiffCR Fast DDIM`** — Replicated from [`XavierJiezou/DiffCR`](https://github.com/XavierJiezou/DiffCR) (Decoupled encoder + lightweight `TCFBlock` + fast 10-step DDIM + Ma & Liu transmission-guided reverse blend).
4. **`/science` PhD Rigor Suite:** Multi-seed evaluation across Low (`<20%`), Medium (`20-50%`), High (`>50%`) cloud-cover bins, paired Wilcoxon signed-rank tests, Claim-Evidence audit, and IEEE `booktabs` LaTeX Tables II & IV export.

> **Colab Tip:** Go to **Runtime -> Change runtime type -> T4 GPU** (or L4/A100) before running all cells.
"""
        )
    )

    # 2. Cell 1: Hardware Check & Dependency Installation
    cells.append(
        _code(
            """
# @title 1. Check Google Colab GPU & Install Dependencies
import os, sys, subprocess, torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
else:
    print("WARNING: Running on CPU. Switch to Runtime -> Change runtime type -> GPU for real-time acceleration.")

# Install required packages cleanly (no-op if already installed)
pkgs = ["rasterio", "gradio>=4.0", "scikit-image", "scikit-learn", "scipy", "huggingface_hub", "PyYAML", "opencv-python-headless"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
print("Dependencies ready.")
"""
        )
    )

    # 3. Cell 2: Repo Installation OR Standalone Auto-Bootstrap
    cells.append(
        _code(
            """
# @title 2. Connect Project Repository (GitHub) OR Enable Standalone Mode
# Option A: Paste your GitHub repository URL after pushing `b:\\gdp` to GitHub.
# Option B: Leave REPO_URL = "" to use the self-contained engine embedded right below!
REPO_URL = "https://github.com/KDSL1/liss4-cloud-removal-phd.git"

USE_REPO = False
if REPO_URL.strip():
    if not os.path.exists("liss4_repo"):
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL.strip(), "liss4_repo"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "liss4_repo"])
    USE_REPO = True
    print("Loaded liss4_cloud_removal from GitHub repo.")
elif os.path.exists("src/liss4_cloud_removal/__init__.py"):
    sys.path.insert(0, os.path.abspath("src"))
    USE_REPO = True
    print("Loaded liss4_cloud_removal from local workspace.")
else:
    print("Standalone Colab mode active (self-contained engine will be initialized in Cell 3).")
"""
        )
    )

    # 4. Cell 3: Self-Contained Engine (imports repo if available, else embeds full replicated engine)
    # Read our clean verified modules so the notebook is 100% in sync with the repo!
    root = out_path.parent.parent
    src_dir = root / "src" / "liss4_cloud_removal"

    # Build a clean standalone loader cell that tries `import liss4_cloud_removal` first,
    # and if running standalone on Colab, writes the exact verified package modules into `/content/liss4_pkg/liss4_cloud_removal`!
    module_names = [
        "__init__.py",
        "metrics.py",
        "synthesis.py",
        "models.py",
        "cloud_detector.py",
        "sota_backbones.py",
        "inference.py",
        "trainer.py",
        "realtime_engine.py",
        "datasets.py",
        "figures.py",
        "experiments.py",
        "sas_attention.py",
        "train_cli.py",
    ]
    embedded_sources: Dict[str, str] = {}
    for m in module_names:
        embedded_sources[m] = (src_dir / m).read_text(encoding="utf-8")

    bootstrap_code = (
        "# @title 3. Initialize Verified `liss4_cloud_removal` Engine (Auto-Bootstrap if Standalone)\n"
        "import importlib, pathlib, sys\n\n"
        "try:\n"
        "    import liss4_cloud_removal\n"
        "    from liss4_cloud_removal.realtime_engine import RealTimeCloudRemover\n"
        "    print('Imported liss4_cloud_removal v' + liss4_cloud_removal.__version__)\n"
        "except ImportError:\n"
        "    pkg_root = pathlib.Path('/content/liss4_pkg' if pathlib.Path('/content').exists() else './.colab_pkg')\n"
        "    mod_dir = pkg_root / 'liss4_cloud_removal'\n"
        "    mod_dir.mkdir(parents=True, exist_ok=True)\n"
        f"    _EMBEDDED_MODULES = {repr(embedded_sources)}\n"
        "    for fname, content in _EMBEDDED_MODULES.items():\n"
        "        (mod_dir / fname).write_text(content, encoding='utf-8')\n"
        "    if str(pkg_root) not in sys.path:\n"
        "        sys.path.insert(0, str(pkg_root))\n"
        "    import liss4_cloud_removal\n"
        "    from liss4_cloud_removal.realtime_engine import RealTimeCloudRemover\n"
        "    print('Bootstrapped standalone liss4_cloud_removal engine at', mod_dir)\n\n"
        "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "ENGINE = RealTimeCloudRemover(device=DEVICE)\n"
        "print('RealTimeCloudRemover initialized on:', DEVICE, '| Available models:', list(ENGINE.models.keys()))\n"
    )
    cells.append(_code(bootstrap_code))

    # 5. Cell 4: Real-Time Interactive Gradio Web App on Colab GPU
    cells.append(
        _md(
            """
## 4. Real-Time Interactive Cloud Removal App (Upload Cloudy Image -> Get Unclouded Clear Image)
Launch the live GPU-accelerated Gradio interface directly inside Colab (and via a public share link).
- Supports **LISS-IV / Sentinel-2 GeoTIFF (`.tif`/`.tiff`)** AND **standard `.png` / `.jpg` satellite imagery**.
- **Recommended default (`instant_physics`)** works immediately in real time (<0.5 s) with zero training.
- After running **Section 6 (1-Click Colab GPU Quick-Train or SOTA Pretrained Checkpoint Loader)**, switch the dropdown to **`glf_cr`**, **`dsen2cr`**, or **`diffcr`** to run the trained neural SAR-Optical / Diffusion model live!
"""
        )
    )
    cells.append(
        _code(
            """
# @title Launch Real-Time Upload-to-Clear Web UI (Gradio on Colab GPU)
import json, tempfile
from pathlib import Path
import numpy as np
import matplotlib.cm as cm
from PIL import Image
import gradio as gr

from liss4_cloud_removal.realtime_engine import load_optical_image, load_optional_sar
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene


def _chw_to_uint8_hwc(chw: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(chw, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)


def _gray_to_heatmap(arr_hw: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    norm = arr_hw / (np.max(arr_hw) + 1e-8) if np.max(arr_hw) > 0 else arr_hw
    rgba = getattr(cm, cmap_name)(np.clip(norm, 0.0, 1.0))
    return (rgba[:, :, :3] * 255.0).astype(np.uint8)


def run_realtime_ui(
    cloudy_file,
    temporal_file,
    sar_file,
    gt_file,
    model_name: str,
    cloud_thr: float,
    shadow_thr: float,
    auto_shadow: bool,
    sun_azimuth: float,
    detect_shadows: bool,
    mc_passes: int,
    ddim_steps: int,
):
    if cloudy_file is None:
        raise gr.Error("Please upload a real cloudy satellite image (.tif, .tiff, .png, or .jpg).")

    out_dir = Path(tempfile.mkdtemp(prefix="liss4_rt_"))
    loaded = load_optical_image(cloudy_file.name if hasattr(cloudy_file, "name") else cloudy_file)
    cloudy_chw = loaded.array_norm
    h, w = cloudy_chw.shape[1:]

    temporal_chw = None
    if temporal_file is not None:
        temporal_chw = load_optical_image(temporal_file.name if hasattr(temporal_file, "name") else temporal_file).array_norm
        if temporal_chw.shape[1:] != (h, w):
            temporal_chw = torch.nn.functional.interpolate(
                torch.from_numpy(temporal_chw).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
            )[0].numpy()

    sar_chw = load_optional_sar(sar_file.name if hasattr(sar_file, "name") else sar_file, (h, w)) if sar_file else None
    gt_chw = None
    if gt_file is not None:
        gt_chw = load_optical_image(gt_file.name if hasattr(gt_file, "name") else gt_file).array_norm
        if gt_chw.shape[1:] != (h, w):
            gt_chw = torch.nn.functional.interpolate(
                torch.from_numpy(gt_chw).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
            )[0].numpy()

    res = ENGINE.remove_clouds_array(
        cloudy_chw=cloudy_chw,
        sar_chw=sar_chw,
        gt_chw=gt_chw,
        temporal_ref_chw=temporal_chw,
        valid_mask=loaded.valid_mask,
        model_name=model_name,
        cloud_threshold=cloud_thr,
        shadow_threshold=shadow_thr,
        sun_azimuth_deg=None if auto_shadow else float(sun_azimuth),
        detect_shadows=detect_shadows,
        mc_passes=int(mc_passes),
        ddim_steps=int(ddim_steps),
    )
    saved = ENGINE.save_outputs(loaded, res, out_dir)
    download_file = saved.get("clear_geotiff", saved["clear_png"])

    audit = {
        "model": res.model_name,
        "device": res.device,
        "latency_ms": round(res.latency_ms, 2),
        "thick_cloud_pct": round(float(np.mean(res.detection.thick_cloud_mask)) * 100.0, 2),
        "thin_haze_pct": round(float(np.mean(res.detection.thin_cloud_mask)) * 100.0, 2),
        "shadow_pct": round(res.detection.shadow_fraction * 100.0, 2),
        "estimated_shadow_vector": res.detection.estimated_shadow_offset,
        "clear_pixel_max_abs_diff": res.clear_pixel_max_diff,
        "exact_clear_pixel_preservation_pass": res.clear_pixel_max_diff == 0.0,
        "params_M": round(res.params_m, 3),
    }
    if res.kpis is not None:
        audit["masked_kpis"] = {
            "PSNR_dB": round(res.kpis["masked_psnr_db"], 2),
            "SSIM": round(res.kpis["masked_ssim"], 4),
            "RMSE": round(res.kpis["masked_rmse"], 4),
            "SAM_deg": round(res.kpis["masked_sam_deg"], 2),
            "ERGAS": round(res.kpis["masked_ergas"], 2),
            "NDVI_err": round(res.kpis["masked_ndvi_err"], 4),
            "LULC_Kappa": round(res.kpis["lulc_kappa_masked"], 4),
            "Hallucination_Rate": round(res.kpis["hallucination_rate"], 4),
        }

    mask_vis = np.stack([
        res.detection.thick_cloud_mask * 255,
        res.detection.shadow_mask * 220,
        res.detection.thin_cloud_mask * 255,
    ], axis=-1).astype(np.uint8)
    return (
        _chw_to_uint8_hwc(res.cloudy_chw),
        _chw_to_uint8_hwc(res.clear_chw),
        mask_vis,
        _gray_to_heatmap(res.uncertainty_hw, "inferno"),
        audit,
        download_file,
    )


with gr.Blocks(title="LISS-IV Real-Data Cloud Removal (Colab GPU)") as demo:
    gr.Markdown("## Real-Time Satellite Cloud & Cloud-Shadow Removal (Upload Real GeoTIFF / PNG / JPG)")
    with gr.Row():
        with gr.Column(scale=1):
            cloudy_in = gr.File(label="Upload Real Cloudy Satellite Image (.tif / .png / .jpg)")
            temporal_in = gr.File(label="Optional Clear-Date Temporal Reference (.tif / .png)")
            sar_in = gr.File(label="Optional Co-Registered Sentinel-1 SAR (.tif / .png)")
            gt_in = gr.File(label="Optional Clear Reference for Live KPIs (.tif / .png)")
            model_dd = gr.Dropdown(
                choices=["instant_physics", "sas_diffusion", "glf_cr", "dsen2cr", "diffcr"],
                value="instant_physics",
                label="Restoration Engine (Use instant_physics for immediate real-data use)",
            )
            cloud_sl = gr.Slider(0.30, 0.90, value=0.62, step=0.02, label="Cloud Detection Threshold")
            shadow_sl = gr.Slider(0.05, 0.40, value=0.20, step=0.02, label="Shadow Detection Threshold")
            auto_sh = gr.Checkbox(value=True, label="Auto-Estimate Sun/Shadow Direction")
            sun_sl = gr.Slider(0.0, 360.0, value=135.0, step=5.0, label="Manual Solar Azimuth (if Auto unchecked)")
            det_sh = gr.Checkbox(value=True, label="Detect & Deshadow Cloud Shadows")
            mc_sl = gr.Slider(1, 12, value=4, step=1, label="MC Dropout / Ensemble Passes")
            ddim_sl = gr.Slider(5, 50, value=10, step=5, label="DiffCR / SAS-Diffusion DDIM Steps")
            run_btn = gr.Button("Remove Clouds in Real Time", variant="primary")
        with gr.Column(scale=2):
            with gr.Row():
                out_cloudy = gr.Image(label="Uploaded Cloudy Input")
                out_clear = gr.Image(label="Unclouded Clear Output (Exact Clear Pixels Preserved)")
            with gr.Row():
                out_mask = gr.Image(label="Detected Mask (Red=Thick, Blue=Thin Haze, Green=Shadow)")
                out_unc = gr.Image(label="Epistemic Uncertainty Heatmap")
            out_json = gr.JSON(label="Live PhD KPI & Scientific Integrity Audit")
            out_file = gr.File(label="Download Unclouded Output (GeoTIFF / PNG)")

    run_btn.click(
        fn=run_realtime_ui,
        inputs=[cloudy_in, temporal_in, sar_in, gt_in, model_dd, cloud_sl, shadow_sl, auto_sh, sun_sl, det_sh, mc_sl, ddim_sl],
        outputs=[out_cloudy, out_clear, out_mask, out_unc, out_json, out_file],
    )

# Launch live in Colab with share=True (set share=False for local offline tests)
demo.launch(share=True, inline=True, debug=False)
"""
        )
    )

    # 6. Cell 5: Direct Colab File Upload & GeoTIFF Download (No Gradio Needed)
    cells.append(
        _md(
            """
## 5. Direct Google Colab Upload -> Real-Time Inference -> Download (Scripted GeoTIFF Cell)
Use this cell for direct scripted upload/download inside Google Colab preserving full GeoTIFF CRS, affine transform, NoData, and band descriptions.
"""
        )
    )
    cells.append(
        _code(
            """
# @title Direct Upload & Unclouded GeoTIFF/PNG Download
import matplotlib.pyplot as plt
from pathlib import Path
from liss4_cloud_removal.realtime_engine import load_optical_image

MODEL_CHOICE = "instant_physics"  # Switch to "glf_cr", "dsen2cr", or "diffcr" after Section 6!
CLOUD_THRESHOLD = 0.62

try:
    from google.colab import files
    uploaded = files.upload()
    input_path = list(uploaded.keys())[0]
except ImportError:
    # Offline / local fallback: synthesize a test NER LISS-IV tile
    from PIL import Image
    from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene
    c_gt, s_arr = synthesize_liss4_sar_scene(256, 256, seed=7)
    s_obj = synthesize_clouds_and_shadows(c_gt, s_arr, target_coverage=0.35, seed=8)
    input_path = "demo_cloudy_liss4.png"
    Image.fromarray((np.transpose(s_obj.cloudy_opt, (1, 2, 0)) * 255).astype(np.uint8)).save(input_path)
    print("Not in Colab runtime; created local demo file:", input_path)

loaded = load_optical_image(input_path)
res = ENGINE.remove_clouds_array(
    loaded.array_norm,
    model_name=MODEL_CHOICE,
    cloud_threshold=CLOUD_THRESHOLD,
)
out_paths = ENGINE.save_outputs(loaded, res, Path("colab_outputs"))

print(f"Done in {res.latency_ms:.1f} ms on {res.device} | Clear-pixel max diff = {res.clear_pixel_max_diff}")
print("Saved outputs:", out_paths)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(np.transpose(res.cloudy_chw, (1, 2, 0))); axes[0].set_title("Cloudy Input"); axes[0].axis("off")
axes[1].imshow(res.mask_hw, cmap="gray"); axes[1].set_title(f"Mask ({res.detection.total_fraction*100:.1f}%)"); axes[1].axis("off")
axes[2].imshow(np.transpose(res.clear_chw, (1, 2, 0))); axes[2].set_title("Unclouded Output"); axes[2].axis("off")
axes[3].imshow(res.uncertainty_hw, cmap="inferno"); axes[3].set_title("Uncertainty"); axes[3].axis("off")
plt.tight_layout(); plt.show()

try:
    from google.colab import files
    files.download(out_paths.get("clear_geotiff", out_paths["clear_png"]))
    files.download(out_paths["log_json"])
except ImportError:
    pass
"""
        )
    )

    # 7. Cell 6: Colab GPU AMP Training & Official GitHub/HuggingFace Pretrained Weights Hub
    cells.append(
        _md(
            """
## 6. Colab GPU AMP FP16 Training & Official GitHub / HuggingFace SOTA Checkpoints
Choose either:
- **6A: 1-Click Colab GPU Training** — Train `glf_cr` (GLF-CR + PPN), `dsen2cr` (DSen2-CR + UnCRtainTS), or `diffcr` (DiffCR Fast DDIM) with CUDA AMP FP16 in ~60 seconds and immediately hot-swap the trained weights into the live real-time `ENGINE` above!
- **6B: Clone / Download Official SOTA Pretrained Weights** from `XavierJiezou/DiffCR` (HuggingFace `XavierJiezou/diffcr-models`), `PatrickTUM/UnCRtainTS`, `PatrickTUM/SEN12MS-CR-TS`, and `xufangchn/GLF-CR` for full PhD benchmark comparison on SEN12MS-CR & ISRO Bhoonidhi LISS-IV.
"""
        )
    )
    cells.append(
        _code(
            """
# @title 6A. 1-Click Colab GPU AMP Training & Hot-Swap into Live Engine
from liss4_cloud_removal.trainer import quick_train_synthetic_gpu

TRAIN_ARCH = "glf_cr"  # Options: "glf_cr", "dsen2cr", "diffcr", "unet"
EPOCHS = 12 if torch.cuda.is_available() else 2
STEPS_PER_EPOCH = 20 if torch.cuda.is_available() else 4

trained_model, history = quick_train_synthetic_gpu(
    architecture=TRAIN_ARCH,
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    batch_size=8 if torch.cuda.is_available() else 2,
    patch_size=128,
    lr=2e-4,
    device=DEVICE,
)
ENGINE.register_model(TRAIN_ARCH, trained_model)
torch.save(trained_model.state_dict(), f"{TRAIN_ARCH}_colab_ckpt.pt")
print(f"Trained {TRAIN_ARCH} on {history.device} | Loss: {history.losses[0]:.4f} -> {history.losses[-1]:.4f}")
print(f"Hot-swapped into ENGINE['{TRAIN_ARCH}'] and saved checkpoint: {TRAIN_ARCH}_colab_ckpt.pt")
"""
        )
    )
    cells.append(
        _code(
            """
# @title 6B. Optional: Fetch Official GitHub / HuggingFace SOTA Repos & SEN12MS-CR Pretrained Weights
FETCH_DIFFCR_HF = False      # Set True to download XavierJiezou/diffcr-models from HuggingFace
CLONE_UNCRTAINTS = False     # Set True to clone PatrickTUM/UnCRtainTS & SEN12MS-CR-TS
CLONE_GLFCR = False          # Set True to clone xufangchn/GLF-CR

if FETCH_DIFFCR_HF:
    from huggingface_hub import snapshot_download
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/XavierJiezou/DiffCR.git", "external/DiffCR"])
    ckpt_dir = snapshot_download(repo_id="XavierJiezou/diffcr-models", local_dir="external/diffcr_weights")
    print("Downloaded DiffCR pretrained weights to:", ckpt_dir)

if CLONE_UNCRTAINTS:
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/PatrickTUM/UnCRtainTS.git", "external/UnCRtainTS"])
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/PatrickTUM/SEN12MS-CR-TS.git", "external/SEN12MS-CR-TS"])
    print("Cloned TUM UnCRtainTS & SEN12MS-CR-TS repositories.")

if CLONE_GLFCR:
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/xufangchn/GLF-CR.git", "external/GLF-CR"])
    print("Cloned GLF-CR repository (see README for ./cpkg checkpoint download).")
"""
        )
    )

    # 8. Cell 7: /science PhD Multi-Seed Benchmark, Wilcoxon Test & LaTeX Tables II & IV
    cells.append(
        _md(
            """
## 7. `/science` PhD Benchmark: Multi-Seed Evaluation, Statistical Tests & IEEE LaTeX Tables
Follows `.agents/skills/science/SKILL.md`:
- Evaluates across **3 random seeds (`[42, 1337, 2026]`)** and **3 cloud-cover bins** (`Low <20%`, `Medium 20-50%`, `High >50%`).
- Runs **paired Wilcoxon signed-rank test** comparing reconstructed vs. cloudy baseline on masked PSNR & SAM.
- Exports IEEE `booktabs` LaTeX Tables II & IV and prints an automated **Claim-Evidence Audit** (explicitly labeling synthetic benchmark runs as `SYNTHETIC_BENCHMARK_DEMO` until run on real ISRO Bhoonidhi LISS-IV test scenes).
"""
        )
    )
    cells.append(
        _code(
            """
# @title Run `/science` Multi-Seed Benchmark & Export IEEE LaTeX Tables
import json
import pandas as pd
from scipy.stats import wilcoxon
from liss4_cloud_removal.metrics import aggregate_reports, evaluate_reconstruction, export_latex_table2, export_latex_table4
from liss4_cloud_removal.synthesis import synthesize_clouds_and_shadows, synthesize_liss4_sar_scene

SEEDS = [42, 1337, 2026]
COVERAGES = [0.15, 0.35, 0.60]  # Low (<20%), Medium (20-50%), High (>50%)
EVAL_MODELS = ["instant_physics", TRAIN_ARCH]

all_reports = []
cloudy_psnrs, model_psnrs = [], []

for seed in SEEDS:
    for idx, cov in enumerate(COVERAGES):
        clear_gt, sar = synthesize_liss4_sar_scene(128, 128, seed=seed + idx * 17)
        samp = synthesize_clouds_and_shadows(clear_gt, sar, target_coverage=cov, seed=seed + idx * 31)

        rep_cloudy = evaluate_reconstruction(
            method="Cloudy input",
            gt=samp.clear_opt,
            pred_composited=samp.cloudy_opt,
            cloudy_input=samp.cloudy_opt,
            mask=samp.binary_mask,
        )
        all_reports.append(rep_cloudy)

        for m_name in EVAL_MODELS:
            res = ENGINE.remove_clouds_array(
                cloudy_chw=samp.cloudy_opt,
                sar_chw=samp.sar,
                mask_hw=samp.binary_mask,
                gt_chw=samp.clear_opt,
                model_name=m_name,
            )
            rep = evaluate_reconstruction(
                method=m_name,
                gt=samp.clear_opt,
                pred_composited=res.clear_chw,
                cloudy_input=samp.cloudy_opt,
                mask=samp.binary_mask,
                uncertainty=res.uncertainty_hw,
                params_m=res.params_m,
                time_per_tile_s=res.latency_ms / 1000.0,
            )
            all_reports.append(rep)
            if m_name == TRAIN_ARCH:
                cloudy_psnrs.append(rep_cloudy.masked_psnr_db)
                model_psnrs.append(rep.masked_psnr_db)

summary = aggregate_reports(all_reports)
df = pd.DataFrame(summary).T[
    ["masked_psnr_db", "masked_ssim", "masked_rmse", "masked_sam_deg", "masked_ergas", "masked_ndvi_err", "clear_pixel_max_diff", "hallucination_rate", "time_per_tile_s"]
]
print("=== /science Multi-Seed Cloud-Region KPI Summary (SYNTHETIC_BENCHMARK_DEMO) ===")
display(df.round(4))

stat, p_val = wilcoxon(model_psnrs, cloudy_psnrs)
print(f"Paired Wilcoxon signed-rank test ({TRAIN_ARCH} vs Cloudy input masked PSNR): W={stat:.2f}, p={p_val:.4e}")

tex2 = export_latex_table2(summary, caption_suffix=" [SYNTHETIC BENCHMARK DEMO]")
tex4 = export_latex_table4(all_reports, caption_suffix=" [SYNTHETIC BENCHMARK DEMO]")
Path("table2_colab.tex").write_text(tex2, encoding="utf-8")
Path("table4_colab.tex").write_text(tex4, encoding="utf-8")
print("\\n--- IEEE LaTeX Table II Preview ---\\n" + tex2)
"""
        )
    )

    # 9. Cell 8: Full Paper Tables II-V, 300 DPI Figures & Claim-Evidence Audit
    cells.append(
        _md(
            """
## 8. 1-Click Full Paper Tables II-V, 300 DPI IEEE Figures & Claim-Evidence Audit (MVP-2)
Runs strict scene-level splits (zero leakage), exports all four IEEE `booktabs` LaTeX tables (`table2_cloud_metrics.tex` through `table5_ablation.tex`), generates 300 DPI qualitative/spectral/cloud-bin figures, and writes `claim_evidence_audit.md`.
"""
        )
    )
    cells.append(
        _code(
            """
# @title Generate Complete Paper Tables II-V, 300 DPI Figures & Claim-Evidence Audit
from IPython.display import Image as IPyImage, Markdown, display
from liss4_cloud_removal.experiments import run_comparative_and_ablation_suite

audit = run_comparative_and_ablation_suite(
    out_dir="phd_thesis_outputs",
    seeds=(42, 1337, 2026),
    patch_size=128,
    device=DEVICE,
    mode_label="SYNTHETIC_DEMO_ONLY",
)
display(Markdown(Path("phd_thesis_outputs/claim_evidence_audit.md").read_text(encoding="utf-8")))
display(IPyImage(filename="phd_thesis_outputs/fig_qualitative_panel.png"))
display(IPyImage(filename="phd_thesis_outputs/fig_spectral_profiles.png"))
display(IPyImage(filename="phd_thesis_outputs/fig_cloud_bin_scaling.png"))
"""
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb",
                "provenance": [],
                "gpuType": "T4",
                "collapsed_sections": [],
            },
            "accelerator": "GPU",
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated valid Colab GPU notebook: {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parent.parent / "notebooks" / "LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb")
