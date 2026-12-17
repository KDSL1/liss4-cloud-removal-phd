# Best-in-Class GitHub Cloud Removal Reference & Replication Matrix

This document maps the top open-source GitHub implementations surveyed for the LISS-IV PhD framework and real-time Google Colab GPU notebook, detailing exactly what was replicated into `src/liss4_cloud_removal/` and how to load their official pretrained checkpoints.

| Reference Repository | Paper / Venue | Core Mechanism Replicated in This Repo | Official Pretrained Weights / Benchmark | Our Module |
| :--- | :--- | :--- | :--- | :--- |
| **[ameraner/dsen2-cr](https://github.com/ameraner/dsen2-cr)** | Meraner et al., *ISPRS JPRS* 2020 | Deep residual SAR-optical fusion with `0.1` residual scaling + Cloud-Adaptive Regularized Loss (CARL) | SEN12MS-CR | `DSen2CRNet`, `carl_uncertainty_loss` in `sota_backbones.py` |
| **[PatrickTUM/UnCRtainTS](https://github.com/PatrickTUM/UnCRtainTS)** | Ebel et al., *CVPRW* 2023 | Aleatoric log-variance head + epistemic MC Dropout uncertainty + Gaussian NLL calibration | SEN12MS-CR-TS | `DSen2CRNet.forward_with_logvar`, `compute_uncertainty_kpis` |
| **[PatrickTUM/SEN12MS-CR-TS](https://github.com/PatrickTUM/SEN12MS-CR-TS)** | Ebel et al., *IEEE TGRS* 2022 | Co-registered Sentinel-1 SAR + Sentinel-2 optical dataset loader convention & download workflow (`dl_data.sh`) | SEN12MS-CR / SEN12MS-CR-TS | Colab Notebook Section 5 (Optional Real Dataset & Pretraining) |
| **[xufangchn/GLF-CR](https://github.com/xufangchn/GLF-CR)** | Xu et al., *ISPRS JPRS* 2022 | Global structural self-attention + Local dynamic gated SAR speckle-suppressing fusion (zero custom CUDA compile required) | SEN12MS-CR (`./cpkg`) | `GLFFusionNet`, `LocalDynamicSARGate` in `sota_backbones.py` |
| **[XavierJiezou/DiffCR](https://github.com/XavierJiezou/DiffCR)** | Zou et al., *IEEE TGRS* 2024 | Decoupled appearance encoder + lightweight `TCFBlock` (NAF-style gated time/condition fusion) + fast DDIM sampling | HuggingFace `XavierJiezou/diffcr-models` | `DiffCRFastModel`, `TCFBlock` in `sota_backbones.py` |
| **[Penn000/SpA-GAN_for_cloud_removal](https://github.com/Penn000/SpA-GAN_for_cloud_removal)** | Pan et al., 2020 | Soft spatial cloud-attention guidance & PatchGAN adversarial loss | Optical cloud removal benchmarks | `PatchGANDiscriminator`, `detect_clouds_and_shadows` |

## Key Adaptation for 5.8 m ISRO LISS-IV (G, R, NIR)
All replicated backbones are adapted to **3-band LISS-IV (B2 Green, B3 Red, B4 NIR) + 2-band Sentinel-1 SAR (VV, VH)**, enforce **exact clear-pixel preservation** ($\hat{J}_{\text{out}} = M \odot \hat{J} + (1 - M) \odot I$), avoid histogram equalization, and integrate seamlessly with our real-time Google Colab GPU notebook (`notebooks/LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb`).
