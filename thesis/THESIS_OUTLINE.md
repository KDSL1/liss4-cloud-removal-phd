# PhD Dissertation Outline & Reproducible Code-to-Chapter Map

**Working Title:** *Physics-Guided, SAR-Aided Generative Cloud and Cloud-Shadow Removal for High-Resolution LISS-IV Satellite Imagery with Epistemic Uncertainty Governance*

| Thesis Chapter | Key Deliverables & Claims | Direct Code & Artifact Traceability |
| :--- | :--- | :--- |
| **Ch. 1: Introduction** | NER monsoon cloud climatology, 3-band 5.8 m LISS-IV limitations, Hypotheses $H_1\text{--}H_4$ | `docs/PHD_KPIS_AND_MVP_BLUEPRINT.md`, `paper/main.tex` |
| **Ch. 2: Literature Review** | Physics scattering models, SAR-Opt-cGAN, DSen2-CR, GLF-CR, UnCRtainTS, DiffCR, SpA-GAN taxonomy | `docs/GITHUB_SOTA_REPLICATION_MATRIX.md`, `paper/references.bib` |
| **Ch. 3: NER Benchmark & Cloud/Shadow Synthesis** | Leak-free scene-level splits (`SEN12MS-CR` + ISRO Bhoonidhi LISS-IV), thin/thick cloud + solar-azimuth shadow generator, rule + learned masking | `src/liss4_cloud_removal/datasets.py`, `synthesis.py`, `cloud_detector.py` |
| **Ch. 4: Coupled Physics & Multi-Modal Conditioning** | 3-band per-band-$A_c$ SAR-augmented PPN, bottleneck Auxiliary Cross-Attention with modality dropout | `src/liss4_cloud_removal/models.py`, `sas_attention.py` |
| **Ch. 5: Generative Reconstruction & Pareto Frontier** | Comparative Tables II–V (U-Net, SAR-Opt-cGAN, DSen2-CR, GLF-CR, Physics-GAN, SAS-Diffusion), DDIM speed/fidelity trade-off, Wilcoxon significance | `src/liss4_cloud_removal/sota_backbones.py`, `train_cli.py`, `experiments.py` |
| **Ch. 6: Uncertainty, Hallucination Control & LULC** | Hallucination Rate ($\text{HR}@\tau$), Spearman $\rho$, AURC, exact Eq. (5) invariance, NDVI & K-Means/RF LULC $\kappa$, real-scene NER failure taxonomy | `src/liss4_cloud_removal/metrics.py`, `figures.py`, `claim_evidence_audit.md` |
| **Ch. 7: Operational Scene-Scale Deployment** | Cosine-blended GeoTIFF inference, CLI, FastAPI microservice, Streamlit viewer, real-time Google Colab GPU notebook, GitHub CI & Zenodo release | `inference.py`, `realtime_engine.py`, `api.py`, `app.py`, `notebooks/LISS4_RealTime_Cloud_Removal_Colab_GPU.ipynb` |
