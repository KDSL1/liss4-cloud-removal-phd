# Scientific Integrity & Engineering Rules (`AGENTS.md`)

This repository implements a PhD-level scientific framework for **Physics-Guided, SAR-Aided Cloud and Cloud-Shadow Removal in LISS-IV Satellite Imagery**. All agents and contributors must obey these non-negotiable guardrails:

## 1. Non-Negotiable Scientific Invariants
1. **Exact Clear-Pixel Preservation (Eq. 5):** Final outputs MUST composite predicted pixels with observed clear pixels via $\hat{J}_{\text{out}} = M \odot \hat{J} + (1 - M) \odot I$. Automated tests must verify $\max_{p \notin \Omega_M} |\hat{J}_{\text{out}}(p) - I(p)| = 0.0$.
2. **Radiometric Fidelity:** NEVER apply histogram equalization, auto-contrast stretching, or false-colorization before model input or metric computation. Use per-band percentile normalization (2nd–98th percentile) only.
3. **Zero Scene Leakage:** Train, validation, and test splits MUST be partitioned strictly at the **scene** level—never at the patch level.
4. **No Fabricated Numbers:** Never fill paper/thesis tables with simulated, guessed, or placeholder numbers presented as real results. Any synthetic smoke-test output must be explicitly labeled `SYNTHETIC_DEMO_ONLY`.
5. **Claim–Evidence Alignment:** Any claim in prose (e.g., percentage reduction in hallucination risk, PSNR/SAM improvements) must trace directly to a versioned JSON artifact + random seeds + statistical significance test.

## 2. Standard Evaluation Protocol
- Always report BOTH **cloud/shadow region-restricted** metrics and **full-patch** metrics.
- Always stratify synthetic benchmarks by cloud-cover bin: `Low (<20%)`, `Medium (20-50%)`, `High (>50%)`.
- Always export mask, uncertainty/confidence map, and JSON processing log alongside every reconstructed GeoTIFF.

## 3. Repository & Skill Usage
- Use `.agents/skills/science/SKILL.md` for hypothesis design, ablation protocols, claim-evidence audits, and thesis chapter outputs.
- Use `.agents/skills/liss4-kpi-eval/SKILL.md` to compute KPIs and regenerate LaTeX Tables II–V.
- Use `.agents/skills/github-research-ops/SKILL.md` for Git branching, CI verification, and milestone tagging.
