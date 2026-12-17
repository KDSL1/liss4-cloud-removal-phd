---
name: github-research-ops
description: >-
  Manage Git and GitHub workflows for reproducible PhD ML experiments: branch naming,
  clean commits, CI checks, experiment issue logging, large-file hygiene, and milestone
  releases for thesis chapters and MVPs.
---

# GitHub Research Operations Skill

Use this skill when setting up GitHub remotes, creating experiment branches, preparing pull requests, or tagging thesis/MVP milestones.

## Standard Workflow

1. **Pre-Commit Hygiene**
   - Verify `git status` contains **no raw GeoTIFFs (`*.tif`)**, **no model checkpoints (`*.pt`, `*.pth`)**, and **no `.venv/` files**.
   - Run `pytest -v` before every commit or push.

2. **Branch & Commit Conventions**
   - Experiment branches: `exp/<model>-<hypothesis>` (e.g., `exp/ppn-sar-conditioning`).
   - MVP/feature branches: `feat/<component>` (e.g., `feat/diffusion-sas-block`).
   - Commit messages: Conventional format (`feat:`, `exp:`, `fix:`, `docs:`, `ci:`).

3. **Remote Setup & Push**
   - If `origin` is not configured, see [GITHUB_SETUP.md](../../../docs/GITHUB_SETUP.md).
   - Never force-push `main`. Merge verified experiment branches via PR once GitHub Actions `Scientific CI & KPI Verification` passes.

4. **Milestone Tagging**
   - Tag reproducible milestones: `git tag -a v0.1-mvp1 -m "MVP-1 KPI engine & GeoTIFF pipeline"` and push tags (`git push --tags`).
