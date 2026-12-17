"""PhD-level KPI evaluation engine and IEEE LaTeX table exporter.

Implements all metrics defined in:
"A Generative Framework for Cloud and Cloud-Shadow Removal in Satellite Imagery"
plus PhD rigor extensions (uncertainty calibration, hallucination rate, AURC,
exact clear-pixel invariance verification, and cloud-cover bin stratification).

Convention:
    - Optical arrays have shape (3, H, W) ordered as [B2_Green, B3_Red, B4_NIR]
      normalized in [0, 1].
    - Masks have shape (H, W) with values in [0, 1] where 1 indicates cloud/shadow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim_fn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, cohen_kappa_score

EPS = 1e-8
BAND_NAMES = ("B2_Green", "B3_Red", "B4_NIR")


def _as_chw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"Expected optical array with shape (3, H, W), got {arr.shape}")
    return arr


def _as_mask(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    m = np.asarray(mask, dtype=np.float64)
    if m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got {m.shape}")
    return m >= threshold


def classify_cloud_bin(coverage: float) -> str:
    """Classify cloud+shadow fraction into paper bins: Low (<20%), Medium (20-50%), High (>50%)."""
    if coverage < 0.20:
        return "low"
    if coverage <= 0.50:
        return "medium"
    return "high"


def verify_clear_pixel_invariance(
    composited: np.ndarray,
    cloudy_input: np.ndarray,
    mask: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Return max absolute difference on clear pixels (must be 0.0 under Eq. 5)."""
    comp = _as_chw(composited)
    inp = _as_chw(cloudy_input)
    clear = ~_as_mask(mask, threshold)
    if not np.any(clear):
        return 0.0
    diff = np.abs(comp[:, clear] - inp[:, clear])
    return float(np.max(diff))


def compute_psnr(gt: np.ndarray, pred: np.ndarray, mask: Optional[np.ndarray] = None, data_range: float = 1.0) -> float:
    gt, pred = _as_chw(gt), _as_chw(pred)
    if mask is not None:
        m = _as_mask(mask)
        if not np.any(m):
            return float("nan")
        mse = float(np.mean((gt[:, m] - pred[:, m]) ** 2))
    else:
        mse = float(np.mean((gt - pred) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_rmse(gt: np.ndarray, pred: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    gt, pred = _as_chw(gt), _as_chw(pred)
    if mask is not None:
        m = _as_mask(mask)
        if not np.any(m):
            return float("nan")
        return float(np.sqrt(np.mean((gt[:, m] - pred[:, m]) ** 2)))
    return float(np.sqrt(np.mean((gt - pred) ** 2)))


def compute_per_band_mae(gt: np.ndarray, pred: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    gt, pred = _as_chw(gt), _as_chw(pred)
    m = _as_mask(mask) if mask is not None else None
    out: Dict[str, float] = {}
    for idx, name in enumerate(BAND_NAMES):
        if m is not None:
            val = float(np.mean(np.abs(gt[idx][m] - pred[idx][m]))) if np.any(m) else float("nan")
        else:
            val = float(np.mean(np.abs(gt[idx] - pred[idx])))
        out[name] = val
    out["mean_mae"] = float(np.nanmean([out[n] for n in BAND_NAMES]))
    return out


def compute_ssim(gt: np.ndarray, pred: np.ndarray, mask: Optional[np.ndarray] = None, data_range: float = 1.0) -> float:
    """Compute SSIM over full patch or restricted to masked pixels via per-pixel SSIM map."""
    gt, pred = _as_chw(gt), _as_chw(pred)
    m = _as_mask(mask) if mask is not None else None
    win_size = min(7, gt.shape[1], gt.shape[2])
    if win_size % 2 == 0:
        win_size = max(3, win_size - 1)
    band_scores = []
    for c in range(gt.shape[0]):
        score, full_map = ssim_fn(
            gt[c],
            pred[c],
            data_range=data_range,
            win_size=win_size,
            full=True,
        )
        if m is not None:
            band_scores.append(float(np.mean(full_map[m])) if np.any(m) else float("nan"))
        else:
            band_scores.append(float(score))
    return float(np.nanmean(band_scores))


def compute_sam_degrees(gt: np.ndarray, pred: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Spectral Angle Mapper (SAM) in degrees."""
    gt, pred = _as_chw(gt), _as_chw(pred)
    if mask is not None:
        m = _as_mask(mask)
        if not np.any(m):
            return float("nan")
        v_gt = gt[:, m]
        v_pr = pred[:, m]
    else:
        v_gt = gt.reshape(3, -1)
        v_pr = pred.reshape(3, -1)
    dot = np.sum(v_gt * v_pr, axis=0)
    norms = np.linalg.norm(v_gt, axis=0) * np.linalg.norm(v_pr, axis=0)
    cos_theta = np.where(norms > 1e-15, dot / np.maximum(norms, 1e-15), 1.0)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_theta))
    return float(np.mean(angles_deg))


def compute_ergas(
    gt: np.ndarray,
    pred: np.ndarray,
    mask: Optional[np.ndarray] = None,
    ratio_h_l: float = 1.0,
) -> float:
    """ERGAS (Erreur Relative Globale Adimensionnelle de Synthese)."""
    gt, pred = _as_chw(gt), _as_chw(pred)
    m = _as_mask(mask) if mask is not None else None
    terms = []
    for c in range(gt.shape[0]):
        g_vals = gt[c][m] if m is not None else gt[c].ravel()
        p_vals = pred[c][m] if m is not None else pred[c].ravel()
        if g_vals.size == 0:
            return float("nan")
        rmse_c = float(np.sqrt(np.mean((g_vals - p_vals) ** 2)))
        mean_c = float(np.mean(g_vals)) + EPS
        terms.append((rmse_c / mean_c) ** 2)
    return float(100.0 * ratio_h_l * np.sqrt(np.mean(terms)))


def compute_ndvi(opt: np.ndarray) -> np.ndarray:
    """Compute NDVI from LISS-IV bands: (NIR - Red) / (NIR + Red + eps)."""
    arr = _as_chw(opt)
    red = arr[1]
    nir = arr[2]
    return (nir - red) / (nir + red + EPS)


def compute_ndvi_error(gt: np.ndarray, pred: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    ndvi_gt = compute_ndvi(gt)
    ndvi_pr = compute_ndvi(pred)
    if mask is not None:
        m = _as_mask(mask)
        if not np.any(m):
            return float("nan")
        return float(np.mean(np.abs(ndvi_gt[m] - ndvi_pr[m])))
    return float(np.mean(np.abs(ndvi_gt - ndvi_pr)))


def compute_downstream_lulc_consistency(
    gt: np.ndarray,
    pred: np.ndarray,
    mask: Optional[np.ndarray] = None,
    n_clusters: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """Downstream land-cover agreement (Overall Accuracy & Cohen's Kappa) via K-Means."""
    gt, pred = _as_chw(gt), _as_chw(pred)
    ndvi_gt = compute_ndvi(gt)[None, ...]
    ndvi_pr = compute_ndvi(pred)[None, ...]
    feat_gt = np.concatenate([gt, ndvi_gt], axis=0).reshape(4, -1).T
    feat_pr = np.concatenate([pred, ndvi_pr], axis=0).reshape(4, -1).T

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=5)
    labels_gt = km.fit_predict(feat_gt)
    labels_pr = km.predict(feat_pr)

    res = {
        "lulc_oa_full": float(accuracy_score(labels_gt, labels_pr)),
        "lulc_kappa_full": float(cohen_kappa_score(labels_gt, labels_pr)),
    }
    if mask is not None:
        m_flat = _as_mask(mask).ravel()
        if np.any(m_flat):
            res["lulc_oa_masked"] = float(accuracy_score(labels_gt[m_flat], labels_pr[m_flat]))
            # Guard against single-class masked regions
            if len(np.unique(labels_gt[m_flat])) > 1 or len(np.unique(labels_pr[m_flat])) > 1:
                res["lulc_kappa_masked"] = float(cohen_kappa_score(labels_gt[m_flat], labels_pr[m_flat]))
            else:
                res["lulc_kappa_masked"] = 1.0
        else:
            res["lulc_oa_masked"] = float("nan")
            res["lulc_kappa_masked"] = float("nan")
    return res


def compute_uncertainty_kpis(
    gt: np.ndarray,
    pred: np.ndarray,
    uncertainty: np.ndarray,
    mask: np.ndarray,
    err_threshold: float = 0.10,
    unc_quantile: float = 0.50,
) -> Dict[str, float]:
    """Quantify uncertainty-error alignment, AURC, and Hallucination Rate (HR@tau).

    Hallucination Rate (HR@tau): fraction of masked pixels where reconstruction error
    exceeds `err_threshold` while model uncertainty is below the `unc_quantile` threshold
    (i.e., confident false fabrications).
    """
    gt, pred = _as_chw(gt), _as_chw(pred)
    u = np.asarray(uncertainty, dtype=np.float64)
    if u.ndim == 3 and u.shape[0] == 1:
        u = u[0]
    m = _as_mask(mask)
    if not np.any(m):
        return {
            "uncertainty_spearman_rho": float("nan"),
            "hallucination_rate": float("nan"),
            "aurc": float("nan"),
        }

    pix_err = np.mean(np.abs(gt - pred), axis=0)[m]
    pix_unc = u[m]

    if np.std(pix_unc) < 1e-12 or np.std(pix_err) < 1e-12:
        rho = 0.0
    else:
        rho_val = spearmanr(pix_unc, pix_err).statistic
        rho = float(0.0 if np.isnan(rho_val) else rho_val)

    unc_thr = float(np.quantile(pix_unc, unc_quantile))
    confident_wrong = (pix_err > err_threshold) & (pix_unc <= unc_thr)
    hr = float(np.mean(confident_wrong))

    # Area Under Risk-Coverage (AURC): sort from most confident (lowest u) to least confident
    order = np.argsort(pix_unc)
    sorted_err = pix_err[order]
    n = sorted_err.size
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))

    return {
        "uncertainty_spearman_rho": rho,
        "hallucination_rate": hr,
        "aurc": aurc,
    }


@dataclass
class KPIReport:
    method: str
    cloud_coverage: float
    cloud_bin: str
    clear_pixel_max_diff: float
    # Region-restricted (cloud + shadow mask)
    masked_psnr_db: float
    masked_ssim: float
    masked_rmse: float
    masked_mae: float
    masked_mae_b2_green: float
    masked_mae_b3_red: float
    masked_mae_b4_nir: float
    masked_sam_deg: float
    masked_ergas: float
    masked_ndvi_err: float
    # Full patch
    full_psnr_db: float
    full_ssim: float
    full_rmse: float
    full_sam_deg: float
    # Downstream & uncertainty
    lulc_oa_masked: float
    lulc_kappa_masked: float
    uncertainty_spearman_rho: float
    hallucination_rate: float
    aurc: float
    # Efficiency
    params_m: float = 0.0
    time_per_tile_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_reconstruction(
    method: str,
    gt: np.ndarray,
    pred_composited: np.ndarray,
    cloudy_input: np.ndarray,
    mask: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    params_m: float = 0.0,
    time_per_tile_s: float = 0.0,
    err_threshold: float = 0.10,
) -> KPIReport:
    """Compute the complete PhD KPI suite for one reconstructed patch/scene."""
    m_bin = _as_mask(mask)
    coverage = float(np.mean(m_bin))
    c_bin = classify_cloud_bin(coverage)

    mae_m = compute_per_band_mae(gt, pred_composited, m_bin)
    lulc = compute_downstream_lulc_consistency(gt, pred_composited, m_bin)

    if uncertainty is not None:
        unc_kpis = compute_uncertainty_kpis(
            gt, pred_composited, uncertainty, m_bin, err_threshold=err_threshold
        )
    else:
        unc_kpis = {
            "uncertainty_spearman_rho": float("nan"),
            "hallucination_rate": float("nan"),
            "aurc": float("nan"),
        }

    return KPIReport(
        method=method,
        cloud_coverage=coverage,
        cloud_bin=c_bin,
        clear_pixel_max_diff=verify_clear_pixel_invariance(pred_composited, cloudy_input, m_bin),
        masked_psnr_db=compute_psnr(gt, pred_composited, m_bin),
        masked_ssim=compute_ssim(gt, pred_composited, m_bin),
        masked_rmse=compute_rmse(gt, pred_composited, m_bin),
        masked_mae=mae_m["mean_mae"],
        masked_mae_b2_green=mae_m["B2_Green"],
        masked_mae_b3_red=mae_m["B3_Red"],
        masked_mae_b4_nir=mae_m["B4_NIR"],
        masked_sam_deg=compute_sam_degrees(gt, pred_composited, m_bin),
        masked_ergas=compute_ergas(gt, pred_composited, m_bin),
        masked_ndvi_err=compute_ndvi_error(gt, pred_composited, m_bin),
        full_psnr_db=compute_psnr(gt, pred_composited, None),
        full_ssim=compute_ssim(gt, pred_composited, None),
        full_rmse=compute_rmse(gt, pred_composited, None),
        full_sam_deg=compute_sam_degrees(gt, pred_composited, None),
        lulc_oa_masked=lulc["lulc_oa_masked"],
        lulc_kappa_masked=lulc["lulc_kappa_masked"],
        uncertainty_spearman_rho=unc_kpis["uncertainty_spearman_rho"],
        hallucination_rate=unc_kpis["hallucination_rate"],
        aurc=unc_kpis["aurc"],
        params_m=params_m,
        time_per_tile_s=time_per_tile_s,
    )


def aggregate_reports(reports: Sequence[KPIReport]) -> Dict[str, Dict[str, float]]:
    """Aggregate KPIReports by method name (mean across samples)."""
    grouped: Dict[str, List[KPIReport]] = {}
    for r in reports:
        grouped.setdefault(r.method, []).append(r)

    numeric_fields = [
        "masked_psnr_db",
        "masked_ssim",
        "masked_rmse",
        "masked_mae",
        "masked_sam_deg",
        "masked_ergas",
        "masked_ndvi_err",
        "lulc_oa_masked",
        "lulc_kappa_masked",
        "uncertainty_spearman_rho",
        "hallucination_rate",
        "aurc",
        "clear_pixel_max_diff",
        "params_m",
        "time_per_tile_s",
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for method, items in grouped.items():
        summary[method] = {}
        for f in numeric_fields:
            vals = [getattr(x, f) for x in items]
            valid = [v for v in vals if not np.isnan(v)]
            summary[method][f] = float(np.mean(valid)) if valid else float("nan")
    return summary


def export_latex_table2(summary: Dict[str, Dict[str, float]], caption_suffix: str = "") -> str:
    """Export IEEE-style booktabs LaTeX for Table II (Cloud-Region Metrics)."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Cloud-Region Metrics (LISS-IV){caption_suffix}}}",
        r"\label{tab:cloud_region_metrics}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & PSNR (dB) $\uparrow$ & SSIM $\uparrow$ & RMSE $\downarrow$ & SAM ($^\circ$) $\downarrow$ & ERGAS $\downarrow$ & NDVI Err $\downarrow$ \\",
        r"\midrule",
    ]
    for method, m in summary.items():
        lines.append(
            f"{method} & {m['masked_psnr_db']:.2f} & {m['masked_ssim']:.4f} & "
            f"{m['masked_rmse']:.4f} & {m['masked_sam_deg']:.2f} & "
            f"{m['masked_ergas']:.2f} & {m['masked_ndvi_err']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def export_latex_table3(summary: Dict[str, Dict[str, float]], caption_suffix: str = "") -> str:
    """Export IEEE-style booktabs LaTeX for Table III (Model Size and Speed)."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Model Size and Speed (256$\\times$256 Tile){caption_suffix}}}",
        r"\label{tab:model_efficiency}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Method & Params (M) & Time per tile (s) \\",
        r"\midrule",
    ]
    for method, m in summary.items():
        if method.lower().startswith("cloudy"):
            continue
        lines.append(f"{method} & {m['params_m']:.3f} & {m['time_per_tile_s']:.4f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def export_latex_table4(reports: Sequence[KPIReport], caption_suffix: str = "") -> str:
    """Export IEEE-style booktabs LaTeX for Table IV (PSNR / SAM by Cloud-Cover Bin)."""
    methods = list(dict.fromkeys(r.method for r in reports))
    bins = ("low", "medium", "high")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{PSNR (dB) / SAM ($^\\circ$) by Cloud-Cover Bin{caption_suffix}}}",
        r"\label{tab:cloud_bins}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & Low ($<20\%$) & Medium ($20\text{--}50\%$) & High ($>50\%$) \\",
        r"\midrule",
    ]
    for method in methods:
        cells = []
        for b in bins:
            sub = [r for r in reports if r.method == method and r.cloud_bin == b]
            if not sub:
                cells.append("--")
            else:
                psnr = float(np.nanmean([x.masked_psnr_db for x in sub]))
                sam = float(np.nanmean([x.masked_sam_deg for x in sub]))
                cells.append(f"{psnr:.2f} / {sam:.2f}")
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def export_latex_table5(ablation_summary: Dict[str, Dict[str, float]], caption_suffix: str = "") -> str:
    """Export IEEE-style booktabs LaTeX for Table V (Ablation Study)."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Ablation Study (Cloud-Region Metrics){caption_suffix}}}",
        r"\label{tab:ablation_study}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & PSNR (dB) $\uparrow$ & SSIM $\uparrow$ & SAM ($^\circ$) $\downarrow$ & Clear Diff \\",
        r"\midrule",
    ]
    for variant, m in ablation_summary.items():
        lines.append(
            f"{variant} & {m['masked_psnr_db']:.2f} & {m['masked_ssim']:.4f} & "
            f"{m['masked_sam_deg']:.2f} & {m['clear_pixel_max_diff']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"
