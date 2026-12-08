from __future__ import annotations

import os
import sys

import numpy as np

try:
    from ..region.region_masks import dab_channel, extract_dab_mask
    from ..common.image_utils import ensure_float_rgb as _ensure_float_rgb
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from region.region_masks import dab_channel, extract_dab_mask
    from common.image_utils import ensure_float_rgb as _ensure_float_rgb


def compute_dab_stats(rgb: np.ndarray, mask_kwargs: dict | None = None) -> dict:
    """Compute DAB mean intensity, top-10% mean, and positive area ratio."""
    rgb = _ensure_float_rgb(rgb)
    dab = dab_channel(rgb)
    dab_flat = dab.reshape(-1)

    dab_mean = float(np.mean(dab_flat))

    thresh_top10 = float(np.quantile(dab_flat, 0.90))
    top10_pixels = dab_flat[dab_flat >= thresh_top10]
    dab_top10_mean = float(np.mean(top10_pixels)) if top10_pixels.size > 0 else dab_mean

    mask = extract_dab_mask(rgb, **(mask_kwargs or {}))
    dab_pos_ratio = float(np.mean(mask))

    return {
        "dab_mean":      dab_mean,
        "dab_top10_mean": dab_top10_mean,
        "dab_pos_ratio": dab_pos_ratio,
    }


def dab_kl(gt_rgb: np.ndarray, pred_rgb: np.ndarray, n_bins: int = 256, eps: float = 1e-10) -> float:
    """KL divergence between 256-bin DAB histograms. Returns KL(p_gt || p_pred)."""
    gt_rgb   = _ensure_float_rgb(gt_rgb)
    pred_rgb = _ensure_float_rgb(pred_rgb)

    dab_gt   = dab_channel(gt_rgb).reshape(-1).astype(np.float64)
    dab_pred = dab_channel(pred_rgb).reshape(-1).astype(np.float64)

    vmin = min(dab_gt.min(), dab_pred.min())
    vmax = max(dab_gt.max(), dab_pred.max()) + eps
    bins = np.linspace(vmin, vmax, n_bins + 1)

    p, _ = np.histogram(dab_gt,   bins=bins)
    q, _ = np.histogram(dab_pred, bins=bins)

    p = p.astype(np.float64) + eps
    q = q.astype(np.float64) + eps
    p /= p.sum()
    q /= q.sum()

    return float(np.sum(p * np.log(p / q)))


def compute_dab_mask_metrics(
    gt_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    mask_kwargs: dict | None = None,
) -> dict:
    """Pixel-level DAB mask agreement: precision, recall, F1, IoU, FPR, FDR, overcall."""
    gt_rgb = _ensure_float_rgb(gt_rgb)
    pred_rgb = _ensure_float_rgb(pred_rgb)
    gt_mask = extract_dab_mask(gt_rgb, **(mask_kwargs or {}))
    pred_mask = extract_dab_mask(pred_rgb, **(mask_kwargs or {}))

    tp = int(np.logical_and(pred_mask, gt_mask).sum())
    fp = int(np.logical_and(pred_mask, ~gt_mask).sum())
    fn = int(np.logical_and(~pred_mask, gt_mask).sum())
    tn = int(np.logical_and(~pred_mask, ~gt_mask).sum())

    precision = tp / (tp + fp) if (tp + fp) else (1.0 if (tp + fn) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else (1.0 if (tp + fp) == 0 else 0.0)
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) else float("nan")
    false_discovery_rate = fp / (tp + fp) if (tp + fp) else 0.0

    gt_pos_ratio = float(np.mean(gt_mask))
    pred_pos_ratio = float(np.mean(pred_mask))
    return {
        "dab_mask_precision": float(precision),
        "dab_mask_recall": float(recall),
        "dab_mask_f1": float(f1),
        "dab_mask_iou": float(iou),
        "dab_false_positive_rate": float(false_positive_rate),
        "dab_false_discovery_rate": float(false_discovery_rate),
        "dab_positive_overcall": float(max(pred_pos_ratio - gt_pos_ratio, 0.0)),
    }
