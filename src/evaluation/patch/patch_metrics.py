import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from skimage.color import rgb2hed
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

try:
    from ..common.image_utils import ensure_float_rgb as _ensure_float_rgb
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from common.image_utils import ensure_float_rgb as _ensure_float_rgb


def load_rgb(image_path: str) -> np.ndarray:
    """Load an RGB image as float32 in [0, 1]."""
    image = Image.open(image_path).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def _pearson_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < eps:
        return float("nan")
    return float(np.dot(a, b) / denom)


def _dab_channel(rgb: np.ndarray) -> np.ndarray:
    hed = rgb2hed(rgb)
    return hed[:, :, 2]


def _scm(a: np.ndarray, b: np.ndarray, win: int = 11, C: float = 1e-4) -> float:
    """Structural Correlation Metric (HistDiT paper).

    Structure component of SSIM averaged spatially, ignoring luminance.
    Operates on grayscale (mean of RGB channels).
    """
    if a.ndim == 3:
        a = np.mean(a, axis=2)
        b = np.mean(b, axis=2)
    a = a.astype(np.float64)
    b = b.astype(np.float64)

    mu_a  = uniform_filter(a,     win)
    mu_b  = uniform_filter(b,     win)
    var_a = uniform_filter(a * a, win) - mu_a ** 2
    var_b = uniform_filter(b * b, win) - mu_b ** 2
    cov   = uniform_filter(a * b, win) - mu_a * mu_b

    sigma_a = np.sqrt(np.maximum(var_a, 0.0))
    sigma_b = np.sqrt(np.maximum(var_b, 0.0))

    return float(np.mean((cov + C) / (sigma_a * sigma_b + C)))


def compute_patch_metrics(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> dict:
    """Compute core patch-level metrics between GT and prediction."""
    gt_rgb = _ensure_float_rgb(gt_rgb)
    pred_rgb = _ensure_float_rgb(pred_rgb)
    if gt_rgb.shape != pred_rgb.shape:
        raise ValueError(f"Shape mismatch: gt {gt_rgb.shape}, pred {pred_rgb.shape}")

    mae  = float(np.mean(np.abs(gt_rgb - pred_rgb)))
    rmse = float(np.sqrt(np.mean((gt_rgb - pred_rgb) ** 2)))
    psnr = float(peak_signal_noise_ratio(gt_rgb, pred_rgb, data_range=1.0))
    ssim = float(structural_similarity(gt_rgb, pred_rgb, channel_axis=-1, data_range=1.0))
    scm  = _scm(gt_rgb, pred_rgb)

    pearson_rgb = _pearson_corr(gt_rgb, pred_rgb)
    pearson_dab = _pearson_corr(_dab_channel(gt_rgb), _dab_channel(pred_rgb))

    return {
        "mae":         mae,
        "rmse":        rmse,
        "psnr":        psnr,
        "ssim":        ssim,
        "scm":         scm,
        "pearson_rgb": pearson_rgb,
        "pearson_dab": pearson_dab,
    }
