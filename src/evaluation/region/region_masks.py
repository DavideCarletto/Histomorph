from __future__ import annotations

from inspect import signature

import numpy as np
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.morphology import (
    closing,
    dilation,
    disk,
    opening,
    remove_small_holes,
    remove_small_objects,
)


_REMOVE_SMALL_OBJECTS_HAS_MAX_SIZE = "max_size" in signature(remove_small_objects).parameters
_REMOVE_SMALL_HOLES_HAS_MAX_SIZE = "max_size" in signature(remove_small_holes).parameters


def _remove_small_objects_compat(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Support both old and new scikit-image morphology keyword names."""
    if min_size <= 1:
        return mask
    if _REMOVE_SMALL_OBJECTS_HAS_MAX_SIZE:
        return remove_small_objects(mask, max_size=min_size - 1)
    return remove_small_objects(mask, min_size=min_size)


def _remove_small_holes_compat(mask: np.ndarray, area_threshold: int) -> np.ndarray:
    """Support both old and new scikit-image morphology keyword names."""
    if area_threshold <= 1:
        return mask
    if _REMOVE_SMALL_HOLES_HAS_MAX_SIZE:
        return remove_small_holes(mask, max_size=area_threshold - 1)
    return remove_small_holes(mask, area_threshold=area_threshold)


def dab_channel(rgb: np.ndarray) -> np.ndarray:
    """Return the DAB channel from an RGB image after HED conversion."""
    hed = rgb2hed(rgb)
    return hed[:, :, 2]


def extract_dab_mask(
    rgb: np.ndarray,
    method: str = "otsu",
    threshold: float | None = None,
    min_size: int = 64,
    hole_size: int = 64,
    morph_radius: int = 1,
    invert: bool = False,
) -> np.ndarray:
    """Extract a binary DAB mask using HED + thresholding and light cleanup."""
    dab = dab_channel(rgb)
    dab = dab.astype(np.float32)

    if method == "fixed":
        if threshold is None:
            raise ValueError("threshold must be provided when method='fixed'")
        thr = float(threshold)
    elif method == "otsu":
        valid = np.isfinite(dab)
        thr = float(threshold_otsu(dab[valid]))
    else:
        raise ValueError("method must be 'otsu' or 'fixed'")

    mask = dab > thr
    if invert:
        mask = ~mask

    if morph_radius > 0:
        selem = disk(morph_radius)
        mask = opening(mask, selem)
        mask = closing(mask, selem)

    mask = _remove_small_objects_compat(mask, min_size)
    mask = _remove_small_holes_compat(mask, hole_size)

    return mask.astype(np.bool_)


def _maybe_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return dilation(mask, disk(radius))


def dice_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    dilate_radius: int = 0,
    eps: float = 1e-8,
) -> tuple[float, float]:
    """Compute Dice and IoU with optional dilation for small misalignment."""
    pred = _maybe_dilate(pred_mask.astype(bool, copy=False), dilate_radius)
    gt = _maybe_dilate(gt_mask.astype(bool, copy=False), dilate_radius)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    pred_sum = pred.sum()
    gt_sum = gt.sum()

    dice = (2.0 * intersection + eps) / (pred_sum + gt_sum + eps)
    iou = (intersection + eps) / (union + eps)
    return float(dice), float(iou)
