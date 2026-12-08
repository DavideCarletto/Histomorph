from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops
from skimage.segmentation import find_boundaries


from skimage.morphology import dilation, disk


def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance: int = 2, eps: float = 1e-8) -> float:
    pred_b = find_boundaries(pred_mask, mode="inner")
    gt_b = find_boundaries(gt_mask, mode="inner")

    pred_count = pred_b.sum()
    gt_count = gt_b.sum()
    if pred_count == 0 and gt_count == 0:
        return 1.0
    if pred_count == 0 or gt_count == 0:
        return 0.0

    # Morphological dilation with a disk of the given tolerance radius is mathematically
    # equivalent to finding pixels within that Euclidean distance tolerance, but uses
    # a fraction of the memory and time compared to distance_transform_edt.
    gt_dilated = dilation(gt_b, disk(tolerance))
    pred_dilated = dilation(pred_b, disk(tolerance))

    pred_match = pred_b & gt_dilated
    gt_match = gt_b & pred_dilated

    precision = float(pred_match.sum() / max(pred_count, eps))
    recall = float(gt_match.sum() / max(gt_count, eps))
    return float((2.0 * precision * recall) / (precision + recall + eps))


def extract_regions(mask: np.ndarray):
    labeled = label(mask)
    return regionprops(labeled)


def _region_iou(a, b) -> float:
    a_minr, a_minc, a_maxr, a_maxc = a.bbox
    b_minr, b_minc, b_maxr, b_maxc = b.bbox

    inter_minr = max(a_minr, b_minr)
    inter_minc = max(a_minc, b_minc)
    inter_maxr = min(a_maxr, b_maxr)
    inter_maxc = min(a_maxc, b_maxc)

    if inter_minr >= inter_maxr or inter_minc >= inter_maxc:
        return 0.0

    a_r0 = inter_minr - a_minr
    a_r1 = inter_maxr - a_minr
    a_c0 = inter_minc - a_minc
    a_c1 = inter_maxc - a_minc

    b_r0 = inter_minr - b_minr
    b_r1 = inter_maxr - b_minr
    b_c0 = inter_minc - b_minc
    b_c1 = inter_maxc - b_minc

    inter = np.logical_and(a.image[a_r0:a_r1, a_c0:a_c1], b.image[b_r0:b_r1, b_c0:b_c1]).sum()
    union = a.area + b.area - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def pairwise_dist_iou(
    pred_regions,
    gt_regions,
    max_distance: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    num_pred = len(pred_regions)
    num_gt = len(gt_regions)

    if num_pred == 0 or num_gt == 0:
        return np.zeros((num_pred, num_gt), dtype=np.float64), np.zeros((num_pred, num_gt), dtype=np.float64)

    pred_c = np.array([r.centroid for r in pred_regions], dtype=np.float64)  # (N, 2)
    gt_c = np.array([r.centroid for r in gt_regions], dtype=np.float64)      # (M, 2)
    diff = pred_c[:, None, :] - gt_c[None, :, :]                             # (N, M, 2)
    dist = np.linalg.norm(diff, axis=-1)                                      # (N, M)

    iou = np.zeros((num_pred, num_gt), dtype=np.float64)
    for i, pred in enumerate(pred_regions):
        for j, gt in enumerate(gt_regions):
            if max_distance is not None and dist[i, j] > max_distance:
                continue
            iou[i, j] = _region_iou(pred, gt)

    return dist, iou


def match_from_matrices(
    dist: np.ndarray,
    iou: np.ndarray,
    max_distance: float,
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[float], List[float]]:
    num_pred, num_gt = dist.shape if dist.ndim == 2 else (0, 0)
    if num_pred == 0 or num_gt == 0:
        return [], [], []

    large = 1e6
    cost = dist.copy()
    cost[(dist > max_distance) | (iou < iou_threshold)] = large

    row_ind, col_ind = linear_sum_assignment(cost)
    matches = []
    distances = []
    ious = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] >= large:
            continue
        matches.append((r, c))
        distances.append(float(dist[r, c]))
        ious.append(float(iou[r, c]))

    return matches, distances, ious


def match_nodules(
    pred_regions,
    gt_regions,
    max_distance: float,
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[float], List[float]]:
    if not pred_regions or not gt_regions:
        return [], [], []
    if max_distance <= 0:
        return [], [], []

    num_pred = len(pred_regions)
    num_gt = len(gt_regions)
    max_pairs = 5_000_000
    if num_pred * num_gt > max_pairs:
        return _greedy_match_nodules(pred_regions, gt_regions, max_distance, iou_threshold)

    dist, iou = pairwise_dist_iou(pred_regions, gt_regions, max_distance=max_distance)
    return match_from_matrices(dist, iou, max_distance, iou_threshold)


def match_nodules_for_thresholds(
    pred_regions,
    gt_regions,
    max_distances: List[float],
    iou_threshold: float,
) -> dict[float, Tuple[List[Tuple[int, int]], List[float], List[float]]]:
    if not pred_regions or not gt_regions:
        return {thr: ([], [], []) for thr in max_distances}

    num_pred = len(pred_regions)
    num_gt = len(gt_regions)
    max_pairs = 5_000_000
    if num_pred * num_gt > max_pairs:
        return {
            thr: _greedy_match_nodules(pred_regions, gt_regions, thr, iou_threshold)
            for thr in max_distances
        }

    dist, iou = pairwise_dist_iou(pred_regions, gt_regions)
    return {
        thr: match_from_matrices(dist, iou, thr, iou_threshold)
        for thr in max_distances
    }


def _greedy_match_nodules(
    pred_regions,
    gt_regions,
    max_distance: float,
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[float], List[float]]:
    gt_centroids = np.array([r.centroid for r in gt_regions], dtype=np.float64)
    if gt_centroids.size == 0:
        return [], [], []

    tree = cKDTree(gt_centroids)
    matched_gt = set()
    matches: List[Tuple[int, int]] = []
    distances: List[float] = []
    ious: List[float] = []

    for i, pred in enumerate(pred_regions):
        pred_centroid = np.array(pred.centroid, dtype=np.float64)
        candidates = tree.query_ball_point(pred_centroid, r=max_distance)
        if not candidates:
            continue

        best_idx = None
        best_dist = None
        best_iou = None
        for j in candidates:
            if j in matched_gt:
                continue
            iou_val = _region_iou(pred, gt_regions[j])
            if iou_val < iou_threshold:
                continue
            dist_val = float(np.linalg.norm(pred_centroid - gt_centroids[j]))
            if best_idx is None or dist_val < best_dist or (dist_val == best_dist and iou_val > best_iou):
                best_idx = j
                best_dist = dist_val
                best_iou = iou_val

        if best_idx is not None:
            matches.append((i, best_idx))
            distances.append(float(best_dist))
            ious.append(float(best_iou))
            matched_gt.add(best_idx)

    return matches, distances, ious


def _circularity(area: float, perimeter: float) -> float:
    if perimeter <= 0:
        return 0.0
    return float(4.0 * math.pi * area / (perimeter ** 2))


def region_features(region) -> dict:
    area = float(region.area)
    perimeter = float(region.perimeter)
    return {
        "area": area,
        "perimeter": perimeter,
        "eccentricity": float(region.eccentricity),
        "solidity": float(region.solidity),
        "circularity": _circularity(area, perimeter),
    }


def summarize_morphology(rows: List[dict]) -> dict:
    if not rows:
        return {}

    features = ["area", "perimeter", "eccentricity", "solidity", "circularity"]
    summary = {}

    for feature in features:
        gt_vals = np.array([r[f"{feature}_gt"] for r in rows], dtype=np.float64)
        pred_vals = np.array([r[f"{feature}_pred"] for r in rows], dtype=np.float64)
        abs_err = np.abs(pred_vals - gt_vals)

        mean_err = float(np.mean(abs_err)) if abs_err.size else float("nan")
        summary[f"{feature}_mae"] = {
            "mean": mean_err,
            "std": float(np.std(abs_err, ddof=1)) if abs_err.size > 1 else 0.0,
            # Components are clustered within patients. A naive component-level
            # CI would be pseudoreplication; the centralized pipeline writes a
            # separate patient-cluster bootstrap summary.
            "ci95": float("nan"),
            "n": int(abs_err.size),
        }

        if gt_vals.size > 1:
            gt_center = gt_vals - gt_vals.mean()
            pred_center = pred_vals - pred_vals.mean()
            denom = np.linalg.norm(gt_center) * np.linalg.norm(pred_center)
            pearson = float(np.dot(gt_center, pred_center) / denom) if denom > 0 else float("nan")
        else:
            pearson = float("nan")

        summary[f"{feature}_pearson"] = {
            "mean": pearson,
            "std": float("nan"),
            "ci95": float("nan"),
            "n": int(gt_vals.size),
        }

    return summary
