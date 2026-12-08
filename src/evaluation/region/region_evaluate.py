from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import numpy as np

try:
    from .case_directories import collect_case_dirs
    from .region_masks import dice_iou
    from .region_metrics import (
        boundary_f1,
        extract_regions,
        match_nodules,
        match_nodules_for_thresholds,
        region_features,
        summarize_morphology,
    )
    from .wsi_reconstruct import stitch_dab_mask_from_patches
    from ..common.summary import summarize_rows, write_summary_csv
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from case_directories import collect_case_dirs
    from region_masks import dice_iou
    from region_metrics import (
        boundary_f1,
        extract_regions,
        match_nodules,
        match_nodules_for_thresholds,
        region_features,
        summarize_morphology,
    )
    from wsi_reconstruct import stitch_dab_mask_from_patches
    from common.summary import summarize_rows, write_summary_csv

def _parse_list(arg: str | None) -> List[float]:
    if not arg:
        return []
    return [float(x.strip()) for x in arg.split(",") if x.strip()]


def _parse_subdirs(arg: str | None) -> List[str] | None:
    if not arg:
        return None
    return [x.strip() for x in arg.split(",") if x.strip()]


def _pixel_classification_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict:
    if valid_mask is not None:
        pred_mask = pred_mask[valid_mask]
        gt_mask = gt_mask[valid_mask]
    tp = int(np.logical_and(pred_mask, gt_mask).sum())
    fp = int(np.logical_and(pred_mask, ~gt_mask).sum())
    fn = int(np.logical_and(~pred_mask, gt_mask).sum())
    tn = int(np.logical_and(~pred_mask, ~gt_mask).sum())
    return {
        "dab_pixel_precision": float(tp / (tp + fp)) if (tp + fp) else (1.0 if (tp + fn) == 0 else 0.0),
        "dab_pixel_recall": float(tp / (tp + fn)) if (tp + fn) else (1.0 if (tp + fp) == 0 else 0.0),
        "dab_pixel_false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "dab_pixel_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def _read_csv_rows(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(path: str, rows: List[dict], fieldnames: List[str] | None = None) -> None:
    if not rows and fieldnames is None:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _case_output_dir(output_dir: str, case_id: str) -> str:
    return os.path.join(output_dir, "case_metrics", case_id)


def _write_case_outputs(
    output_dir: str,
    case_id: str,
    metrics_row: dict,
    morph_rows: List[dict],
    pr_count_rows: List[dict],
) -> None:
    case_dir = _case_output_dir(output_dir, case_id)
    _write_csv_rows(os.path.join(case_dir, "region_metrics.csv"), [metrics_row])
    _write_csv_rows(os.path.join(case_dir, "morphology_metrics.csv"), morph_rows)
    _write_csv_rows(os.path.join(case_dir, "nodule_pr_counts.csv"), pr_count_rows)


def _load_case_outputs(output_dir: str, case_dirs: List[Dict[str, object]]) -> tuple[set[str], List[dict], List[dict], List[dict]]:
    completed_cases = set()
    metrics_rows = []
    morph_rows = []
    pr_count_rows = []

    for case in case_dirs:
        case_id = str(case["case_id"])
        case_dir = _case_output_dir(output_dir, case_id)
        case_metrics = _read_csv_rows(os.path.join(case_dir, "region_metrics.csv"))
        if not case_metrics:
            continue
        completed_cases.add(case_id)
        metrics_rows.extend(case_metrics)
        morph_rows.extend(_read_csv_rows(os.path.join(case_dir, "morphology_metrics.csv")))
        pr_count_rows.extend(_read_csv_rows(os.path.join(case_dir, "nodule_pr_counts.csv")))

    return completed_cases, metrics_rows, morph_rows, pr_count_rows


def _write_region_outputs(
    output_dir: str,
    metrics_rows: List[dict],
    morph_rows: List[dict],
    pr_count_rows: List[dict],
    pr_thresholds: List[float],
) -> None:
    metrics_csv = os.path.join(output_dir, "region_metrics.csv")
    morph_csv = os.path.join(output_dir, "morphology_metrics.csv")
    summary_csv = os.path.join(output_dir, "region_summary.csv")
    morph_summary_csv = os.path.join(output_dir, "morphology_summary.csv")
    pr_csv = os.path.join(output_dir, "nodule_pr_curve.csv") if pr_thresholds else None
    pr_counts_csv = os.path.join(output_dir, "nodule_pr_counts.csv") if pr_thresholds else None

    _write_csv_rows(metrics_csv, metrics_rows)
    write_summary_csv(summary_csv, summarize_rows(metrics_rows))

    if morph_rows:
        _write_csv_rows(morph_csv, morph_rows)
        write_summary_csv(morph_summary_csv, summarize_morphology(morph_rows))

    if pr_thresholds and pr_csv and pr_counts_csv:
        _write_csv_rows(pr_counts_csv, pr_count_rows, ["case_id", "threshold", "tp", "pred", "gt"])
        counts = {thr: {"tp": 0, "pred": 0, "gt": 0} for thr in pr_thresholds}
        for row in pr_count_rows:
            threshold = float(row["threshold"])
            if threshold not in counts:
                counts[threshold] = {"tp": 0, "pred": 0, "gt": 0}
            counts[threshold]["tp"] += int(float(row["tp"]))
            counts[threshold]["pred"] += int(float(row["pred"]))
            counts[threshold]["gt"] += int(float(row["gt"]))

        with open(pr_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["threshold", "precision", "recall", "f1"])
            writer.writeheader()
            for thr in pr_thresholds:
                threshold_counts = counts[thr]
                precision = threshold_counts["tp"] / threshold_counts["pred"] if threshold_counts["pred"] else 0.0
                recall = threshold_counts["tp"] / threshold_counts["gt"] if threshold_counts["gt"] else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                writer.writerow({
                    "threshold": thr,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                })


def _evaluate_case_region(
    case: Dict[str, object],
    idx: int,
    total_cases: int,
    downsample: int,
    dilate_radius: int,
    boundary_tol: int,
    max_distance: float,
    iou_threshold: float,
    mask_kwargs: dict,
    pr_thresholds: List[float],
) -> tuple[str, dict, List[dict], List[dict], float]:
    case_id = str(case["case_id"])
    start_time = time.perf_counter()
    print(f"[{idx}/{total_cases}] Processing case: {case_id}", flush=True)
    print(f"[{case_id}] Stitching GT DAB mask...", flush=True)
    gt_mask, gt_coverage = stitch_dab_mask_from_patches(
        case["gt_dirs"],
        downsample=downsample,
        mask_kwargs=mask_kwargs,
        return_coverage=True,
    )
    print(f"[{case_id}] Stitching Pred DAB mask...", flush=True)
    pred_mask, pred_coverage = stitch_dab_mask_from_patches(
        case["pred_dirs"],
        downsample=downsample,
        mask_kwargs=mask_kwargs,
        return_coverage=True,
    )
    print(f"[{case_id}] Computing metrics...", flush=True)

    valid_coverage = np.logical_and(gt_coverage, pred_coverage)
    gt_mask &= valid_coverage
    pred_mask &= valid_coverage
    dice, iou = dice_iou(pred_mask, gt_mask, dilate_radius=dilate_radius)
    boundary = boundary_f1(pred_mask, gt_mask, tolerance=boundary_tol)
    pixel_metrics = _pixel_classification_metrics(pred_mask, gt_mask, valid_coverage)

    gt_regions = extract_regions(gt_mask)
    pred_regions = extract_regions(pred_mask)
    matches, distances, ious = match_nodules(pred_regions, gt_regions, max_distance, iou_threshold)

    tp = len(matches)
    pred_count = len(pred_regions)
    gt_count = len(gt_regions)
    precision = float(tp / pred_count) if pred_count else 0.0
    recall = float(tp / gt_count) if gt_count else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    centroid_err = float(np.mean(distances)) if distances else float("nan")

    metrics_row = {
        "case_id": case_id,
        "dice": dice,
        "iou": iou,
        "boundary_f1": boundary,
        **pixel_metrics,
        "evaluation_coverage_ratio": float(np.mean(valid_coverage)),
        "evaluated_pixel_count": int(valid_coverage.sum()),
        "nodule_precision": precision,
        "nodule_recall": recall,
        "nodule_f1": f1,
        "centroid_error": centroid_err,
        "num_pred_nodules": pred_count,
        "num_gt_nodules": gt_count,
    }

    case_morph_rows = []
    for (pred_idx, gt_idx), dist, iou_val in zip(matches, distances, ious):
        pred_feat = region_features(pred_regions[pred_idx])
        gt_feat = region_features(gt_regions[gt_idx])
        case_morph_rows.append({
            "case_id": case_id,
            "pred_label": pred_regions[pred_idx].label,
            "gt_label": gt_regions[gt_idx].label,
            "centroid_distance": dist,
            "iou": iou_val,
            **{f"{k}_gt": v for k, v in gt_feat.items()},
            **{f"{k}_pred": v for k, v in pred_feat.items()},
            **{f"{k}_abs_err": abs(pred_feat[k] - gt_feat[k]) for k in gt_feat.keys()},
        })

    case_pr_count_rows = []
    if pr_thresholds:
        threshold_matches = match_nodules_for_thresholds(pred_regions, gt_regions, pr_thresholds, iou_threshold)
        for thr, (matches_thr, _, _) in threshold_matches.items():
            case_pr_count_rows.append({
                "case_id": case_id,
                "threshold": thr,
                "tp": len(matches_thr),
                "pred": pred_count,
                "gt": gt_count,
            })

    elapsed = time.perf_counter() - start_time
    return case_id, metrics_row, case_morph_rows, case_pr_count_rows, elapsed


def evaluate_region_level(
    gt_root: str,
    pred_root: str,
    output_dir: str,
    gt_subdirs: List[str] | None,
    pred_subdirs: List[str] | None,
    case_ids: List[str] | None,
    downsample: int,
    dilate_radius: int,
    boundary_tol: int,
    max_distance: float,
    iou_threshold: float,
    mask_kwargs: dict,
    pr_thresholds: List[float],
    resume: bool,
    num_workers: int,
) -> None:
    case_dirs = collect_case_dirs(gt_root, pred_root, gt_subdirs, pred_subdirs, case_ids)
    if not case_dirs:
        raise FileNotFoundError("No matching case folders found between GT and prediction roots")

    os.makedirs(output_dir, exist_ok=True)

    # Scale pixel-based parameters according to the downsample factor
    if downsample > 1:
        orig_max_dist = max_distance
        orig_tol = boundary_tol
        orig_rad = dilate_radius
        
        max_distance = max_distance / downsample
        boundary_tol = max(1, int(round(boundary_tol / downsample))) if boundary_tol > 0 else 0
        dilate_radius = max(1, int(round(dilate_radius / downsample))) if dilate_radius > 0 else 0
        if pr_thresholds:
            pr_thresholds = [t / downsample for t in pr_thresholds]
            
        print(f"Downsampling is active (factor {downsample}). Auto-scaled evaluation parameters:")
        print(f"  --max_distance: {orig_max_dist} -> {max_distance:.3f} px")
        print(f"  --boundary_tol: {orig_tol} -> {boundary_tol} px")
        print(f"  --dilate_radius: {orig_rad} -> {dilate_radius} px")
        if pr_thresholds:
            print(f"  --pr_thresholds: {', '.join(f'{t:.3f}' for t in pr_thresholds)} px", flush=True)

    if resume:
        completed_cases, metrics_rows, morph_rows, pr_count_rows = _load_case_outputs(output_dir, case_dirs)
        if completed_cases:
            print(f"Resuming region evaluation; found {len(completed_cases)} completed case(s).", flush=True)
            _write_region_outputs(output_dir, metrics_rows, morph_rows, pr_count_rows, pr_thresholds)
    else:
        completed_cases = set()
        metrics_rows = []
        morph_rows = []
        pr_count_rows = []

    total_cases = len(case_dirs)
    pending_cases = []
    for idx, case in enumerate(case_dirs, start=1):
        case_id = str(case["case_id"])
        if case_id in completed_cases:
            print(f"[{idx}/{total_cases}] Skipping completed case: {case_id}", flush=True)
        else:
            pending_cases.append((idx, case))

    def record_case_result(result: tuple[str, dict, List[dict], List[dict], float]) -> None:
        case_id, metrics_row, case_morph_rows, case_pr_count_rows, elapsed = result
        _write_case_outputs(output_dir, case_id, metrics_row, case_morph_rows, case_pr_count_rows)
        metrics_rows.append(metrics_row)
        morph_rows.extend(case_morph_rows)
        pr_count_rows.extend(case_pr_count_rows)
        _write_region_outputs(output_dir, metrics_rows, morph_rows, pr_count_rows, pr_thresholds)
        print(f"[{case_id}] Done in {elapsed:.1f}s", flush=True)

    workers = max(1, int(num_workers))
    if workers > 1 and len(pending_cases) > 1:
        workers = min(workers, len(pending_cases))
        print(f"Region multiprocessing enabled with {workers} worker(s).", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _evaluate_case_region,
                    case,
                    idx,
                    total_cases,
                    downsample,
                    dilate_radius,
                    boundary_tol,
                    max_distance,
                    iou_threshold,
                    mask_kwargs,
                    pr_thresholds,
                )
                for idx, case in pending_cases
            ]
            for future in as_completed(futures):
                record_case_result(future.result())
    else:
        for idx, case in pending_cases:
            record_case_result(_evaluate_case_region(
                case,
                idx,
                total_cases,
                downsample,
                dilate_radius,
                boundary_tol,
                max_distance,
                iou_threshold,
                mask_kwargs,
                pr_thresholds,
            ))

    _write_region_outputs(output_dir, metrics_rows, morph_rows, pr_count_rows, pr_thresholds)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Region-level evaluation using DAB masks")
    parser.add_argument("--gt_root", type=str, required=True, help="Root folder with GT patch subfolders")
    parser.add_argument("--pred_root", type=str, required=True, help="Root folder with predicted patch subfolders")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for CSV outputs")

    parser.add_argument("--gt_subdir", type=str, default=None, help="Optional comma-separated GT patch subdirs inside each case")
    parser.add_argument("--pred_subdir", type=str, default=None, help="Optional comma-separated pred patch subdirs inside each case")
    parser.add_argument("--case_ids", type=str, default=None, help="Comma-separated list of case IDs to evaluate")

    parser.add_argument("--downsample", type=int, default=2, help="Downsample factor for reconstruction")
    parser.add_argument("--dilate_radius", type=int, default=0, help="Mask dilation radius for Dice/IoU")
    parser.add_argument("--boundary_tol", type=int, default=2, help="Boundary tolerance in pixels")
    parser.add_argument("--max_distance", type=float, default=25.0, help="Max centroid distance for nodule matching")
    parser.add_argument("--iou_threshold", type=float, default=0.1, help="Min IoU for nodule matching")

    parser.add_argument("--dab_method", type=str, default="otsu", choices=["otsu", "fixed"], help="DAB mask threshold method")
    parser.add_argument("--dab_threshold", type=float, default=None, help="Fixed threshold for DAB if using --dab_method fixed")
    parser.add_argument("--dab_min_size", type=int, default=64, help="Min object size for DAB mask cleanup")
    parser.add_argument("--dab_hole_size", type=int, default=64, help="Max hole size to fill in DAB mask cleanup")
    parser.add_argument("--dab_morph_radius", type=int, default=1, help="Morphology radius for DAB mask cleanup")
    parser.add_argument("--dab_invert", action="store_true", help="Invert DAB mask after thresholding")

    parser.add_argument("--pr_thresholds", type=str, default=None, help="Comma-separated centroid thresholds for PR curve")
    parser.add_argument("--resume", action="store_true", help="Skip cases with completed per-case region outputs")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of case-level region workers")

    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    case_ids = [x.strip() for x in args.case_ids.split(",")] if args.case_ids else None
    pr_thresholds = _parse_list(args.pr_thresholds)
    gt_subdirs = _parse_subdirs(args.gt_subdir)
    pred_subdirs = _parse_subdirs(args.pred_subdir)
    mask_kwargs = {
        "method": args.dab_method,
        "threshold": args.dab_threshold,
        "min_size": args.dab_min_size,
        "hole_size": args.dab_hole_size,
        "morph_radius": args.dab_morph_radius,
        "invert": args.dab_invert,
    }
    evaluate_region_level(
        args.gt_root,
        args.pred_root,
        args.output_dir,
        gt_subdirs,
        pred_subdirs,
        case_ids,
        args.downsample,
        args.dilate_radius,
        args.boundary_tol,
        args.max_distance,
        args.iou_threshold,
        mask_kwargs,
        pr_thresholds,
        args.resume,
        args.num_workers,
    )
