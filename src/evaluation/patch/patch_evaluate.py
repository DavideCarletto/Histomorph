from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List

import numpy as np
from tqdm import tqdm

try:
    from .file_discovery import shared_filenames
    from .patch_metrics import compute_patch_metrics, load_rgb
    from .patch_features import compute_dab_mask_metrics, compute_dab_stats
    from ..common.summary import summarize_rows, write_summary_csv
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from file_discovery import shared_filenames
    from patch_metrics import compute_patch_metrics, load_rgb
    from patch_features import compute_dab_mask_metrics, compute_dab_stats
    from common.summary import summarize_rows, write_summary_csv


PATCH_FIELDNAMES = [
    "filename",
    "case_id",
    "category",
    "mae",
    "rmse",
    "psnr",
    "ssim",
    "scm",
    "pearson_rgb",
    "pearson_dab",
    "dab_mean_gt",
    "dab_mean_pred",
    "dab_pos_ratio_gt",
    "dab_pos_ratio_pred",
    "dab_mask_precision",
    "dab_mask_recall",
    "dab_mask_f1",
    "dab_mask_iou",
    "dab_false_positive_rate",
    "dab_false_discovery_rate",
    "dab_positive_overcall",
]

EVALUATION_CATEGORIES = (
    "stained",
    "unstained",
    "dab_high",
    "dab_mid",
    "dab_low",
)


def _parse_flat_name(name: str) -> tuple[str, str]:
    for category in EVALUATION_CATEGORIES:
        marker = f"__{category}__"
        if marker in name:
            return name.split(marker, 1)[0], category
    return "", ""


def _write_patch_csv(output_csv: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PATCH_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _write_category_outputs(category_output_root: str, rows: List[dict]) -> None:
    for category in EVALUATION_CATEGORIES:
        category_rows = [row for row in rows if row.get("category") == category]
        output_dir = os.path.join(category_output_root, category)
        _write_patch_csv(os.path.join(output_dir, "patch_metrics.csv"), category_rows)
        write_summary_csv(os.path.join(output_dir, "patch_summary.csv"), summarize_rows(category_rows))


def _process_patch_helper(paths_tuple: tuple, gt_dir: str, pred_dir: str, dab_kwargs: dict) -> dict:
    gt_rel, pred_rel = paths_tuple
    gt_path = os.path.join(gt_dir, gt_rel)
    pred_path = os.path.join(pred_dir, pred_rel)
    name = os.path.basename(gt_rel)
    gt_rgb = load_rgb(gt_path)
    pred_rgb = load_rgb(pred_path)
    case_id, category = _parse_flat_name(name)
    metrics = compute_patch_metrics(gt_rgb, pred_rgb)
    dab_gt = compute_dab_stats(gt_rgb, dab_kwargs)
    dab_pred = compute_dab_stats(pred_rgb, dab_kwargs)
    dab_mask = compute_dab_mask_metrics(gt_rgb, pred_rgb, dab_kwargs)

    return {
        "filename": name,
        "case_id": case_id,
        "category": category,
        **metrics,
        "dab_mean_gt": dab_gt["dab_mean"],
        "dab_mean_pred": dab_pred["dab_mean"],
        "dab_pos_ratio_gt": dab_gt["dab_pos_ratio"],
        "dab_pos_ratio_pred": dab_pred["dab_pos_ratio"],
        **dab_mask,
    }


def evaluate_patch_dir(
    gt_dir: str,
    pred_dir: str,
    output_csv: str,
    limit: int | None,
    seed: int,
    summary_csv: str | None,
    dab_kwargs: dict,
    filename_contains: str | None = None,
    category_output_root: str | None = None,
    gt_subdir: str | None = None,
    pred_subdir: str | None = None,
) -> None:
    exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    shared = shared_filenames(
        gt_dir,
        pred_dir,
        exts,
        gt_filter=gt_subdir,
        pred_filter=pred_subdir,
    )
    if filename_contains:
        shared = [
            paths
            for paths in shared
            if filename_contains in paths[0] or filename_contains in paths[1]
        ]
    if not shared:
        suffix = f" containing '{filename_contains}'" if filename_contains else ""
        raise FileNotFoundError(f"No shared patch filenames between GT and prediction{suffix}.")

    if limit is not None and limit > 0 and limit < len(shared):
        rng = np.random.default_rng(seed)
        shared = list(shared)
        rng.shuffle(shared)
        shared = shared[:limit]

    rows = []

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=PATCH_FIELDNAMES,
        )
        writer.writeheader()

        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(_process_patch_helper, name, gt_dir, pred_dir, dab_kwargs)
                for name in shared
            ]
            for future in tqdm(as_completed(futures), total=len(shared), desc="Evaluating patches"):
                row = future.result()
                writer.writerow(row)
                rows.append(row)

    if summary_csv:
        summary = summarize_rows(rows)
        os.makedirs(os.path.dirname(summary_csv) or ".", exist_ok=True)
        write_summary_csv(summary_csv, summary)
    if category_output_root:
        _write_category_outputs(category_output_root, rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch-level evaluation between GT and predicted IHC patches")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory with GT IHC patches")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with predicted IHC patches")
    parser.add_argument("--gt_subdir", type=str, default=None, help="Filter GT files by this subdirectory name (e.g. 'ihc')")
    parser.add_argument("--pred_subdir", type=str, default=None, help="Filter PRED files by this subdirectory name (e.g. 'pred')")
    parser.add_argument("--output_csv", type=str, required=True, help="Path to output CSV file")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of patches evaluated")
    parser.add_argument("--seed", type=int, default=123, help="Random seed used for sampling when --limit is set")
    parser.add_argument("--summary_csv", type=str, default=None, help="Optional summary CSV output path")
    parser.add_argument("--filename_contains", type=str, default=None, help="Only evaluate shared filenames containing this text")
    parser.add_argument(
        "--category_output_root",
        type=str,
        default=None,
        help="Optional root where stained/unstained patch CSVs are written from the same pass",
    )

    parser.add_argument("--dab_method", type=str, default="otsu", choices=["otsu", "fixed"], help="DAB mask threshold method")
    parser.add_argument("--dab_threshold", type=float, default=None, help="Fixed threshold for DAB if using --dab_method fixed")
    parser.add_argument("--dab_min_size", type=int, default=64, help="Min object size for DAB mask cleanup")
    parser.add_argument("--dab_hole_size", type=int, default=64, help="Max hole size to fill in DAB mask cleanup")
    parser.add_argument("--dab_morph_radius", type=int, default=1, help="Morphology radius for DAB mask cleanup")
    parser.add_argument("--dab_invert", action="store_true", help="Invert DAB mask after thresholding")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    dab_kwargs = {
        "method": args.dab_method,
        "threshold": args.dab_threshold,
        "min_size": args.dab_min_size,
        "hole_size": args.dab_hole_size,
        "morph_radius": args.dab_morph_radius,
        "invert": args.dab_invert,
    }
    evaluate_patch_dir(
        args.gt_dir,
        args.pred_dir,
        args.output_csv,
        args.limit,
        args.seed,
        args.summary_csv,
        dab_kwargs,
        args.filename_contains,
        args.category_output_root,
        args.gt_subdir,
        args.pred_subdir,
    )
