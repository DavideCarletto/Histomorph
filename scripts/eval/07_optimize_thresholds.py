"""
Shared DAB threshold/extraction calibration script (all baselines).

Sweeps a (dab_threshold x min_mean_dab_ratio) grid for one or both DAB
extraction methods -- "hed" (Ruifrok deconvolution) and "hsv" (saturation
in the brown hue/value band) -- against WSI predictions already produced
by the model's WSI-inference step, and scores each combo by Pearson
correlation between predicted and pathologist-measured nodule_1 size
(the actual clinical ground truth, not a proxy).

Each WSI is read and DAB-extracted ONCE per method; every candidate
(threshold, min_mean_dab_ratio) combo just re-runs the cheap blob-detection
step on the cached DAB array, evaluated in parallel via a thread pool.

min_mean_dab defaults to dab_threshold (ratio=1.0), i.e. NOT swept independently:
it helps at patch level, but at WSI working_level (heavily downsampled)
resampling smooths true DAB-positive regions enough that an independently
swept min_mean_dab was tried and found not to move the needle -- so it's
pinned to the mask threshold by default. --min_mean_dab_ratios is still
there if someone wants to re-explore it, but that's opt-in, not the default.

No single "best" combo is auto-selected: Pearson r on a handful of matched
patients is noise, and blindly maximizing patient coverage can just mean
"the threshold is so loose it flags noise everywhere". Instead this prints
two leaderboards (by coverage, by correlation-among-covered) plus the full
grid as CSV, so a human picks with judgment -- exactly what a shared
calibration script for multiple people/baselines should do.

Usage:
    python scripts/eval/07_optimize_thresholds.py \
        --input_dir "$SCRATCH_FLASH/$USER/eval_results/unistainnet_wsi/<RUN_TAG>" \
        --gt_yaml additional_data/gt_nodules.yaml \
        --output_dir "$SCRATCH_FLASH/$USER/eval_results/unistainnet_wsi/<RUN_TAG>/threshold_search"

    # HED only, custom range, skip the ratio sweep (legacy single min_mean_dab):
    python scripts/eval/07_optimize_thresholds.py \
        --input_dir ... --gt_yaml ... --output_dir ... \
        --methods hed --min_thresh 0.006 --max_thresh 0.03 --steps 12 \
        --min_mean_dab_ratios 1.0
"""
import os
import sys
import time
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import argparse
import concurrent.futures
import copy
import glob

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.research.estimate.extract_nodules import (
    PipelineConfig,
    dab_channel,
    detect_blobs,
    load_slide,
    read_working_level,
)
from src.research.estimate.wsi_tile_processor import _get_mpp_with_source


def makedirs_retry(path, retries=5, base_delay=0.5):
    """os.makedirs with retry: concurrent mkdir under many worker threads can
    trigger transient 'Remote I/O error' on network filesystems (BeeGFS)."""
    for attempt in range(retries):
        try:
            os.makedirs(path, exist_ok=True)
            return
        except OSError as e:
            if attempt == retries - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))


def find_wsi_paths(input_dir: str, filename_contains: str) -> list[str]:
    paths = []
    for ext in ("*.ome.tiff", "*.tiff", "*.tif", "*.ndpi"):
        paths.extend(glob.glob(os.path.join(input_dir, "**", f"*{filename_contains}*{ext.lstrip('*')}"), recursive=True))
    return sorted(set(paths))


def patient_id_from_filename(path: str) -> str:
    name = os.path.basename(path)
    if "__" in name:
        return name.split("__", 1)[0].rstrip(".")
    parts = name.split("_")
    return f"{parts[0]}_{parts[1]}_{parts[2]}" if len(parts) >= 3 else name


def extract_features_for_combo(dab: np.ndarray, cfg: PipelineConfig, mpp: float, level_downsample: float):
    """Runs blob detection, returns n1, n2, b2r and nodule bboxes (level-0 scaled)."""
    blobs = detect_blobs(dab, cfg, mpp, level_downsample)

    nodules = []
    for blob in blobs:
        size_mm = blob["feret_diameter_max_px_working"] * (mpp * level_downsample) / 1000.0
        obb_level0 = blob["obb"] * level_downsample
        nodules.append({"size_mm": size_mm, "obb_level0": obb_level0})

    nodules.sort(key=lambda n: n["size_mm"], reverse=True)

    n1 = nodules[0]["size_mm"] if len(nodules) > 0 else None
    n2 = nodules[1]["size_mm"] if len(nodules) > 1 else None
    b2r = (n1 / n2) if n1 and n2 and n2 > 0 else None

    return n1, n2, b2r, nodules


def process_wsi(wsi_path: str, combos: list[tuple[float, float]], output_dir: str,
                 method: str, thumb_ratio: float, working_level: int,
                 min_blob_area_um2: float, morph_disk_radius: int,
                 filter_contained_blobs: bool = True):
    """
    Loads a WSI once, extracts the DAB array once, then evaluates every
    (dab_threshold, min_mean_dab_ratio) combo against the cached array via
    a thread pool. Overlay thumbnails are only drawn for `thumb_ratio`
    (one ratio, all thresholds) to keep PNG count sane across the full grid.
    """
    from PIL import ImageDraw

    slide = load_slide(wsi_path)
    results = {}
    try:
        mpp, _ = _get_mpp_with_source(slide)
        level_downsample = float(slide.level_downsamples[working_level])
        working_rgb = read_working_level(slide, working_level)

        thumb_max_side = 2000
        if hasattr(slide, "get_thumbnail"):
            base_thumb = slide.get_thumbnail((thumb_max_side, thumb_max_side)).convert("RGB")
        else:
            target_level = slide.level_count - 1
            for i, (w, h) in enumerate(slide.level_dimensions):
                if w <= thumb_max_side and h <= thumb_max_side:
                    target_level = i
                    break
            dims = slide.level_dimensions[target_level]
            base_thumb = slide.read_region((0, 0), target_level, dims).convert("RGB")
            base_thumb.thumbnail((thumb_max_side, thumb_max_side))

        base_w, _ = slide.level_dimensions[0]
        thumb_scale = base_thumb.size[0] / base_w

        if method == "hed":
            dab_img = dab_channel(working_rgb)
        elif method == "hsv":
            hsv = cv2.cvtColor(working_rgb, cv2.COLOR_RGB2HSV)
            # Hue: 0-30 and 170-179 (brown). Value: 20-220 (exclude black/white
            # artifacts). Saturation left unconstrained here -- that's the axis
            # being swept as the threshold.
            mask1 = cv2.inRange(hsv, np.array([0, 0, 20]), np.array([30, 255, 220]))
            mask2 = cv2.inRange(hsv, np.array([170, 0, 20]), np.array([179, 255, 220]))
            valid_hue_val = (mask1 | mask2) > 0
            sat = hsv[..., 1].astype(np.float32) / 255.0
            dab_img = sat * valid_hue_val
        else:
            raise ValueError(f"Unknown method {method}")

        patient_id = patient_id_from_filename(wsi_path)

        def evaluate_combo(combo):
            t, ratio = combo
            local_cfg = PipelineConfig(
                working_level=working_level,
                min_blob_area_um2=min_blob_area_um2,
                min_mean_dab=t * ratio,
                dab_threshold=t,
                morph_disk_radius=morph_disk_radius,
                method=method,
                filter_contained_blobs=filter_contained_blobs,
            )
            n1, n2, b2r, nodules = extract_features_for_combo(dab_img, local_cfg, mpp, level_downsample)

            if ratio == thumb_ratio:
                draw_img = base_thumb.copy()
                draw = ImageDraw.Draw(draw_img)
                for nodule in nodules:
                    obb_scaled = nodule["obb_level0"] * thumb_scale
                    obb_poly = [tuple(pt) for pt in obb_scaled]
                    draw.polygon(obb_poly, outline=(0, 255, 0), width=3)

                thresh_dir = os.path.join(output_dir, f"thumbnails_by_thresh_{method}", f"thresh_{t:.4f}")
                makedirs_retry(thresh_dir)
                draw_img.save(os.path.join(thresh_dir, f"{patient_id}_overlay.png"))

                wsi_dir = os.path.join(output_dir, f"thumbnails_by_wsi_{method}", patient_id)
                makedirs_retry(wsi_dir)
                draw_img.save(os.path.join(wsi_dir, f"thresh_{t:.4f}_overlay.png"))

            return combo, {"nodule_1": n1, "nodule_2": n2, "b2r": b2r}

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            future_to_combo = {executor.submit(evaluate_combo, c): c for c in combos}
            for future in concurrent.futures.as_completed(future_to_combo):
                combo, res = future.result()
                results[combo] = res
    finally:
        slide.close()

    return patient_id, results


def evaluate_grid(all_results: dict, gt_yaml_path: str) -> pd.DataFrame:
    """Scores every (threshold, min_mean_dab_ratio) combo against ground truth."""
    with open(gt_yaml_path) as f:
        gt_data = yaml.safe_load(f)
    gt_patients = {p["id"]: p.get("gt", p) for p in gt_data.get("patients", [])}

    first_patient_results = list(all_results.values())[0]
    combos = list(first_patient_results.keys())

    rows = []
    for combo in combos:
        t, ratio = combo
        n1_gt, n1_pred = [], []
        for pid, res in all_results.items():
            if pid not in gt_patients:
                continue
            p_gt = gt_patients[pid]
            p_pred = res[combo]
            if p_gt.get("nodule_1") is not None and p_pred.get("nodule_1") is not None:
                n1_gt.append(p_gt["nodule_1"])
                n1_pred.append(p_pred["nodule_1"])

        row = {
            "dab_threshold": t,
            "min_mean_dab_ratio": ratio,
            "min_mean_dab": t * ratio,
            "n_samples": len(n1_gt),
            "n1_pearson": None,
            "n1_p_val": None,
            "n1_mae": None,
            "n1_mean_pred": None,
        }
        if len(n1_gt) > 1 and np.std(n1_pred) > 0:
            pearson, p_val = stats.pearsonr(n1_gt, n1_pred)
            row["n1_pearson"] = float(pearson)
            row["n1_p_val"] = float(p_val)
            row["n1_mae"] = float(np.mean(np.abs(np.array(n1_gt) - np.array(n1_pred))))
            row["n1_mean_pred"] = float(np.mean(n1_pred))
        rows.append(row)

    return pd.DataFrame(rows)


def print_leaderboards(metrics_df: pd.DataFrame, method: str, min_n: int, top_k: int = 10):
    print(f"\n--- {method.upper()}: top {top_k} by patient coverage (n_samples) ---")
    by_coverage = metrics_df.sort_values(["n_samples", "n1_pearson"], ascending=[False, False]).head(top_k)
    print(by_coverage.to_string(index=False))

    scored = metrics_df[metrics_df["n1_pearson"].notna()]
    reliable = scored[scored["n_samples"] >= min_n]
    if reliable.empty:
        print(f"\nWARNING [{method.upper()}]: no combo reached --min_n={min_n} matched patients "
              f"(best coverage: n={int(metrics_df['n_samples'].max())}). Pearson r below this floor "
              f"is not reliable -- do not pick a combo by r alone here, look at the coverage table above.")
    else:
        print(f"\n--- {method.upper()}: top {top_k} by Pearson r (only combos with n_samples>={min_n}) ---")
        by_corr = reliable.sort_values("n1_pearson", ascending=False).head(top_k)
        print(by_corr.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", required=True, help="Dir with predicted WSIs")
    parser.add_argument("--gt_yaml", required=True, help="Path to GT YAML")
    parser.add_argument("--output_dir", required=True, help="Where to save CSVs + overlay thumbnails")
    parser.add_argument("--methods", default="hed,hsv", help="Comma-separated: hed, hsv, or both")
    parser.add_argument("--filename_contains", default="_pred_IHC",
                         help="Only WSI files whose name contains this substring are used")
    parser.add_argument("--working_level", type=int, default=2)
    parser.add_argument("--min_blob_area_um2", type=float, default=50000)
    parser.add_argument("--morph_disk_radius", type=int, default=2)
    parser.add_argument("--min_mean_dab_ratios", default="1.0",
                         help="min_mean_dab is expressed as ratio * dab_threshold. Default 1.0 matches "
                              "the pipeline default (min_mean_dab == dab_threshold, i.e. not swept) -- "
                              "sweeping this independently was tried at WSI level and found not to help "
                              "(unlike at patch level), so it's fixed here by default. Pass e.g. "
                              "'0.5,0.75,1.0' only if you explicitly want to re-explore it.")
    parser.add_argument("--thumb_min_mean_dab_ratio", type=float, default=1.0,
                         help="Which ratio's overlays get drawn/saved (one ratio, all thresholds) -- "
                              "keeps thumbnail count sane across the full grid.")
    parser.add_argument("--min_thresh", type=float, default=0.005, help="HED sweep lower bound")
    parser.add_argument("--max_thresh", type=float, default=0.050, help="HED sweep upper bound")
    parser.add_argument("--steps", type=int, default=19, help="HED sweep step count")
    parser.add_argument("--hsv_min_thresh", type=float, default=0.05, help="HSV sweep lower bound")
    parser.add_argument("--hsv_max_thresh", type=float, default=0.25, help="HSV sweep upper bound")
    parser.add_argument("--hsv_steps", type=int, default=21, help="HSV sweep step count")
    parser.add_argument("--min_n", type=int, default=8,
                         help="Reporting floor: combos with fewer matched patients are shown in the "
                              "coverage leaderboard but excluded from the correlation leaderboard.")
    parser.add_argument("--no_filter_contained_blobs", action="store_true",
                         help="Disable the 'drop blobs whose bbox sits entirely inside another blob's "
                              "bbox' filter (on by default, matches the production pipeline). Use this "
                              "only to A/B-test whether that filter is hurting a given baseline.")
    args = parser.parse_args()
    makedirs_retry(args.output_dir)

    wsi_paths = find_wsi_paths(args.input_dir, args.filename_contains)
    if not wsi_paths:
        raise SystemExit(f"No predicted WSIs found under {args.input_dir} (filename contains '{args.filename_contains}')")
    print(f"Found {len(wsi_paths)} predicted WSIs.")

    ratios = [float(r) for r in args.min_mean_dab_ratios.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]

    from tqdm import tqdm

    for method in methods:
        print(f"\n==========================================")
        print(f"Starting optimization for method: {method.upper()}")
        print(f"==========================================")

        if method == "hed":
            thresholds = np.linspace(args.min_thresh, args.max_thresh, args.steps)
        elif method == "hsv":
            thresholds = np.linspace(args.hsv_min_thresh, args.hsv_max_thresh, args.hsv_steps)
        else:
            raise SystemExit(f"Unknown method '{method}' (expected hed and/or hsv)")

        combos = [(float(t), r) for t in thresholds for r in ratios]
        print(f"Testing {len(thresholds)} thresholds x {len(ratios)} min_mean_dab ratios "
              f"= {len(combos)} combos for {method.upper()}")

        all_results = {}
        for p in tqdm(wsi_paths, desc=f"Processing WSIs ({method})"):
            pid, res = process_wsi(
                p, combos, args.output_dir, method=method,
                thumb_ratio=args.thumb_min_mean_dab_ratio,
                working_level=args.working_level,
                min_blob_area_um2=args.min_blob_area_um2,
                morph_disk_radius=args.morph_disk_radius,
                filter_contained_blobs=not args.no_filter_contained_blobs,
            )
            all_results[pid] = res

        print(f"Evaluating against ground truth for {method.upper()}...")
        metrics_df = evaluate_grid(all_results, args.gt_yaml)

        out_csv = os.path.join(args.output_dir, f"threshold_optimization_results_{method}.csv")
        metrics_df.to_csv(out_csv, index=False)
        print(f"Full grid ({len(metrics_df)} combos) saved to {out_csv}")

        print_leaderboards(metrics_df, method, args.min_n)


if __name__ == "__main__":
    main()
