"""
02_full_eval.py
===============
Centralized evaluation script that calculates all patch and region metrics.

Requirements:
- Run 01_run_inference.py first.

Execution:
    python scripts/eval/02_full_eval.py --pred_root /scratch/eval_results/histdist_best
"""

import argparse
import json
import os
import sys
import subprocess
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

def run_command(cmd, desc=""):
    print(f"\n[{desc}]")
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"❌ {desc} failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print(f"✅ {desc} completed.")


def _git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _prepare_output(output_dir: Path, config: dict, resume_region: bool):
    """Prevent region resume with a different or unrecorded configuration."""
    config_path = output_dir / "evaluation_config.json"
    existing_files = list(output_dir.iterdir()) if output_dir.exists() else []
    if config_path.is_file():
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        if existing_config != config:
            raise RuntimeError(
                f"Evaluation configuration changed for {output_dir}. "
                "Use a new --output_dir; old per-case region metrics cannot be resumed."
            )
    elif existing_files:
        raise RuntimeError(
            f"Existing evaluation output has no provenance file: {output_dir}. "
            "Use a new --output_dir instead of mixing old and new metrics."
        )
    elif resume_region:
        raise RuntimeError("--resume_region requires an existing matching evaluation_config.json")

    output_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")





def main():
    p = argparse.ArgumentParser(description="Full Evaluation Pipeline (Patch, Region, FID)")
    p.add_argument("--pred_root", required=True, help="Root directory containing predictions (output of run_inference.py)")
    p.add_argument("--output_dir", default=None, help="Directory to save metrics (defaults to <pred_root>/metrics)")
    
    # Optional toggles
    p.add_argument("--skip_patch", action="store_true", help="Skip patch-level metric evaluation")
    p.add_argument("--skip_region", action="store_true", help="Skip region-level metric evaluation")
    p.add_argument("--skip_fid", action="store_true", help="Skip FID evaluation")
    p.add_argument(
        "--resume_region",
        action="store_true",
        help="Resume per-case region outputs only when evaluation_config.json matches exactly",
    )
    
    # Hardware
    p.add_argument("--num_workers", type=int, default=8, help="Number of workers for region evaluation")
    p.add_argument("--device", default="cuda", help="Device for FID calculation")
    p.add_argument("--dab_method", choices=["otsu", "fixed"], default="otsu")
    p.add_argument("--dab_threshold", type=float, default=None)
    p.add_argument("--dab_min_size", type=int, default=64)
    p.add_argument("--dab_hole_size", type=int, default=64)
    p.add_argument("--dab_morph_radius", type=int, default=1)
    p.add_argument("--region_downsample", type=int, default=2)
    p.add_argument("--region_dilate_radius", type=int, default=0)
    p.add_argument("--region_boundary_tol", type=int, default=2)
    p.add_argument("--region_max_distance", type=float, default=25.0)
    p.add_argument("--region_iou_threshold", type=float, default=0.1)
    p.add_argument("--region_pr_thresholds", default="10,25,50,100")
    p.add_argument("--coordinate_scale", type=float, default=0.5)
    p.add_argument("--patch_size", type=int, default=512)
    p.add_argument("--morph_bootstrap_iterations", type=int, default=10000)
    p.add_argument("--morph_bootstrap_seed", type=int, default=42)
    
    args = p.parse_args()
    
    pred_root = Path(args.pred_root)
    if not pred_root.exists():
        raise FileNotFoundError(f"Prediction root {pred_root} does not exist.")
        
    if args.dab_method == "fixed" and args.dab_threshold is None:
        raise ValueError("--dab_threshold is required when --dab_method fixed")
    if args.dab_method == "otsu" and args.dab_threshold is not None:
        raise ValueError("--dab_threshold is only valid with --dab_method fixed")
    if args.coordinate_scale <= 0 or args.region_downsample < 1:
        raise ValueError("coordinate_scale must be > 0 and region_downsample must be >= 1")
    if args.morph_bootstrap_iterations < 1:
        raise ValueError("morph_bootstrap_iterations must be >= 1")

    output_dir = Path(args.output_dir) if args.output_dir else pred_root / "metrics"
    config = {
        "schema_version": 1,
        "git_revision": _git_revision(),
        "dab_mask": {
            "color_space": "HED",
            "implementation": "skimage.color.rgb2hed, channel index 2",
            "method": args.dab_method,
            "threshold": args.dab_threshold,
            "otsu_scope": "independent_per_image_gt_and_prediction" if args.dab_method == "otsu" else None,
            "min_size_patch_px2": args.dab_min_size,
            "hole_size_patch_px2": args.dab_hole_size,
            "morph_radius_patch_px": args.dab_morph_radius,
        },
        "region": {
            "downsample": args.region_downsample,
            "dilate_radius_saved_patch_px": args.region_dilate_radius,
            "boundary_tolerance_saved_patch_px": args.region_boundary_tol,
            "max_centroid_distance_saved_patch_px": args.region_max_distance,
            "iou_threshold": args.region_iou_threshold,
            "pr_thresholds_saved_patch_px": args.region_pr_thresholds,
        },
        "coordinates": {
            "saved_patch_size_px": args.patch_size,
            "saved_over_source_coordinate_scale": args.coordinate_scale,
            "region_area_unit": "evaluation_pixel^2",
            "region_length_unit": "evaluation_pixel",
            "saved_patch_pixels_per_evaluation_pixel": args.region_downsample,
            "source_pixels_per_evaluation_pixel": args.region_downsample / args.coordinate_scale,
            "physical_units": "not available without MPP",
        },
        "morphology_ci": {
            "method": "patient_cluster_bootstrap",
            "iterations": args.morph_bootstrap_iterations,
            "seed": args.morph_bootstrap_seed,
        },
    }
    _prepare_output(output_dir, config, args.resume_region)
    

        
    patch_out = output_dir / "patch_metrics"
    patch_out.mkdir(parents=True, exist_ok=True)
    patch_summary_csv = patch_out / "patch_summary.csv"
    dab_args = [
        "--dab_method", args.dab_method,
        "--dab_min_size", str(args.dab_min_size),
        "--dab_hole_size", str(args.dab_hole_size),
        "--dab_morph_radius", str(args.dab_morph_radius),
    ]
    if args.dab_threshold is not None:
        dab_args.extend(["--dab_threshold", str(args.dab_threshold)])
    
    # ---------------------------------------------------------
    # 1. Patch Evaluation
    # ---------------------------------------------------------
    if not args.skip_patch:
        cmd = [
            sys.executable, "-m", "src.evaluation.patch.patch_evaluate",
            "--gt_dir", str(pred_root),
            "--pred_dir", str(pred_root),
            "--gt_subdir", "ihc",
            "--pred_subdir", "pred",
            "--output_csv", str(patch_out / "patch_metrics.csv"),
            "--summary_csv", str(patch_summary_csv),
            "--category_output_root", str(patch_out),
            *dab_args,
        ]
        run_command(cmd, "Patch-level Evaluation")
        
    # ---------------------------------------------------------
    # 2. Region Evaluation
    # ---------------------------------------------------------
    region_out = output_dir / "region_metrics"
    if not args.skip_region:
        region_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "src.evaluation.region.region_evaluate",
            "--gt_root", str(pred_root),  # run_inference puts IHC alongside pred in pred_root
            "--gt_subdir", "ihc",
            "--pred_root", str(pred_root),
            "--pred_subdir", "pred",
            "--output_dir", str(region_out),
            "--downsample", str(args.region_downsample),
            "--dilate_radius", str(args.region_dilate_radius),
            "--boundary_tol", str(args.region_boundary_tol),
            "--max_distance", str(args.region_max_distance),
            "--iou_threshold", str(args.region_iou_threshold),
            "--pr_thresholds", args.region_pr_thresholds,
            "--num_workers", str(args.num_workers),
            *dab_args,
        ]
        if args.resume_region:
            cmd.append("--resume")
        run_command(cmd, "Region-level Evaluation")
        morphology_csv = region_out / "morphology_metrics.csv"
        if morphology_csv.is_file():
            run_command(
                [
                    sys.executable,
                    "-m",
                    "src.evaluation.region.morphology_bootstrap",
                    "--input_csv",
                    str(morphology_csv),
                    "--output_csv",
                    str(region_out / "morphology_summary_patient_bootstrap.csv"),
                    "--iterations",
                    str(args.morph_bootstrap_iterations),
                    "--seed",
                    str(args.morph_bootstrap_seed),
                ],
                "Patient-cluster morphology confidence intervals",
            )
        else:
            print("No matched morphology components; bootstrap summary not applicable.")
        
    # ---------------------------------------------------------
    # 3. FID Evaluation
    # ---------------------------------------------------------
    if not args.skip_fid:
        cmd = [
            sys.executable, "-m", "src.evaluation.patch.patch_fid",
            "--gt_dir", str(pred_root),
            "--pred_dir", str(pred_root),
            "--gt_subdir", "ihc",
            "--pred_subdir", "pred",
            "--device", args.device
        ]
        # Append to summary CSV if patch evaluation already created it
        if patch_summary_csv.exists():
            cmd.extend(["--summary_csv", str(patch_summary_csv)])
            
        run_command(cmd, "FID Evaluation")
        
    print("\n🎉 All requested evaluations complete!")
    print(f"Metrics saved in: {output_dir}")

if __name__ == "__main__":
    main()
