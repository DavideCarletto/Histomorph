"""
pool_fold_predictions.py
=========================
Merges the per-fold pred_nodules.yaml files (written by 04_run_nodule_extraction.py,
one per fold under <wsi_root>/fold_N/pred_nodules.yaml) into a single YAML with all
patients pooled, so 05_wsi_eval.py can compute correlations (incl. B2R) over the full
test set instead of being capped at one fold's tiny n.

Usage:
    python scripts/eval/08_pool_fold_predictions.py \
        --wsi_root /path/to/eval_results/unistainnet_wsi_gtest/run_report_g2 \
        --output /path/to/eval_results/unistainnet_wsi_gtest/run_report_g2/pred_nodules_pooled.yaml
"""

import argparse
import glob
import os
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wsi_root", required=True, help="Root dir containing fold_*/pred_nodules.yaml")
    p.add_argument("--output", required=True, help="Path to write the pooled pred_nodules.yaml")
    args = p.parse_args()

    fold_yamls = sorted(glob.glob(os.path.join(args.wsi_root, "fold_*", "pred_nodules.yaml")))
    if not fold_yamls:
        raise SystemExit(f"No fold_*/pred_nodules.yaml found under {args.wsi_root}")

    pooled = {}
    for fy in fold_yamls:
        with open(fy) as f:
            data = yaml.safe_load(f) or {}
        for patient in data.get("patients", []):
            pid = patient["id"]
            if pid in pooled:
                print(f"Warning: patient {pid} present in multiple folds (last one wins): {fy}")
            pooled[pid] = patient
        print(f"{fy}: {len(data.get('patients', []))} patients")

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        yaml.dump({"patients": list(pooled.values())}, f, sort_keys=False)

    print(f"Pooled {len(pooled)} unique patients into {args.output}")


if __name__ == "__main__":
    main()
