"""
Entrypoint for the nodule extraction pipeline.

Pipeline:
    pseudo-IHC WSI -> DAB channel -> blob detection -> nodule extraction
"""

import os
import sys
import argparse
import dataclasses
import json
import glob
from datetime import datetime, timezone

# Add the repository root to the python path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

from src.research.estimate.extract_nodules import PipelineConfig, run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Extract nodules from pseudo-IHC WSIs")
    parser.add_argument(
        "input_path", 
        type=str, 
        help="Path to a single WSI or a directory of WSIs (searches recursively for .ome.tiff)"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default=None, 
        help="Directory to save overlay images and results. Defaults to input directory if not specified."
    )
    parser.add_argument("--working_level", type=int, default=2)
    parser.add_argument("--min_blob_area_um2", type=float, default=50000)
    parser.add_argument("--min_mean_dab", type=float, default=0.015)
    parser.add_argument("--dab_threshold", type=float, default=0.015)
    parser.add_argument("--method", type=str, default="hed", choices=["hed", "hsv"])
    parser.add_argument("--morph_disk_radius", type=int, default=2)
    
    args = parser.parse_args()
    cfg = PipelineConfig(
        working_level=args.working_level,
        min_blob_area_um2=args.min_blob_area_um2,
        min_mean_dab=args.min_mean_dab,
        dab_threshold=args.dab_threshold,
        morph_disk_radius=args.morph_disk_radius,
        method=args.method,
    )
    output_root = args.output_dir or (
        args.input_path if os.path.isdir(args.input_path) else os.path.dirname(args.input_path) or "."
    )
    os.makedirs(output_root, exist_ok=True)
    
    if os.path.isdir(args.input_path):
        wsi_paths = []
        for ext in ("*.tiff", "*.tif", "*.ndpi", "*.ome.tiff"):
            wsi_paths.extend(glob.glob(os.path.join(args.input_path, "**", ext), recursive=True))
            
        # Deduplicate paths (since *.tiff and *.ome.tiff overlap)
        wsi_paths = sorted(set(wsi_paths))
        if not wsi_paths:
            raise FileNotFoundError(f"No WSI files found under {args.input_path}")
            
        print(f"Found {len(wsi_paths)} WSIs in {args.input_path}")
        
        patient_nodules = {}
        slide_provenance = []
        for p in wsi_paths:
            print(f"Processing: {p}")
            res = run_pipeline(p, cfg=cfg, out_dir=args.output_dir)
            slide_provenance.append({
                "path": os.path.abspath(p),
                "n_nodules": int(res["n_nodules"]),
                **res["slide_metadata"],
            })
            
            # Extract patient ID from the slide filename
            # Supports both "<PATIENT_ID>__<SECTION>..." (e.g. CASE001__1A.ADR.H&E.ome.tiff)
            # and legacy underscore-delimited 3-part prefixes.
            filename = os.path.basename(p)
            if "__" in filename:
                patient_id = filename.split("__", 1)[0].rstrip(".")
            else:
                parts = filename.split('_')
                if len(parts) >= 3:
                    patient_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
                else:
                    patient_id = filename
                
            if patient_id not in patient_nodules:
                patient_nodules[patient_id] = []
                
            patient_nodules[patient_id].extend(res["nodules"])
            
        # Group and compute metrics
        output_yaml = {"patients": []}
        for pid, nodules in patient_nodules.items():
            # Sort all nodules for this patient by size_mm
            nodules.sort(key=lambda n: n["size_mm"], reverse=True)
            
            n1 = nodules[0]["size_mm"] if len(nodules) > 0 else None
            n2 = nodules[1]["size_mm"] if len(nodules) > 1 else None
            b2r = (n1 / n2) if n1 and n2 and n2 > 0 else None
            
            output_yaml["patients"].append({
                "id": pid,
                "pred": {
                    "nodule_1": float(n1) if n1 is not None else None,
                    "nodule_2": float(n2) if n2 is not None else None,
                    "b2r": float(b2r) if b2r is not None else None
                }
            })
            
        import yaml
        out_yaml_path = os.path.join(output_root, "pred_nodules.yaml")
        with open(out_yaml_path, 'w') as f:
            yaml.dump(output_yaml, f, sort_keys=False)

        provenance = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_root": os.path.abspath(args.input_path),
            "dab_mask": "skimage rgb2hed DAB channel > fixed threshold",
            "size_mm": "Feret diameter * working pixel size / 1000",
            "config": dataclasses.asdict(cfg),
            "slides": slide_provenance,
        }
        config_path = os.path.join(output_root, "nodule_extraction_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(provenance, f, indent=2, sort_keys=True)
            
        print(f"✅ Patient-level predictions saved to: {out_yaml_path}")
        
    else:
        print(f"Processing: {args.input_path}")
        res = run_pipeline(args.input_path, cfg=cfg, out_dir=args.output_dir)
        print(res)


if __name__ == "__main__":
    main()
