"""
WSI inference script — iterates over a directory of WSIs and runs the chosen model
using wsi_tile_processor.py to generate pyramidal OME-TIFF predictions.

Optionally takes a split config (e.g. fold_0.yaml) and a split (e.g. test) 
to only process specific patients.
"""

import argparse
import os
import sys
import glob
import yaml
from pathlib import Path
from typing import List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

from src.research.estimate.generate import setup_generator
from src.research.estimate.wsi_tile_processor import process_wsi_to_ome_tiff


def get_patients_from_fold(fold_config: str, split: str) -> List[str]:
    """Reads a split YAML config and returns the list of patient/case IDs for the given split."""
    if not os.path.exists(fold_config):
        raise FileNotFoundError(f"Config file not found: {fold_config}")
    
    with open(fold_config, 'r') as f:
        data = yaml.safe_load(f)
        
    if split not in data:
        raise ValueError(f"Split '{split}' not found in {fold_config}. Available: {list(data.keys())}")
        
    return data[split]


def find_he_wsi(case_dir: str) -> str:
    """
    Find the H&E OME-TIFF in the case directory.
    Matches the pattern: *H&E*.ome.tiff or similar.
    """
    # Look for H&E files
    pattern = os.path.join(case_dir, "*H&E*.ome.tiff")
    matches = glob.glob(pattern)
    
    if not matches:
        # Fallback to just .ome.tiff if there's only one, or try another case
        all_tiffs = glob.glob(os.path.join(case_dir, "*.ome.tiff"))
        for tiff in all_tiffs:
            if "HE" in tiff.upper() or "H&E" in tiff.upper() or "H_E" in tiff.upper():
                return tiff
        # If absolutely no H&E indicator but there's a tiff, we can guess (risky)
        # Let's just return None to be safe
        return None
        
    return matches[0]


def main():
    p = argparse.ArgumentParser(description="WSI Inference for all models")
    p.add_argument("--model", required=True, help="Model name (e.g. histdist, identity)")
    p.add_argument("--checkpoint", default=None, help="Path to checkpoint directory")
    p.add_argument("--wsi_dir", required=True, help="Directory containing case subdirectories with WSIs")
    p.add_argument("--output_dir", required=True, help="Directory to save the predicted OME-TIFFs")
    
    # Filtering
    p.add_argument("--fold_config", default=None, help="Optional path to a fold config (e.g. yaml_configs/splits/fold_0.yaml)")
    p.add_argument("--split", default="test", help="Split to extract from fold_config (default: test)")
    
    # WSI Processing Params
    p.add_argument("--level", type=int, default=0, help="Pyramid level to process")
    p.add_argument("--tile_size", type=int, default=512)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--backend", default="tifffile", choices=["openslide", "tifffile", "auto"])
    
    # Specific to generating predictions
    p.add_argument("--phikon_cache_dir", default=None, help="Used for HistDiST embeddings")
    p.add_argument("--guidance_scale", type=float, default=1.0,
                   help="UNIStainNet only: CFG scale. 1.0=legacy unconditional (null-class), >1.0 extrapolates toward the DAB-positive class")
    p.add_argument("--config", type=str, default=None,
                   help="Optional YAML config path (used by SwinStainNet).")
    
    # Parallelism within a single fold
    p.add_argument("--start", type=int, default=None, help="First case index to process (inclusive, 0-based). Default: 0.")
    p.add_argument("--end", type=int, default=None, help="Last case index to process (exclusive, 0-based). Default: all.")
    
    args = p.parse_args()

    # 1. Setup the generator using the central factory
    print(f"🔧 Loading {args.model.upper()} model using setup_generator...", flush=True)
    kwargs = {}
    if args.checkpoint:
        kwargs["checkpoint"] = args.checkpoint
    if args.config:
        kwargs["config"] = args.config
    if args.phikon_cache_dir:
        kwargs["phikon_cache_dir"] = args.phikon_cache_dir
    if args.model.strip().lower() == "unistainnet":
        kwargs["guidance_scale"] = args.guidance_scale

    generate_fn = setup_generator(args.model, **kwargs)
    
    # 2. Determine which cases to process
    if args.fold_config:
        print(f"📄 Loading cases from {args.fold_config} (split: {args.split})", flush=True)
        valid_cases = set(get_patients_from_fold(args.fold_config, args.split))
    else:
        valid_cases = None
        print("📄 No fold_config provided. Processing all cases in wsi_dir.", flush=True)
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 3. Collect and sort cases (sorted for deterministic ordering across parallel jobs)
    all_dirs = sorted(d for d in os.listdir(args.wsi_dir) if os.path.isdir(os.path.join(args.wsi_dir, d)))
    cases_to_process = []
    
    for case_id in all_dirs:
        if valid_cases is not None and case_id not in valid_cases:
            continue
            
        case_dir = os.path.join(args.wsi_dir, case_id)
        wsi_path = find_he_wsi(case_dir)
        
        if wsi_path:
            cases_to_process.append((case_id, wsi_path))
        else:
            print(f"⚠️  Could not find an H&E .ome.tiff for case: {case_id}", flush=True)
            
    if not cases_to_process:
        print("❌ No cases found to process.", flush=True)
        return

    # 4. Slice for intra-fold parallelism (--start / --end)
    total_cases = len(cases_to_process)
    start_idx = args.start if args.start is not None else 0
    end_idx = args.end if args.end is not None else total_cases
    cases_to_process = cases_to_process[start_idx:end_idx]

    print(f"🚀 Processing cases {start_idx}–{end_idx - 1} ({len(cases_to_process)} of {total_cases} total).", flush=True)
    
    # 5. Process each case
    for idx, (case_id, wsi_path) in enumerate(cases_to_process, 1):
        print(f"\n[{idx}/{len(cases_to_process)}] Processing case: {case_id}", flush=True)
        
        # Output will be something like output_dir/case_id/case_id_predicted_IHC.ome.tiff
        case_out_dir = os.path.join(args.output_dir, case_id)
        os.makedirs(case_out_dir, exist_ok=True)
        
        out_tiff_path = os.path.join(case_out_dir, f"{case_id}_pred_IHC.ome.tiff")
        
        if os.path.exists(out_tiff_path):
            print(f"⏭️  Output already exists, skipping: {out_tiff_path}", flush=True)
            continue
            
        print(f"  Input:  {wsi_path}", flush=True)
        print(f"  Output: {out_tiff_path}", flush=True)
        
        process_wsi_to_ome_tiff(
            wsi_path=wsi_path,
            tiff_path=out_tiff_path,
            level=args.level,
            tile_size=args.tile_size,
            stride=args.stride,
            generate=generate_fn,
            batch_size=args.batch_size,
            backend=args.backend,
            verbose=True
        )
        
    print("\n✅ All cases processed successfully.", flush=True)

if __name__ == "__main__":
    main()
