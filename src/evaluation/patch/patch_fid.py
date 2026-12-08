import argparse
import csv
import os
import sys
from typing import List

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

try:
    from torchmetrics.image.fid import FrechetInceptionDistance
except ImportError:
    print("Error: torchmetrics is required. Install with: pip install torchmetrics")
    sys.exit(1)


class ImageDirectoryDataset(Dataset):
    def __init__(self, gt_dir: str, pred_dir: str, filenames: List[tuple]):
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.filenames = filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        gt_rel, pred_rel = self.filenames[idx]
        gt_path = os.path.join(self.gt_dir, gt_rel)
        pred_path = os.path.join(self.pred_dir, pred_rel)
        
        # Load images as RGB PIL, then convert to Tensor [3, H, W] of type uint8
        # torchmetrics FID expects uint8 images in [0, 255]
        gt_img = Image.open(gt_path).convert("RGB")
        pred_img = Image.open(pred_path).convert("RGB")
        
        gt_tensor = torch.from_numpy(np.array(gt_img)).permute(2, 0, 1)
        pred_tensor = torch.from_numpy(np.array(pred_img)).permute(2, 0, 1)
        
        return gt_tensor, pred_tensor


try:
    from .file_discovery import shared_filenames
except ImportError:
    sys.path.append(os.path.abspath(os.path.dirname(__file__)))
    from file_discovery import shared_filenames


def update_summary_csv(csv_path: str, metric_name: str, metric_value: float, n: int):
    rows = []
    updated = False
    
    if os.path.isfile(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            for row in reader:
                if row["metric"] == metric_name:
                    row["mean"] = str(metric_value)
                    row["std"] = "0.0"
                    row["ci95"] = "0.0"
                    row["n"] = str(n)
                    updated = True
                rows.append(row)
    else:
        fieldnames = ["metric", "mean", "std", "ci95", "n"]

    if not updated:
        rows.append({
            "metric": metric_name,
            "mean": str(metric_value),
            "std": "0.0",
            "ci95": "0.0",
            "n": str(n)
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate FID for IHC patches on GPU")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory with GT IHC patches")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with predicted IHC patches")
    parser.add_argument("--gt_subdir", type=str, default=None, help="Filter GT files by this subdirectory name (e.g. 'ihc')")
    parser.add_argument("--pred_subdir", type=str, default=None, help="Filter PRED files by this subdirectory name (e.g. 'pred')")
    parser.add_argument("--summary_csv", type=str, default=None, help="Path to existing patch_summary.csv to update")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for FID calculation")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run FID on (e.g., cuda, cpu)")
    parser.add_argument("--filename_contains", type=str, default=None, help="Only evaluate filenames containing this string")
    
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    shared = shared_filenames(
        args.gt_dir,
        args.pred_dir,
        exts,
        args.gt_subdir,
        args.pred_subdir,
    )
    if args.filename_contains:
        shared = [tup for tup in shared if args.filename_contains in tup[0]]

    if not shared:
        print("No shared images found. Exiting.")
        sys.exit(1)

    print(f"Found {len(shared)} shared patches to evaluate.")

    dataset = ImageDirectoryDataset(args.gt_dir, args.pred_dir, shared)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # torchmetrics FID expects uint8 images or normalized float images.
    # By default, it normalizes internally if it receives uint8.
    fid = FrechetInceptionDistance(feature=2048, reset_real_features=False).to(device)

    print("Computing FID...")
    for gt_batch, pred_batch in tqdm(dataloader, desc="Extracting features"):
        gt_batch = gt_batch.to(device)
        pred_batch = pred_batch.to(device)
        
        # update real features
        fid.update(gt_batch, real=True)
        # update fake features
        fid.update(pred_batch, real=False)

    print("Calculating final Fréchet Inception Distance...")
    fid_value = fid.compute().item()
    print(f"FID: {fid_value:.4f}")

    if args.summary_csv:
        update_summary_csv(args.summary_csv, "fid", fid_value, len(shared))
        print(f"Updated {args.summary_csv} with FID metric.")


if __name__ == "__main__":
    main()
