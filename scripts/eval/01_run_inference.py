"""
Unified inference script for all models — generates IHC predictions on a dataset
split and saves patches. This uses a "load and generate" architecture identical to 
wsi_tile_processor.py.
"""

import argparse
import os
import re
import sys
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Callable

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

from src.dataloader.dataloader_complete import create_normal_dataloader
from src.dataloader.complete_dataset import HistologyCompletePatchDataset
from src.research.estimate.generate import setup_generator


_YX_RE = re.compile(r"_y(\d+)_x(\d+)", re.IGNORECASE)
_XY_RE = re.compile(r"_x(\d+)_y(\d+)", re.IGNORECASE)


def canonical_region_stem(filename: str, coordinate_scale: float) -> str:
    """Return an ``_xN_yN`` stem in the saved-patch coordinate frame."""
    stem = os.path.splitext(os.path.basename(str(filename)))[0]
    match = _YX_RE.search(stem)
    if match:
        y, x = int(match.group(1)), int(match.group(2))
    else:
        match = _XY_RE.search(stem)
        if not match:
            raise ValueError(f"Cannot parse _x/_y coordinates from patch name: {filename}")
        x, y = int(match.group(1)), int(match.group(2))

    x_out = int(round(x * coordinate_scale))
    y_out = int(round(y * coordinate_scale))
    return f"{stem[:match.start()]}_x{x_out}_y{y_out}{stem[match.end():]}"


def _batch_value(batch: dict, key: str, index: int):
    if key not in batch:
        raise KeyError(f"Inference batch is missing required metadata field: {key}")
    value = batch[key]
    if torch.is_tensor(value):
        value = value[index]
        return value.item() if value.numel() == 1 else value
    if isinstance(value, (list, tuple, np.ndarray)):
        return value[index]
    return value


# ---------------------------------------------------------------------------
# Core Processor
# ---------------------------------------------------------------------------

class BatchInferenceProcessor:
    """
    Unified inference processor. Takes a model-specific `generate` function,
    iterates through a dataloader, and saves outputs in a standard layout.
    """
    def __init__(
        self,
        dataloader,
        generate_fn: Callable[[np.ndarray], np.ndarray],
        output_dir: str,
        save_he: bool = True,
        save_gt: bool = True,
        coordinate_scale: float = 0.5,
    ):
        self.dataloader = dataloader
        self.generate_fn = generate_fn
        self.output_dir = output_dir
        self.save_he = save_he
        self.save_gt = save_gt
        self.coordinate_scale = float(coordinate_scale)
        if self.coordinate_scale <= 0:
            raise ValueError("coordinate_scale must be positive")

    def process(self):
        os.makedirs(self.output_dir, exist_ok=True)
        sample_idx = 0

        with torch.inference_mode():
            for batch in tqdm(self.dataloader, desc="Inference"):
                # CompleteDataset returns [0, 1] tensors. The model adapter owns
                # any model-specific normalization after this common uint8 step.
                img_he_t = batch["HE"].cpu()
                img_he_np = np.rint(
                    img_he_t.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0
                ).astype(np.uint8)
                
                # generate_fn expects (B, H, W, 3) uint8 and returns (B, H, W, 3) uint8
                img_ihc_pred_np = self.generate_fn(img_he_np)

                if not isinstance(img_ihc_pred_np, np.ndarray):
                    raise TypeError("generate_fn must return a NumPy array")
                if img_ihc_pred_np.shape != img_he_np.shape:
                    raise ValueError(
                        "generate_fn must preserve the input batch shape; "
                        f"input={img_he_np.shape}, output={img_ihc_pred_np.shape}"
                    )
                if img_ihc_pred_np.dtype != np.uint8:
                    raise TypeError(
                        f"generate_fn must return uint8 predictions; got {img_ihc_pred_np.dtype}"
                    )

                B = img_ihc_pred_np.shape[0]
                img_ihc_gt_t = batch.get("IHC")

                for i in range(B):
                    case_id = str(_batch_value(batch, "pair_id", i))
                    patch_name = str(_batch_value(batch, "patch_name", i))
                    is_stained = bool(_batch_value(batch, "is_stained", i))
                    category = "stained" if is_stained else "unstained"
                    region_stem = canonical_region_stem(
                        patch_name,
                        coordinate_scale=self.coordinate_scale,
                    )
                    filename_png = f"{case_id}__{category}__{region_stem}.png"

                    save_dir_pred = os.path.join(self.output_dir, case_id, "pred")
                    save_dir_he = os.path.join(self.output_dir, case_id, "he")
                    save_dir_ihc = os.path.join(self.output_dir, case_id, "ihc")

                    os.makedirs(save_dir_pred, exist_ok=True)
                    
                    Image.fromarray(img_ihc_pred_np[i]).save(os.path.join(save_dir_pred, filename_png))

                    if self.save_he:
                        os.makedirs(save_dir_he, exist_ok=True)
                        Image.fromarray(img_he_np[i]).save(os.path.join(save_dir_he, filename_png))

                    if self.save_gt and img_ihc_gt_t is not None:
                        os.makedirs(save_dir_ihc, exist_ok=True)
                        gt_np = np.rint(
                            img_ihc_gt_t[i]
                            .clamp(0.0, 1.0)
                            .permute(1, 2, 0)
                            .numpy()
                            * 255.0
                        ).astype(np.uint8)
                        Image.fromarray(gt_np).save(os.path.join(save_dir_ihc, filename_png))

                    sample_idx += 1

        print(f"\n✅ Inference complete. {sample_idx} patches saved to: {self.output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Unified Inference for all models")

    p.add_argument("--model", required=True,
                   help="Which model to use for inference (must be supported by setup_generator)")
    p.add_argument("--checkpoint", default=None,
                   help="Path to checkpoint directory (e.g. best_checkpoint)")
    p.add_argument("--dataset_root", required=True,
                   help="CompleteDataset root containing HE/, IHC/, and *_stats.csv")
    p.add_argument("--output_dir", required=True,
                   help="Where to save the predicted IHC patches")
    p.add_argument("--split", default="test",
                   help="Dataset split to run inference on (default: test)")
    p.add_argument("--fold_config", required=True,
                   help="Path to a fold config (e.g. yaml_configs/splits/fold_0.yaml) to load dataset splits.")

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument(
        "--dab_ratio_column",
        default="dab_ratio_512_tissue",
        help="HSV ratio column read from patches_v4 *_stats.csv files",
    )
    p.add_argument(
        "--dab_high_threshold",
        type=float,
        default=0.02,
        help="Stained label rule is ratio > threshold (default: 0.02)",
    )
    p.add_argument(
        "--coordinate_scale",
        type=float,
        default=0.5,
        help="Scale level-0 patch coordinates into the saved-patch frame",
    )
    p.add_argument(
        "--guidance_scale",
        type=float,
        default=1.0,
        help="UNIStainNet only: CFG scale. 1.0=legacy unconditional (null-class), >1.0 extrapolates toward the DAB-positive class",
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config path (used by SwinStainNet).",
    )

    return p.parse_args()


def main():
    args = parse_args()
    
    print(f"🔧 Loading {args.model.upper()} model using setup_generator...")
    
    # We pass checkpoint inside kwargs as required by setup_generator
    # Additional kwargs might be added here if needed by other models in the future
    kwargs = {}
    if args.checkpoint:
        kwargs["checkpoint"] = args.checkpoint
    if args.config:
        kwargs["config"] = args.config
    if args.model.strip().lower() == "unistainnet":
        kwargs["guidance_scale"] = args.guidance_scale

    generate_fn = setup_generator(args.model, **kwargs)

    print(f"📂 Building '{args.split}' dataloader from: {args.dataset_root}")
    
    dataloader = create_normal_dataloader(
        dataset_root=args.dataset_root,
        splits_config=args.fold_config,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        dataset_cls=HistologyCompletePatchDataset,
        dab_ratio_column=args.dab_ratio_column,
        dab_high_threshold=args.dab_high_threshold,
        require_dab_ratio_column=True,
    )

    print(f"   → {len(dataloader.dataset)} samples, {len(dataloader)} batches")

    processor = BatchInferenceProcessor(
        dataloader=dataloader,
        generate_fn=generate_fn,
        output_dir=args.output_dir,
        coordinate_scale=args.coordinate_scale,
    )
    processor.process()

if __name__ == "__main__":
    main()
