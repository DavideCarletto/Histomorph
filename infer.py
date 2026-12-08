#!/usr/bin/env python3
"""
HistoMorph Unified Inference CLI
================================
Run virtual H&E -> CYP11B2 IHC staining using any of the 4 benchmarked models
(MCCL, UNIStainNet, SwinStainNet, HistDiST) on:
  - a single H&E image (.png, .jpg, .jpeg, .tif)
  - a directory of H&E tiles
  - a gigapixel Whole Slide Image (.svs, .ome.tiff, .ndpi, .mrxs)

Examples:
  # Single tile
  python infer.py --model unistainnet --checkpoint weights/unistainnet_fold0.pt \
      --input sample_he.png --output outputs/

  # Folder of tiles
  python infer.py --model mccl --checkpoint weights/mccl_fold0/ \
      --input tiles_he/ --output outputs/mccl/ --batch_size 4

  # Full Whole Slide Image (WSI -> pyramidal OME-TIFF)
  python infer.py --model histdist --checkpoint weights/histdist_fold0/ \
      --input slide.svs --output outputs/slide_pred_IHC.ome.tiff --batch_size 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

from src.research.estimate.generate import setup_generator

load_dotenv()


TILE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif"}
WSI_SUFFIXES = (".svs", ".ome.tiff", ".ome.tif", ".ndpi", ".mrxs", ".tiff")


def _is_wsi(path: Path) -> bool:
    low = path.name.lower()
    return any(low.endswith(ext) for ext in WSI_SUFFIXES)


def _infer_images(
    image_paths: list[Path],
    output_dir: Path,
    generator_fn,
    batch_size: int = 4,
    tile_size: int | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Running inference"):
        batch_paths = image_paths[i : i + batch_size]
        batch_imgs = []
        for p in batch_paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {p}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if tile_size is not None and (rgb.shape[0] != tile_size or rgb.shape[1] != tile_size):
                rgb = cv2.resize(rgb, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            batch_imgs.append(rgb)

        batch_np = np.stack(batch_imgs, axis=0).astype(np.uint8)
        preds_np = generator_fn(batch_np)
        if preds_np.ndim == 3:
            preds_np = preds_np[None, ...]

        for p, pred_rgb in zip(batch_paths, preds_np):
            out_path = output_dir / f"{p.stem}_pred_IHC.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified H&E -> CYP11B2 IHC virtual staining inference (patches or WSIs)."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["mccl", "unistainnet", "swinstainnet", "swinnet", "histdist", "identity"],
        help="Model architecture to load.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained model checkpoint file or Accelerate checkpoint directory.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to an H&E image, a directory of H&E tiles, or a WSI (.svs / .ome.tiff).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory (for tiles) or output .ome.tiff file path (for WSI).",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Inference batch size.")
    parser.add_argument("--tile_size", type=int, default=512, help="Tile size (pixels) for resizing or WSI tiling.")
    parser.add_argument("--overlap", type=int, default=64, help="Tile overlap (pixels) for WSI inference (0 = no overlap).")
    parser.add_argument("--level", type=int, default=1, help="Pyramid level for WSI inference (0 = highest resolution).")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "openslide", "tifffile"],
        help="Slide reader backend for WSI inference.",
    )
    parser.add_argument("--guidance_scale", type=float, default=1.0, help="CFG guidance scale (UNIStainNet).")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config (SwinStainNet).")
    parser.add_argument("--device", type=str, default=None, help="Torch device override (e.g. cuda:0, cpu).")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input path does not exist: {args.input}")

    generator_fn = setup_generator(
        args.model,
        checkpoint=args.checkpoint,
        guidance_scale=args.guidance_scale,
        config=args.config,
        device=args.device,
    )

    if args.input.is_file() and _is_wsi(args.input):
        from src.research.estimate.wsi_tile_processor import process_wsi_to_ome_tiff

        out_wsi = args.output
        if out_wsi.suffix == "":
            out_wsi.mkdir(parents=True, exist_ok=True)
            out_wsi = out_wsi / f"{args.input.stem}_pred_IHC.ome.tiff"
        else:
            out_wsi.parent.mkdir(parents=True, exist_ok=True)

        if args.overlap < 0 or args.overlap >= args.tile_size:
            raise ValueError(f"--overlap must satisfy 0 <= overlap < tile_size (got overlap={args.overlap}, tile_size={args.tile_size}).")
        stride = args.tile_size - args.overlap

        print(f"Running WSI inference: {args.input} -> {out_wsi} (level={args.level}, tile_size={args.tile_size}, stride={stride})")
        process_wsi_to_ome_tiff(
            wsi_path=str(args.input),
            tiff_path=str(out_wsi),
            level=args.level,
            tile_size=args.tile_size,
            generate=generator_fn,
            stride=stride,
            batch_size=args.batch_size,
            backend=args.backend,
            verbose=True,
        )
        print(f"Saved virtual IHC WSI to: {out_wsi}")
        return

    if args.input.is_file():
        image_paths = [args.input]
    else:
        image_paths = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in TILE_EXTS)
        if not image_paths:
            raise RuntimeError(f"No supported tile images found in {args.input}")

    _infer_images(
        image_paths=image_paths,
        output_dir=args.output,
        generator_fn=generator_fn,
        batch_size=args.batch_size,
        tile_size=args.tile_size,
    )
    print(f"Done! Saved {len(image_paths)} virtual IHC prediction(s) to: {args.output}")


if __name__ == "__main__":
    main()
