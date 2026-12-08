"""
Nodule Extraction pipeline: pseudo-IHC WSI -> DAB blob detection -> micro-sam refinement -> Nodule extraction

Pipeline:
    HE WSI --(virtual staining)--> pseudo-IHC WSI (pyramidal)
    pseudo-IHC WSI --(load working-level, rgb2hed)--> DAB channel
    DAB channel --(threshold + morphology)--> binary mask, working level
    binary mask --(connected components)--> candidate blobs (nodules)
    candidate blobs --(crop at level 0, box prompt)--> micro-sam refine
    refined masks --(major_axis_length * MPP)--> nodule sizes in mm

Note: Aggregation to calculate B2 ratio per patient should be done downstream.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import openslide
from skimage import measure, morphology, filters

# Import the robust slide reader from our processor to handle sub-IFD Valis pyramids
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from src.research.estimate.wsi_tile_processor import (
    _open_slide,
    _get_mpp,
    _get_mpp_with_source,
    _TifffileSlide,
)
from skimage.color import rgb2hed


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

@dataclasses.dataclass
class PipelineConfig:
    working_level: int = 2          # pyramid level used for detection (TODO: pick so ~2000-4000px side)
    min_blob_area_um2: float =  50000  # discard tiny DAB specks / noise
    min_mean_dab: float = 0.015      # discard large but faint false positive patches
    dab_threshold: float | None = 0.015  # robust base threshold
    morph_disk_radius: int = 2      # opening/closing structuring element, in working-level px
    method: str = "hed"             # 'hed' or 'hsv'
    filter_contained_blobs: bool = True  # drop blobs whose bbox sits entirely inside another blob's bbox



# --------------------------------------------------------------------------
# Slide I/O helpers
# --------------------------------------------------------------------------

def load_slide(path: str | Path):
    # Use auto backend to handle both standard NDPI and Valis sub-IFD OME-TIFFs
    return _open_slide(path, backend="auto")


def get_mpp(slide) -> float:
    """Microns per pixel at level 0."""
    return _get_mpp(slide)


def read_working_level(slide: openslide.OpenSlide, level: int) -> np.ndarray:
    dims = slide.level_dimensions[level]
    region = slide.read_region((0, 0), level, dims).convert("RGB")
    return np.array(region)


# --------------------------------------------------------------------------
# DAB deconvolution + blob detection
# --------------------------------------------------------------------------

def dab_channel(rgb: np.ndarray) -> np.ndarray:
    """Ruifrok H-DAB deconvolution via skimage, returns DAB channel only."""
    hed = rgb2hed(rgb)
    return hed[..., 2]  # 0: Hematoxylin, 1: Eosin-ish, 2: DAB

def get_dab_mask_hsv(rgb: np.ndarray) -> np.ndarray:
    """Extracts DAB (brown) positivity using robust HSV color space thresholds."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 40, 20]), np.array([30, 255, 220]))
    mask2 = cv2.inRange(hsv, np.array([170, 40, 20]), np.array([179, 255, 220]))
    return (mask1 | mask2) > 0


def detect_blobs(dab: np.ndarray, cfg: PipelineConfig, mpp: float, level_downsample: float):
    if cfg.dab_threshold is not None:
        thresh = cfg.dab_threshold
    else:
        thresh = 0.015
            
    binary = dab > thresh

    binary = morphology.opening(binary, morphology.disk(cfg.morph_disk_radius))
    binary = morphology.closing(binary, morphology.disk(cfg.morph_disk_radius))

    labeled = measure.label(binary)
    # Pass intensity_image so we can measure the mean DAB inside the blob
    props = measure.regionprops(labeled, intensity_image=dab)

    blobs = []
    for p in props:
        px_area_um2 = (mpp * level_downsample) ** 2
        area_um2 = p.area * px_area_um2
        if area_um2 < cfg.min_blob_area_um2:
            continue
            
        # Reject large false positives (faint noise) that don't have enough intense DAB
        if p.intensity_mean < cfg.min_mean_dab:
            continue
            
        # Compute Oriented Bounding Box (Minimum Area Rectangle)
        coords_xy = p.coords[:, ::-1]  # row,col -> x,y
        rect = cv2.minAreaRect(coords_xy.astype(np.float32))
        obb = cv2.boxPoints(rect)  # 4x2 array of (x,y) corners
        
        blobs.append({
            "label": p.label,
            "bbox": p.bbox,  # (min_row, min_col, max_row, max_col) in working-level px
            "obb": obb,      # oriented bounding box corners (x,y) in working-level px
            "area_um2": area_um2,
            "major_axis_length_px_working": p.axis_major_length,
            "feret_diameter_max_px_working": p.feret_diameter_max,
        })

    if cfg.filter_contained_blobs:
        # Filter out blobs that are entirely contained within another blob
        filtered_blobs = []
        for i, b1 in enumerate(blobs):
            min_r1, min_c1, max_r1, max_c1 = b1["bbox"]
            is_contained = False
            for j, b2 in enumerate(blobs):
                if i == j:
                    continue
                min_r2, min_c2, max_r2, max_c2 = b2["bbox"]
                # Check if b1 is strictly inside b2
                if min_r1 >= min_r2 and min_c1 >= min_c2 and max_r1 <= max_r2 and max_c1 <= max_c2:
                    # If they have the exact same bbox, only drop one of them
                    if (min_r1, min_c1, max_r1, max_c1) == (min_r2, min_c2, max_r2, max_c2):
                        if i > j:
                            is_contained = True
                            break
                    else:
                        is_contained = True
                        break
            if not is_contained:
                filtered_blobs.append(b1)
    else:
        filtered_blobs = blobs

    filtered_blobs.sort(key=lambda b: b["feret_diameter_max_px_working"], reverse=True)
    return filtered_blobs


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def run_pipeline(pseudo_ihc_wsi_path: str | Path, cfg: PipelineConfig | None = None, out_dir: str | Path | None = None):
    cfg = cfg or PipelineConfig()

    slide = load_slide(pseudo_ihc_wsi_path)
    try:
        mpp, mpp_source = _get_mpp_with_source(slide)
        if cfg.working_level < 0 or cfg.working_level >= slide.level_count:
            raise ValueError(
                f"working_level={cfg.working_level} is unavailable; "
                f"slide has {slide.level_count} levels"
            )
        level_downsample = float(slide.level_downsamples[cfg.working_level])

        working_rgb = read_working_level(slide, cfg.working_level)
        
        if cfg.method == "hed":
            dab = dab_channel(working_rgb)
        elif cfg.method == "hsv":
            hsv = cv2.cvtColor(working_rgb, cv2.COLOR_RGB2HSV)
            mask1 = cv2.inRange(hsv, np.array([0, 0, 20]), np.array([30, 255, 220]))
            mask2 = cv2.inRange(hsv, np.array([170, 0, 20]), np.array([179, 255, 220]))
            valid_hue_val = (mask1 | mask2) > 0
            sat = hsv[..., 1].astype(np.float32) / 255.0
            dab = sat * valid_hue_val
        else:
            raise ValueError(f"Unknown method {cfg.method}")
            
        blobs = detect_blobs(dab, cfg, mpp, level_downsample)
        nodules = []

        for blob in blobs:
            min_row, min_col, max_row, max_col = blob["bbox"]
            bbox_level0 = (
                int(min_row * level_downsample),
                int(min_col * level_downsample),
                int(max_row * level_downsample),
                int(max_col * level_downsample),
            )
            obb_level0 = blob["obb"] * level_downsample
            size_mm = (
                blob["feret_diameter_max_px_working"]
                * (mpp * level_downsample)
                / 1000.0
            )
            nodules.append({
                "size_mm": size_mm,
                "area_um2": blob["area_um2"],
                "bbox_level0": bbox_level0,
                "obb_level0": obb_level0,
            })

        if nodules:
            slide_name = Path(pseudo_ihc_wsi_path).stem
            if slide_name.endswith('.ome'):
                slide_name = slide_name[:-4]
            out_dir_path = Path(out_dir) if out_dir else Path(pseudo_ihc_wsi_path).parent
            out_dir_path.mkdir(parents=True, exist_ok=True)
            out_overlay = out_dir_path / f"{slide_name}_overlay.png"
            save_overlay(slide, nodules, out_path=str(out_overlay))

        return {
            "n_nodules": len(nodules),
            "nodules": nodules,
            "slide_metadata": {
                "mpp_level0_um": float(mpp),
                "mpp_source": mpp_source,
                "working_level": int(cfg.working_level),
                "working_level_downsample": level_downsample,
                "working_pixel_size_um": float(mpp * level_downsample),
            },
        }
    finally:
        slide.close()


# --------------------------------------------------------------------------
# Overlay export
# --------------------------------------------------------------------------

def save_overlay(slide: openslide.OpenSlide, nodules, out_path: str,
                  thumb_max_side: int = 2000):
    from PIL import Image, ImageDraw

    # _TifffileSlide doesn't have get_thumbnail, so we emulate it if needed
    if hasattr(slide, "get_thumbnail"):
        thumb = slide.get_thumbnail((thumb_max_side, thumb_max_side))
    else:
        # Find the smallest level that fits, or the smallest overall
        target_level = slide.level_count - 1
        for i, (w, h) in enumerate(slide.level_dimensions):
            if w <= thumb_max_side and h <= thumb_max_side:
                target_level = i
                break
        
        dims = slide.level_dimensions[target_level]
        thumb = slide.read_region((0, 0), target_level, dims)
        thumb.thumbnail((thumb_max_side, thumb_max_side))

    base_w, _ = slide.level_dimensions[0]
    scale = thumb.size[0] / base_w

    draw_img = thumb.convert("RGB")
    draw = ImageDraw.Draw(draw_img)

    for nodule in nodules:
        obb_level0 = nodule["obb_level0"]
        # Scale Oriented Bounding Box to thumbnail coords
        obb_scaled = obb_level0 * scale
        
        # Draw the Oriented Bounding Box as a polygon (4 points)
        obb_poly = [tuple(pt) for pt in obb_scaled]
        draw.polygon(obb_poly, outline=(0, 255, 0), width=3)

    import time
    for attempt in range(3):
        try:
            draw_img.save(out_path)
            break
        except OSError as e:
            if attempt == 2:
                raise
            print(f"⚠️ Warning: failed to save overlay to {out_path} ({e}). Retrying in 5s (attempt {attempt+1}/3)...")
            time.sleep(5)


if __name__ == "__main__":
    import argparse
    import glob
    import os
    
    parser = argparse.ArgumentParser(description="Extract nodules from pseudo-IHC WSIs")
    parser.add_argument("input_path", type=str, help="Path to a single WSI or a directory of WSIs")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save overlay images and results. Defaults to input directory if not specified.")
    
    args = parser.parse_args()
    
    if os.path.isdir(args.input_path):
        wsi_paths = []
        for ext in ("*.tiff", "*.tif", "*.ndpi"):
            # Support both flat directories and recursive case_id subdirectories
            wsi_paths.extend(glob.glob(os.path.join(args.input_path, "**", ext), recursive=True))
            
        print(f"Found {len(wsi_paths)} WSIs in {args.input_path}")
        for p in wsi_paths:
            print(f"Processing: {p}")
            res = run_pipeline(p, out_dir=args.output_dir)
            print(res)
    else:
        print(f"Processing: {args.input_path}")
        res = run_pipeline(args.input_path, out_dir=args.output_dir)
        print(res)
