from __future__ import annotations

import os
import re
from typing import Iterable, List, Tuple

import numpy as np
from PIL import Image

try:
    from .region_masks import extract_dab_mask
except ImportError:
    from region_masks import extract_dab_mask


_PATCH_RE = re.compile(r"_x(\d+)_y(\d+)", re.IGNORECASE)


def parse_patch_xy(filename: str) -> Tuple[int, int]:
    match = _PATCH_RE.search(filename)
    if not match:
        raise ValueError(f"Could not parse patch coordinates from {filename}")
    return int(match.group(1)), int(match.group(2))


def _list_images(root: str, exts: Iterable[str]) -> List[str]:
    files = []
    for name in os.listdir(root):
        lower = name.lower()
        if any(lower.endswith(ext) for ext in exts):
            files.append(name)
    return sorted(files)


def _normalize_patch_dirs(patch_dirs: str | Iterable[str]) -> List[str]:
    roots = [patch_dirs] if isinstance(patch_dirs, str) else list(patch_dirs)
    if not roots:
        raise ValueError("At least one patch directory is required")

    missing = [root for root in roots if not os.path.isdir(root)]
    if missing:
        raise FileNotFoundError(f"Patch directory not found: {missing}")
    return roots


def collect_tiles(patch_dirs: str | Iterable[str]) -> List[Tuple[str, int, int]]:
    exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    tiles = []
    seen_coordinates = {}
    for patch_dir in _normalize_patch_dirs(patch_dirs):
        for name in _list_images(patch_dir, exts):
            x, y = parse_patch_xy(name)
            coordinate = (x, y)
            if coordinate in seen_coordinates:
                raise ValueError(
                    f"Duplicate patch coordinate {coordinate}: "
                    f"{seen_coordinates[coordinate]} and {os.path.join(patch_dir, name)}"
                )
            path = os.path.join(patch_dir, name)
            seen_coordinates[coordinate] = path
            tiles.append((path, x, y))
    return tiles


def _infer_patch_size(path: str) -> Tuple[int, int]:
    img = Image.open(path)
    try:
        return img.size[0], img.size[1]
    finally:
        img.close()


def _canvas_shape(tiles: List[Tuple[str, int, int]], patch_w: int, patch_h: int) -> Tuple[int, int]:
    max_x = max(x for _, x, _ in tiles)
    max_y = max(y for _, _, y in tiles)
    return max_y + patch_h, max_x + patch_w


def _scale_mask_kwargs(mask_kwargs: dict | None, downsample: int) -> dict:
    """Scale area/radius cleanup thresholds into the region-evaluation frame."""
    scaled = dict(mask_kwargs or {})
    if downsample <= 1:
        return scaled

    area_scale = downsample * downsample
    for key in ("min_size", "hole_size"):
        value = scaled.get(key)
        if value is not None:
            scaled[key] = max(1, int(round(float(value) / area_scale)))

    radius = scaled.get("morph_radius")
    if radius is not None:
        scaled["morph_radius"] = max(0, int(round(float(radius) / downsample)))

    return scaled


def stitch_rgb_from_patches(patch_dir: str | Iterable[str], downsample: int = 1) -> np.ndarray:
    patch_dirs = _normalize_patch_dirs(patch_dir)
    tiles = collect_tiles(patch_dirs)
    if not tiles:
        raise FileNotFoundError(f"No patches found in {patch_dirs}")

    patch_w, patch_h = _infer_patch_size(tiles[0][0])
    height, width = _canvas_shape(tiles, patch_w, patch_h)

    if downsample < 1:
        raise ValueError("downsample must be >= 1")

    if downsample > 1:
        height //= downsample
        width //= downsample
        patch_w = patch_w // downsample
        patch_h = patch_h // downsample

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    coverage = np.zeros((height, width), dtype=np.uint8)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process_tile(tile_info):
        path, x, y = tile_info
        img = Image.open(path).convert("RGB")
        if downsample > 1:
            img = img.resize((patch_w, patch_h), Image.BILINEAR)
            x //= downsample
            y //= downsample
        patch = np.asarray(img, dtype=np.uint8)
        img.close()
        return x, y, patch

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_tile, t) for t in tiles]
        for future in as_completed(futures):
            x, y, patch = future.result()
            canvas[y : y + patch_h, x : x + patch_w] = patch
            coverage[y : y + patch_h, x : x + patch_w] += 1

    missing = int((coverage == 0).sum())
    overlapping = int((coverage > 1).sum())
    if missing:
        print(f"Warning: {missing} pixel(s) have no patch coverage in {patch_dirs}")
    if overlapping:
        print(f"Warning: {overlapping} pixel(s) are covered by overlapping patches in {patch_dirs}")

    return canvas


def stitch_dab_mask_from_patches(
    patch_dir: str | Iterable[str],
    downsample: int = 1,
    mask_kwargs: dict | None = None,
    return_coverage: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    patch_dirs = _normalize_patch_dirs(patch_dir)
    tiles = collect_tiles(patch_dirs)
    if not tiles:
        raise FileNotFoundError(f"No patches found in {patch_dirs}")

    patch_w, patch_h = _infer_patch_size(tiles[0][0])
    height, width = _canvas_shape(tiles, patch_w, patch_h)

    if downsample < 1:
        raise ValueError("downsample must be >= 1")

    if downsample > 1:
        height //= downsample
        width //= downsample
        patch_w = patch_w // downsample
        patch_h = patch_h // downsample

    mask = np.zeros((height, width), dtype=np.bool_)
    coverage = np.zeros((height, width), dtype=np.uint8)
    region_mask_kwargs = _scale_mask_kwargs(mask_kwargs, downsample)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process_tile_dab(tile_info):
        path, x, y = tile_info
        img = Image.open(path).convert("RGB")
        if downsample > 1:
            img = img.resize((patch_w, patch_h), Image.BILINEAR)
            x //= downsample
            y //= downsample
        patch = np.asarray(img, dtype=np.float32) / 255.0
        img.close()
        patch_mask = extract_dab_mask(patch, **region_mask_kwargs)
        return x, y, patch_mask

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_tile_dab, t) for t in tiles]
        for future in as_completed(futures):
            x, y, patch_mask = future.result()
            mask[y : y + patch_h, x : x + patch_w] = patch_mask
            coverage[y : y + patch_h, x : x + patch_w] += 1

    missing = int((coverage == 0).sum())
    overlapping = int((coverage > 1).sum())
    if missing:
        print(f"Warning: {missing} pixel(s) have no patch coverage in {patch_dirs}")
    if overlapping:
        print(f"Warning: {overlapping} pixel(s) are covered by overlapping patches in {patch_dirs}")

    valid_coverage = coverage > 0
    if return_coverage:
        return mask, valid_coverage
    return mask
