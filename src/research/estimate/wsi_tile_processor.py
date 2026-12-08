"""
WSI tile processor — sequential tiled processing with pyramidal OME-TIFF output.

Backends
--------
* ``"openslide"`` (default for SVS/NDPI/...) — uses openslide.
* ``"tifffile"`` — for OME-TIFF files saved with sub-IFD pyramid levels
  (e.g. output of valis ``warp_and_save_slides(..., pyramid=True)``),
  which openslide may expose as a single level.
* ``"auto"`` — opens with openslide first; if the file has more tifffile
  pyramid levels than openslide levels, switches to tifffile.

Architecture
------------
The primary processing contract is defined by the abstract base class:
* :class:`WSITiffProcessor`

And implemented by two concrete classes:
* :class:`FastWSITiffProcessor` — Direct streaming for non-overlapping tiles (stride == tile_size),
  using a uint8 memmap and pyvips pyramidization. Highly efficient for RGB virtual staining.
* :class:`GaussianWSITiffProcessor` — Overlapping tiles with smooth Gaussian blending across boundaries,
  using a float16 memmap accumulator before normalizing and pyramidizing with pyvips.

A convenience factory :func:`process_wsi_to_ome_tiff` is provided for backward compatibility.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

import numpy as np
import openslide
import tifffile
from scipy.ndimage import gaussian_filter

__all__ = [
    "WSITiffProcessor",
    "FastWSITiffProcessor",
    "GaussianWSITiffProcessor",
    "process_wsi_to_ome_tiff",
    "pyramidize_with_pyvips",
]


# ---------------------------------------------------------------------------
# Slide backend abstraction
# ---------------------------------------------------------------------------


class _TifffileSlide:
    """Minimal openslide-compatible adapter around a tifffile pyramidal TIFF."""

    def __init__(self, path: str | Path):
        import zarr

        self._path = Path(path)
        self._tf = tifffile.TiffFile(str(path))
        self._series = self._tf.series[0]
        self._levels = self._series.levels

        z_root = zarr.open(self._series.aszarr(), mode="r")
        # zarr 2 exposes Group as zarr.hierarchy.Group and re-exports it as
        # zarr.Group; zarr 3 dropped zarr.hierarchy entirely. Resolve whichever
        # is present so the backend works on both majors.
        group_types = tuple(
            t
            for t in (
                getattr(zarr, "Group", None),
                getattr(getattr(zarr, "hierarchy", None), "Group", None),
            )
            if t is not None
        )
        if group_types and isinstance(z_root, group_types):
            self._zarr_levels = [z_root[str(i)] for i in range(len(self._levels))]
        else:
            self._zarr_levels = [z_root]

    @property
    def level_count(self) -> int:
        return len(self._levels)

    @property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]:
        return tuple((lvl.shape[1], lvl.shape[0]) for lvl in self._levels)

    @property
    def level_downsamples(self) -> tuple[float, ...]:
        w0, h0 = self.level_dimensions[0]
        return tuple(
            ((w0 / w) + (h0 / h)) / 2.0
            for w, h in self.level_dimensions
        )

    @property
    def properties(self) -> dict:
        props: dict = {}
        # 1. Prefer OME-XML PhysicalSizeX (correct in VALIS sub-IFD files)
        if self._tf.ome_metadata:
            import re

            match = re.search(
                r'PhysicalSizeX=[\'"]([0-9\.]+)[\'"]', self._tf.ome_metadata
            )
            if match:
                try:
                    props["openslide.mpp-x"] = match.group(1)
                    return props
                except ValueError:
                    pass
        # 2. Fall back to TIFF XResolution tag
        page0 = self._levels[0].keyframe
        tags = page0.tags
        if "XResolution" in tags and "ResolutionUnit" in tags:
            try:
                xres = tags["XResolution"].value
                unit = tags["ResolutionUnit"].value
                px_per_unit = xres[0] / xres[1] if isinstance(xres, tuple) else float(xres)
                if unit == 3 and px_per_unit > 0:  # cm
                    props["openslide.mpp-x"] = str(10000.0 / px_per_unit)
                elif unit == 2 and px_per_unit > 0:  # inch
                    props["openslide.mpp-x"] = str(25400.0 / px_per_unit)
            except Exception:
                pass
        return props

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ):
        from PIL import Image

        x0, y0 = location
        w, h = size
        ds = self.level_downsamples[level]
        lx0 = int(round(x0 / ds))
        ly0 = int(round(y0 / ds))

        z_level = self._zarr_levels[level]
        max_y, max_x = z_level.shape[:2]

        crop = z_level[ly0 : min(ly0 + h, max_y), lx0 : min(lx0 + w, max_x)]
        if crop.ndim == 2:
            crop = np.stack([crop] * 3, axis=-1)
        elif crop.shape[-1] == 4:
            crop = crop[..., :3]

        pad_y = max(0, (ly0 + h) - max_y)
        pad_x = max(0, (lx0 + w) - max_x)
        if pad_y > 0 or pad_x > 0:
            crop = np.pad(
                crop,
                ((0, pad_y), (0, pad_x), (0, 0)),
                mode="constant",
                constant_values=255,
            )
        return Image.fromarray(crop.astype(np.uint8), mode="RGB")

    def close(self):
        self._tf.close()


def _open_slide(
    path: str | Path, backend: str
) -> openslide.OpenSlide | _TifffileSlide:
    path_str = str(path)
    if backend == "openslide":
        return openslide.OpenSlide(path_str)
    elif backend == "tifffile":
        return _TifffileSlide(path_str)
    elif backend == "auto":
        try:
            os_slide = openslide.OpenSlide(path_str)
        except Exception:
            return _TifffileSlide(path_str)
        try:
            tf_slide = _TifffileSlide(path_str)
            if tf_slide.level_count > os_slide.level_count:
                os_slide.close()
                return tf_slide
            tf_slide.close()
            return os_slide
        except Exception:
            return os_slide
    else:
        raise ValueError(
            f"Unknown backend {backend!r}; choose 'openslide', 'tifffile', or 'auto'."
        )


def _get_mpp_with_source(
    slide: openslide.OpenSlide | _TifffileSlide,
) -> tuple[float, str]:
    """Return level-0 microns/pixel and the metadata source used.

    TIFF XResolution is pixels per inch/cm, not microns per pixel. It must be
    converted using ResolutionUnit instead of being returned directly.
    """
    props = slide.properties
    for key in ("openslide.mpp-x", "openslide.mpp-y"):
        val = props.get(key)
        if val is not None:
            try:
                mpp = float(val)
                if np.isfinite(mpp) and mpp > 0:
                    return mpp, key
            except (TypeError, ValueError):
                pass

    unit = str(props.get("tiff.ResolutionUnit", "")).strip().lower()
    microns_per_unit = None
    if unit in {"2", "inch", "inches"}:
        microns_per_unit = 25400.0
    elif unit in {"3", "centimeter", "centimeters", "cm"}:
        microns_per_unit = 10000.0

    if microns_per_unit is not None:
        for key in ("tiff.XResolution", "tiff.YResolution"):
            try:
                pixels_per_unit = float(props.get(key))
            except (TypeError, ValueError):
                continue
            if np.isfinite(pixels_per_unit) and pixels_per_unit > 0:
                return microns_per_unit / pixels_per_unit, f"{key}+tiff.ResolutionUnit"

    raise ValueError(
        "No valid microns-per-pixel metadata found. Refusing the previous silent "
        "0.5 um/px fallback because physical nodule sizes would be unverified."
    )


def _get_mpp(slide: openslide.OpenSlide | _TifffileSlide) -> float:
    return _get_mpp_with_source(slide)[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tile_origins(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= 0:
        return []
    origins = list(range(0, length, stride))
    last = max(0, length - tile_size)
    if not origins or origins[-1] < last:
        origins.append(last)
    return origins


def _make_weight_kernel(tile_size: int, sigma: float | None) -> np.ndarray:
    if sigma is None:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    impulse = np.zeros((tile_size, tile_size), dtype=np.float64)
    cy, cx = tile_size // 2, tile_size // 2
    impulse[cy, cx] = 1.0
    kernel = gaussian_filter(impulse, sigma=sigma, mode="constant", cval=0.0)
    return np.clip(kernel, 1e-8, None).astype(np.float32)


def _is_background(
    tile_rgb: np.ndarray,
    threshold: float = 0.70,
    min_variance: float = 0.0,
    min_sat: float = 0.0,
    tissue_threshold: float = 0.2,
) -> bool:
    """True if tile is background, fat (adipose tissue), or low-variance/low-saturation empty stroma."""
    if tile_rgb.size == 0:
        return True
    # 1. Vacuolo vuoto / sfondo: se > `threshold` (default 70%) del tile ha pixel chiari (>215)
    # Rimuove sia lo sfondo puro (>95% bianco) sia il grasso adiposo (75-90% vacuoli bianchi)
    # preservando al 100% il parenchima surrenale (<15% bianco).
    if float(np.all(tile_rgb > 215, axis=-1).mean()) > threshold:
        return True
    # 2. Varianza opzionale
    if min_variance > 0:
        gray = np.dot(tile_rgb[..., :3], [0.299, 0.587, 0.114])
        if float(np.var(gray)) < min_variance:
            return True
    # 3. Saturazione opzionale
    if min_sat > 0 and tissue_threshold > 0:
        rgb = tile_rgb[..., :3]
        cmax = rgb.max(axis=-1)
        cmin = rgb.min(axis=-1)
        delta = cmax - cmin
        sat = np.where(cmax > 0, (delta.astype(np.float32) / cmax) * 255.0, 0.0)
        sat_ratio = float((sat > min_sat).mean())
        if sat_ratio < tissue_threshold:
            return True
    return False


def _pad_to(tile_rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = tile_rgb.shape[:2]
    out = np.full((size, size, 3), 255, dtype=np.uint8)
    out[:h, :w] = tile_rgb
    return out


def _to_output(raw: np.ndarray, output_channels: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    elif arr.ndim == 3 and arr.shape[-1] != output_channels:
        raise ValueError(
            f"generate returned {arr.shape[-1]} channels, expected {output_channels}"
        )
    return arr


# ---------------------------------------------------------------------------
# Pyvips Pyramid Builder
# ---------------------------------------------------------------------------


def pyramidize_with_pyvips(
    tiff_path: str | Path,
    Q: int = 95,
    tile_size: int = 512,
    verbose: bool = False,
) -> None:
    """Re-encode an existing OME-TIFF to build a full JPEG-compressed pyramid in-place."""
    import pyvips

    tiff_path = Path(tiff_path)
    tmp_path = tiff_path.with_suffix(".tmp.ome.tif")

    if verbose:
        print(f"  [pyvips] reading base level from {tiff_path} ...")
    img = pyvips.Image.new_from_file(str(tiff_path), access="sequential")

    if verbose:
        print(
            f"  [pyvips] writing pyramid (Q={Q}, tile={tile_size}x{tile_size}) ..."
        )
    img.tiffsave(
        str(tmp_path),
        tile=True,
        tile_width=tile_size,
        tile_height=tile_size,
        pyramid=True,
        compression="jpeg",
        Q=Q,
        bigtiff=True,
        subifd=True,
    )
    tmp_path.replace(tiff_path)


# ---------------------------------------------------------------------------
# Abstract Base Class and Concrete Implementations
# ---------------------------------------------------------------------------


class WSITiffProcessor(ABC):
    """Abstract base class for processing a Whole Slide Image (WSI) tile-by-tile into a pyramidal OME-TIFF."""

    def __init__(
        self,
        wsi_path: str | Path,
        tiff_path: str | Path,
        level: int,
        tile_size: int,
        generate: Callable[[np.ndarray], np.ndarray],
        output_channels: int = 3,
        background_threshold: float = 0.70,
        background_value: float = 1.0,
        min_variance: float = 0.0,
        min_sat: float = 0.0,
        tissue_threshold: float = 0.2,
        use_tissue_mask: bool = False,
        jpeg_quality: int = 95,
        tiff_chunk: int = 512,
        batch_size: int = 1,
        tmp_dir: str | Path | None = None,
        backend: str = "auto",
        verbose: bool = False,
    ):
        self.wsi_path = Path(wsi_path)
        self.tiff_path = Path(tiff_path)
        self.level = level
        self.tile_size = tile_size
        self.generate = generate
        self.output_channels = output_channels
        self.background_threshold = background_threshold
        self.background_value = background_value
        self.min_variance = min_variance
        self.min_sat = min_sat
        self.tissue_threshold = tissue_threshold
        self.use_tissue_mask = use_tissue_mask
        self.jpeg_quality = jpeg_quality
        self.tiff_chunk = tiff_chunk
        self.batch_size = batch_size
        self.tmp_dir = tmp_dir
        self.backend = backend
        self.verbose = verbose

    @abstractmethod
    def process(self) -> None:
        """Execute tile-by-tile processing and generate the output OME-TIFF file."""
        pass

    def _is_tile_background(self, tile_rgb: np.ndarray) -> bool:
        """Check if an RGB tile is background, adipose tissue (fat), or low-variance empty stroma."""
        return _is_background(
            tile_rgb=tile_rgb,
            threshold=self.background_threshold,
            min_variance=self.min_variance,
            min_sat=self.min_sat,
            tissue_threshold=self.tissue_threshold,
        )

    def _compute_tissue_mask(self, slide) -> tuple[np.ndarray, float]:
        """Compute a global boolean tissue mask on a low-res thumbnail."""
        from skimage import morphology
        
        target_level = slide.level_count - 1
        for i, (w, h) in enumerate(slide.level_dimensions):
            if w <= 4000 and h <= 4000:
                target_level = i
                break
                
        downsample = slide.level_downsamples[target_level]
        dims = slide.level_dimensions[target_level]
        if self.verbose:
            print(f"  computing global tissue mask at level {target_level} (dims={dims}, downsample={downsample:.2f}) ...")
            
        thumb = slide.read_region((0, 0), target_level, dims).convert("RGB")
        thumb_np = np.array(thumb)
        
        # Simple thresholding: Tissue is generally darker than the white background
        gray = np.dot(thumb_np[..., :3], [0.299, 0.587, 0.114])
        # Background is typically > 215, so tissue is < 215
        mask = gray < 215
        
        # Morphological operations to group tissue components and remove noise
        mask = morphology.opening(mask, morphology.disk(2))
        mask = morphology.closing(mask, morphology.disk(4))
        
        return mask, downsample

    def _build_pyramid_pyvips(self) -> None:
        """Build the JPEG OME-TIFF pyramid in-place using pyvips."""
        if self.verbose:
            print("  building OME-TIFF pyramid with pyvips ...")
        pyramidize_with_pyvips(
            self.tiff_path,
            Q=self.jpeg_quality,
            tile_size=self.tiff_chunk,
            verbose=self.verbose,
        )


class FastWSITiffProcessor(WSITiffProcessor):
    """Concrete processor for non-overlapping tiles (stride == tile_size).

    Streams tiles directly into a uint8 binary memmap, writes the base BigTIFF,
    and builds the pyramid in-place via pyvips. Requires zero floating-point
    accumulators or overlapping buffers.
    """

    def process(self) -> None:
        slide = _open_slide(self.wsi_path, self.backend)
        level_w, level_h = slide.level_dimensions[self.level]
        downsample = slide.level_downsamples[self.level]
        mpp = _get_mpp(slide) * downsample

        if self.verbose:
            print(
                f"[FastWSITiffProcessor] level={self.level}, dims=({level_w}x{level_h}), "
                f"downsample={downsample:.2f}, mpp@level={mpp:.4f} um/px"
                + (f", batch_size={self.batch_size}" if self.batch_size > 1 else "")
            )

        tmp_dir_path = Path(tempfile.mkdtemp(prefix="_wsi_fast_", dir=self.tmp_dir))
        tmp_bin = tmp_dir_path / "base_level.bin"

        try:
            shape = (
                (level_h, level_w, self.output_channels)
                if self.output_channels > 1
                else (level_h, level_w)
            )
            mm = np.memmap(str(tmp_bin), dtype=np.uint8, mode="w+", shape=shape)

            bg_val_uint8 = (
                int(self.background_value * 255)
                if isinstance(self.background_value, float)
                and self.background_value <= 1.0
                else int(self.background_value)
            )

            origins_y = list(range(0, level_h, self.tile_size))
            origins_x = list(range(0, level_w, self.tile_size))
            total = len(origins_y) * len(origins_x)

            _buf_tiles: list[np.ndarray] = []
            _buf_meta: list[tuple] = []

            def _flush_batch() -> None:
                if not _buf_tiles:
                    return
                batch = np.stack(_buf_tiles)
                batch_out = self.generate(batch)
                arr = np.asarray(batch_out)
                if np.issubdtype(arr.dtype, np.floating):
                    arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)
                if self.output_channels == 1:
                    if arr.ndim == 4:
                        arr = arr[:, :, :, 0]
                else:
                    if arr.ndim == 3:
                        arr = arr[:, :, :, np.newaxis]
                if self.output_channels > 1 and arr.shape[-1] != self.output_channels:
                    raise ValueError(
                        f"generate batch returned {arr.shape[-1]} channel(s), expected {self.output_channels}"
                    )
                for i, (bty, btx, brh, brw) in enumerate(_buf_meta):
                    tile_out = arr[i]
                    if self.output_channels == 1:
                        mm[bty : bty + brh, btx : btx + brw] = tile_out[:brh, :brw]
                    else:
                        mm[bty : bty + brh, btx : btx + brw, :] = tile_out[
                            :brh, :brw, :
                        ]
                _buf_tiles.clear()
                _buf_meta.clear()

            tissue_mask_np, mask_downsample = None, 1.0
            if self.use_tissue_mask:
                tissue_mask_np, mask_downsample = self._compute_tissue_mask(slide)

            for tile_idx, (ty, tx) in enumerate(
                (y, x) for y in origins_y for x in origins_x
            ):
                if self.verbose and tile_idx % max(1, total // 20) == 0:
                    print(
                        f"  tile {tile_idx + 1}/{total}  ({100 * (tile_idx + 1) // total}%)",
                        flush=True,
                    )

                read_w = min(self.tile_size, level_w - tx)
                read_h = min(self.tile_size, level_h - ty)
                if read_w <= 0 or read_h <= 0:
                    continue
                x0 = int(tx * downsample)
                y0 = int(ty * downsample)

                is_bg = False
                if self.use_tissue_mask and tissue_mask_np is not None:
                    mx0 = int(x0 / mask_downsample)
                    my0 = int(y0 / mask_downsample)
                    mw = max(1, int((read_w * downsample) / mask_downsample))
                    mh = max(1, int((read_h * downsample) / mask_downsample))
                    mask_patch = tissue_mask_np[my0:my0+mh, mx0:mx0+mw]
                    if mask_patch.size == 0 or not np.any(mask_patch):
                        is_bg = True

                tile_rgb = None
                if not is_bg:
                    pil_tile = slide.read_region(
                        (x0, y0), self.level, (read_w, read_h)
                    ).convert("RGB")
                    tile_rgb = np.array(pil_tile, dtype=np.uint8)
                    
                    # Controlla comunque i criteri fini ad alta risoluzione sulle tile che passano la maschera
                    is_bg = self._is_tile_background(tile_rgb)

                if is_bg:
                    _flush_batch()
                    if self.output_channels == 1:
                        mm[ty : ty + read_h, tx : tx + read_w] = bg_val_uint8
                    else:
                        mm[ty : ty + read_h, tx : tx + read_w, :] = bg_val_uint8
                else:
                    padded = (
                        _pad_to(tile_rgb, self.tile_size)
                        if (read_w < self.tile_size or read_h < self.tile_size)
                        else tile_rgb
                    )
                    if self.batch_size <= 1:
                        out = self.generate(padded)
                        arr = np.asarray(out)
                        if np.issubdtype(arr.dtype, np.floating):
                            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(
                                np.uint8
                            )
                        else:
                            arr = arr.astype(np.uint8)
                        if self.output_channels == 1:
                            if arr.ndim == 3:
                                arr = arr[:, :, 0]
                            mm[ty : ty + read_h, tx : tx + read_w] = arr[
                                :read_h, :read_w
                            ]
                        else:
                            if arr.ndim == 2:
                                arr = arr[:, :, np.newaxis]
                            mm[ty : ty + read_h, tx : tx + read_w, :] = arr[
                                :read_h, :read_w, :
                            ]
                    else:
                        _buf_tiles.append(padded)
                        _buf_meta.append((ty, tx, read_h, read_w))
                        if len(_buf_tiles) >= self.batch_size:
                            _flush_batch()

            _flush_batch()
            slide.close()
            mm.flush()

            if self.verbose:
                print("  writing base level to TIFF from fast memmap ...")

            resolution = (1e4 / mpp, 1e4 / mpp)
            photometric = "minisblack" if self.output_channels == 1 else "rgb"

            tmp_tiff_path = self.tiff_path.with_suffix(".tmp.ome.tiff")

            with tifffile.TiffWriter(str(tmp_tiff_path), bigtiff=True) as tif:
                tif.write(
                    mm,
                    tile=(self.tiff_chunk, self.tiff_chunk),
                    compression="jpeg",
                    compressionargs={"level": self.jpeg_quality},
                    photometric=photometric,
                    resolution=resolution,
                    resolutionunit=tifffile.RESUNIT.CENTIMETER,
                    subfiletype=0,
                    metadata=None,
                )

            del mm
            tmp_tiff_path.rename(self.tiff_path)
            self._build_pyramid_pyvips()

            if self.verbose:
                print(f"  OME-TIFF written to: {self.tiff_path}", flush=True)

        finally:
            shutil.rmtree(tmp_dir_path, ignore_errors=True)


class GaussianWSITiffProcessor(WSITiffProcessor):
    """Concrete processor for overlapping tiles (stride < tile_size).

    Accumulates weighted tile predictions into temporary float16 memmaps on disk,
    normalizes block-by-block into uint8, streams the base BigTIFF, and builds
    the pyramid in-place via pyvips.
    """

    def __init__(
        self,
        wsi_path: str | Path,
        tiff_path: str | Path,
        level: int,
        tile_size: int,
        stride: int,
        generate: Callable[[np.ndarray], np.ndarray],
        blur_sigma: float | None = 64.0,
        output_channels: int = 3,
        background_threshold: float = 0.70,
        background_value: float = 1.0,
        min_variance: float = 0.0,
        min_sat: float = 0.0,
        tissue_threshold: float = 0.2,
        use_tissue_mask: bool = False,
        jpeg_quality: int = 95,
        tiff_chunk: int = 512,
        batch_size: int = 1,
        tmp_dir: str | Path | None = None,
        backend: str = "auto",
        verbose: bool = False,
    ):
        super().__init__(
            wsi_path=wsi_path,
            tiff_path=tiff_path,
            level=level,
            tile_size=tile_size,
            generate=generate,
            output_channels=output_channels,
            background_threshold=background_threshold,
            background_value=background_value,
            min_variance=min_variance,
            min_sat=min_sat,
            tissue_threshold=tissue_threshold,
            use_tissue_mask=use_tissue_mask,
            jpeg_quality=jpeg_quality,
            tiff_chunk=tiff_chunk,
            batch_size=batch_size,
            tmp_dir=tmp_dir,
            backend=backend,
            verbose=verbose,
        )
        if stride > tile_size:
            raise ValueError(
                f"stride ({stride}) must be <= tile_size ({tile_size})"
            )
        self.stride = stride
        self.blur_sigma = blur_sigma

    def process(self) -> None:
        slide = _open_slide(self.wsi_path, self.backend)
        level_w, level_h = slide.level_dimensions[self.level]
        downsample = slide.level_downsamples[self.level]
        mpp = _get_mpp(slide) * downsample

        if self.verbose:
            print(
                f"[GaussianWSITiffProcessor] level={self.level}, dims=({level_w}x{level_h}), "
                f"stride={self.stride}, downsample={downsample:.2f}, mpp@level={mpp:.4f} um/px"
                + (f", batch_size={self.batch_size}" if self.batch_size > 1 else "")
            )

        tmp_dir_path = Path(
            tempfile.mkdtemp(prefix="_wsi_gaussian_", dir=self.tmp_dir)
        )
        tmp_acc = tmp_dir_path / "acc.bin"
        tmp_wgt = tmp_dir_path / "wgt.bin"
        tmp_out = tmp_dir_path / "out.bin"

        try:
            shape = (
                (level_h, level_w, self.output_channels)
                if self.output_channels > 1
                else (level_h, level_w)
            )
            acc = np.memmap(str(tmp_acc), dtype=np.float16, mode="w+", shape=shape)
            wgt = np.memmap(
                str(tmp_wgt), dtype=np.float16, mode="w+", shape=(level_h, level_w)
            )

            weight_kernel = _make_weight_kernel(self.tile_size, self.blur_sigma)
            origins_y = _tile_origins(level_h, self.tile_size, self.stride)
            origins_x = _tile_origins(level_w, self.tile_size, self.stride)
            total = len(origins_y) * len(origins_x)

            _buf_tiles: list[np.ndarray] = []
            _buf_meta: list[tuple] = []

            def _flush_batch() -> None:
                if not _buf_tiles:
                    return
                batch = np.stack(_buf_tiles)
                batch_out = self.generate(batch)
                arr = np.asarray(batch_out, dtype=np.float32)
                if self.output_channels == 1:
                    if arr.ndim == 4:
                        arr = arr[:, :, :, 0]
                else:
                    if arr.ndim == 3:
                        arr = arr[:, :, :, np.newaxis]
                if self.output_channels > 1 and arr.shape[-1] != self.output_channels:
                    raise ValueError(
                        f"generate batch returned {arr.shape[-1]} channel(s), expected {self.output_channels}"
                    )
                for i, (bty, btx, brh, brw) in enumerate(_buf_meta):
                    tile_out = arr[i]
                    k = weight_kernel[:brh, :brw]
                    k16 = k.astype(np.float16)
                    if self.output_channels == 1:
                        weighted = (tile_out[:brh, :brw] * k16).astype(np.float16)
                        acc[bty : bty + brh, btx : btx + brw] += weighted
                    else:
                        weighted = (
                            tile_out[:brh, :brw, :] * k16[:, :, np.newaxis]
                        ).astype(np.float16)
                        acc[bty : bty + brh, btx : btx + brw, :] += weighted
                    wgt[bty : bty + brh, btx : btx + brw] += k16
                _buf_tiles.clear()
                _buf_meta.clear()

            tissue_mask_np, mask_downsample = None, 1.0
            if self.use_tissue_mask:
                tissue_mask_np, mask_downsample = self._compute_tissue_mask(slide)

            for tile_idx, (ty, tx) in enumerate(
                (y, x) for y in origins_y for x in origins_x
            ):
                if self.verbose and tile_idx % max(1, total // 20) == 0:
                    print(
                        f"  tile {tile_idx + 1}/{total}  ({100 * (tile_idx + 1) // total}%)",
                        flush=True,
                    )

                read_w = min(self.tile_size, level_w - tx)
                read_h = min(self.tile_size, level_h - ty)
                if read_w <= 0 or read_h <= 0:
                    continue
                x0 = int(tx * downsample)
                y0 = int(ty * downsample)

                is_bg = False
                if self.use_tissue_mask and tissue_mask_np is not None:
                    mx0 = int(x0 / mask_downsample)
                    my0 = int(y0 / mask_downsample)
                    mw = max(1, int((read_w * downsample) / mask_downsample))
                    mh = max(1, int((read_h * downsample) / mask_downsample))
                    mask_patch = tissue_mask_np[my0:my0+mh, mx0:mx0+mw]
                    if mask_patch.size == 0 or not np.any(mask_patch):
                        is_bg = True

                tile_rgb = None
                if not is_bg:
                    pil_tile = slide.read_region(
                        (x0, y0), self.level, (read_w, read_h)
                    ).convert("RGB")
                    tile_rgb = np.array(pil_tile, dtype=np.uint8)
                    
                    # Controlla comunque i criteri fini ad alta risoluzione sulle tile che passano la maschera
                    is_bg = self._is_tile_background(tile_rgb)

                if is_bg:
                    _flush_batch()
                    k = weight_kernel[:read_h, :read_w]
                    k16 = k.astype(np.float16)
                    if self.output_channels == 1:
                        weighted = (self.background_value * k16).astype(np.float16)
                        acc[ty : ty + read_h, tx : tx + read_w] += weighted
                    else:
                        weighted = (
                            self.background_value * k16[:, :, np.newaxis]
                        ).astype(np.float16)
                        acc[ty : ty + read_h, tx : tx + read_w, :] += weighted
                    wgt[ty : ty + read_h, tx : tx + read_w] += k16
                else:
                    padded = (
                        _pad_to(tile_rgb, self.tile_size)
                        if (read_w < self.tile_size or read_h < self.tile_size)
                        else tile_rgb
                    )
                    if self.batch_size <= 1:
                        out = _to_output(
                            self.generate(padded), self.output_channels
                        )
                        k = weight_kernel[:read_h, :read_w]
                        k16 = k.astype(np.float16)
                        if self.output_channels == 1:
                            weighted = (out[:read_h, :read_w, 0] * k16).astype(
                                np.float16
                            )
                            acc[ty : ty + read_h, tx : tx + read_w] += weighted
                        else:
                            weighted = (
                                out[:read_h, :read_w, :] * k16[:, :, np.newaxis]
                            ).astype(np.float16)
                            acc[ty : ty + read_h, tx : tx + read_w, :] += weighted
                        wgt[ty : ty + read_h, tx : tx + read_w] += k16
                    else:
                        _buf_tiles.append(padded)
                        _buf_meta.append((ty, tx, read_h, read_w))
                        if len(_buf_tiles) >= self.batch_size:
                            _flush_batch()

            _flush_batch()
            slide.close()
            acc.flush()
            wgt.flush()

            if self.verbose:
                print("  normalizing accumulated tiles into base level memmap ...")

            mm_out = np.memmap(
                str(tmp_out), dtype=np.uint8, mode="w+", shape=shape
            )
            for y0 in range(0, level_h, self.tiff_chunk):
                y1 = min(y0 + self.tiff_chunk, level_h)
                wgt_slice = wgt[y0:y1, :]
                wgt_safe = np.where(wgt_slice == 0, 1.0, wgt_slice)
                if self.output_channels == 1:
                    norm = (
                        acc[y0:y1, :].astype(np.float32) / wgt_safe
                    ).clip(0, 255)
                else:
                    norm = (
                        acc[y0:y1, :, :].astype(np.float32)
                        / wgt_safe[:, :, np.newaxis]
                    ).clip(0, 255)
                mm_out[y0:y1] = norm.astype(np.uint8)
            mm_out.flush()

            del acc, wgt

            if self.verbose:
                print("  writing base level to TIFF ...")

            resolution = (1e4 / mpp, 1e4 / mpp)
            photometric = "minisblack" if self.output_channels == 1 else "rgb"

            tmp_tiff_path = self.tiff_path.with_suffix(".tmp.ome.tiff")

            with tifffile.TiffWriter(str(tmp_tiff_path), bigtiff=True) as tif:
                tif.write(
                    mm_out,
                    tile=(self.tiff_chunk, self.tiff_chunk),
                    compression="jpeg",
                    compressionargs={"level": self.jpeg_quality},
                    photometric=photometric,
                    resolution=resolution,
                    resolutionunit=tifffile.RESUNIT.CENTIMETER,
                    subfiletype=0,
                    metadata=None,
                )

            del mm_out
            tmp_tiff_path.rename(self.tiff_path)
            self._build_pyramid_pyvips()

            if self.verbose:
                print(f"  OME-TIFF written to: {self.tiff_path}", flush=True)

        finally:
            shutil.rmtree(tmp_dir_path, ignore_errors=True)


# ---------------------------------------------------------------------------
# Public API Convenience Wrappers
# ---------------------------------------------------------------------------


def process_wsi_to_ome_tiff(
    wsi_path: str | Path,
    tiff_path: str | Path,
    level: int,
    tile_size: int,
    generate: Callable[[np.ndarray], np.ndarray],
    stride: int | None = None,
    background_threshold: float = 0.70,
    background_value: float = 1.0,
    min_variance: float = 0.0,
    min_sat: float = 0.0,
    tissue_threshold: float = 0.2,
    use_tissue_mask: bool = False,
    blur_sigma: float | None = 64.0,
    output_channels: int = 3,
    jpeg_quality: int = 95,
    tiff_chunk: int = 512,
    batch_size: int = 1,
    tmp_dir: str | Path | None = None,
    backend: str = "auto",
    verbose: bool = False,
    **kwargs,
) -> None:
    """Convenience factory: instantiates FastWSITiffProcessor or GaussianWSITiffProcessor based on stride."""
    eff_stride = stride if stride is not None else tile_size
    if eff_stride == tile_size:
        processor: WSITiffProcessor = FastWSITiffProcessor(
            wsi_path=wsi_path,
            tiff_path=tiff_path,
            level=level,
            tile_size=tile_size,
            generate=generate,
            output_channels=output_channels,
            background_threshold=background_threshold,
            background_value=background_value,
            min_variance=min_variance,
            min_sat=min_sat,
            tissue_threshold=tissue_threshold,
            use_tissue_mask=use_tissue_mask,
            jpeg_quality=jpeg_quality,
            tiff_chunk=tiff_chunk,
            batch_size=batch_size,
            tmp_dir=tmp_dir,
            backend=backend,
            verbose=verbose,
        )
    else:
        processor = GaussianWSITiffProcessor(
            wsi_path=wsi_path,
            tiff_path=tiff_path,
            level=level,
            tile_size=tile_size,
            stride=eff_stride,
            generate=generate,
            blur_sigma=blur_sigma,
            output_channels=output_channels,
            background_threshold=background_threshold,
            background_value=background_value,
            min_variance=min_variance,
            min_sat=min_sat,
            tissue_threshold=tissue_threshold,
            use_tissue_mask=use_tissue_mask,
            jpeg_quality=jpeg_quality,
            tiff_chunk=tiff_chunk,
            batch_size=batch_size,
            tmp_dir=tmp_dir,
            backend=backend,
            verbose=verbose,
        )
    processor.process()

if __name__ == "__main__":
    import argparse
    import glob
    import os
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="WSI Tile Processor for inference generation.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to a single WSI or a directory of WSIs")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save output OME-TIFFs. Defaults to input dir.")
    parser.add_argument("--prefix", type=str, default="", help="If input_path is a dir, only process files starting with this prefix.")
    parser.add_argument("--model", type=str, default="identity", choices=["histdist", "identity"], help="Model to use for generation.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to the accelerate checkpoint dir (for HistDiST).")
    parser.add_argument("--level", type=int, default=1, help="Pyramid level to process.")
    parser.add_argument("--tile_size", type=int, default=512, help="Tile size.")
    parser.add_argument("--stride", type=int, default=None, help="Stride (defaults to tile_size).")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for generation.")
    parser.add_argument("--use_tissue_mask", action="store_true", help="Use a low-res global tissue mask to skip background tiles efficiently.")
    
    args = parser.parse_args()
    
    # Setup generator
    from generate import setup_generator
    generate_fn = setup_generator(
        model_name=args.model,
        checkpoint=args.checkpoint
    )
        
    if os.path.isdir(args.input_path):
        wsi_paths = []
        for ext in ("*.tiff", "*.tif", "*.ndpi", "*.svs"):
            for f in glob.glob(os.path.join(args.input_path, ext)):
                if args.prefix and not os.path.basename(f).startswith(args.prefix):
                    continue
                wsi_paths.append(f)
                
        print(f"Found {len(wsi_paths)} WSIs in {args.input_path} matching prefix '{args.prefix}'")
        for p in wsi_paths:
            out_dir = Path(args.output_dir) if args.output_dir else Path(p).parent
            out_dir.mkdir(parents=True, exist_ok=True)
            slide_name = Path(p).stem
            if slide_name.endswith('.ome'):
                slide_name = slide_name[:-4]
            out_tiff = out_dir / f"{slide_name}_reconstructed.ome.tiff"
            
            print(f"Processing: {p} -> {out_tiff}")
            process_wsi_to_ome_tiff(
                wsi_path=p,
                tiff_path=out_tiff,
                level=args.level,
                tile_size=args.tile_size,
                stride=args.stride,
                batch_size=args.batch_size,
                use_tissue_mask=args.use_tissue_mask,
                generate=generate_fn,
                verbose=True
            )
    else:
        out_dir = Path(args.output_dir) if args.output_dir else Path(args.input_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        slide_name = Path(args.input_path).stem
        if slide_name.endswith('.ome'):
            slide_name = slide_name[:-4]
        out_tiff = out_dir / f"{slide_name}_reconstructed.ome.tiff"
        
        print(f"Processing: {args.input_path} -> {out_tiff}")
        process_wsi_to_ome_tiff(
            wsi_path=args.input_path,
            tiff_path=out_tiff,
            level=args.level,
            tile_size=args.tile_size,
            stride=args.stride,
            batch_size=args.batch_size,
            use_tissue_mask=args.use_tissue_mask,
            generate=generate_fn,
            verbose=True
        )
