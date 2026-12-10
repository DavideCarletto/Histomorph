"""
Inference generation functions for various models, wrapped to handle
NumPy -> Torch -> NumPy conversions for the WSI pipeline.
"""
from __future__ import annotations

import os
import torch
import numpy as np
from PIL import Image

# Global cache for the pipeline and device to avoid reloading per tile
_HISTDIST_PIPELINE = None
_HISTDIST_DEVICE = None

def load_histdist(checkpoint_dir: str, phikon_cache_dir: str | None = None, **kwargs):
    """Loads the HistDiST pipeline into global state.

    Also pre-warms schedulers and caches the unconditional CLIP embedding so
    that generate_histdist() has zero filesystem or transformer overhead per batch.
    """
    global _HISTDIST_PIPELINE, _HISTDIST_DEVICE

    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"HistDiST checkpoint directory not found: {checkpoint_dir}")

    from accelerate import Accelerator
    from src.models.histdist.pipeline import HistDiSTPipeline

    load_phikon = phikon_cache_dir is None
    print("[1/7] Instantiating HistDiSTPipeline (VAE + UNet + CLIP + Phikon + Schedulers)...", flush=True)
    pipeline = HistDiSTPipeline(
        pretrained_model_name_or_path="botp/stable-diffusion-v1-5",
        phikon_model_id="owkin/phikon",
        load_phikon=load_phikon,
    )
    print("[2/7] Pipeline instantiated. Preparing accelerator...", flush=True)

    accelerator = Accelerator()
    pipeline.unet = accelerator.prepare(pipeline.unet)
    print("[3/7] Loading checkpoint state...", flush=True)
    accelerator.load_state(checkpoint_dir)
    pipeline.unet = accelerator.unwrap_model(pipeline.unet)
    pipeline.eval()
    
    device = torch.device(kwargs["device"]) if kwargs.get("device") else accelerator.device

    if device.type == "cuda" and os.environ.get("HISTDIST_NO_COMPILE", "0") != "1":
        print("[3.5/7] Compiling UNet with torch.compile for faster inference...", flush=True)
        from torch import _dynamo
        _dynamo.config.suppress_errors = True
        pipeline.unet = torch.compile(pipeline.unet, mode="reduce-overhead", fullgraph=True)
    print("[4/7] Checkpoint loaded. Moving pipeline to device...", flush=True)

    pipeline = pipeline.to(device)
    print(f"[5/7] Pipeline on {device}. Casting to reduced precision...", flush=True)

    if device.type == "cuda":
        pt_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        pt_dtype = torch.float32
    pipeline.vae.to(pt_dtype)
    if pipeline._phikon_loaded:
        pipeline.phikon.to(pt_dtype)
    print(f"[6/7] Dtype cast done ({pt_dtype}). Storing globals...", flush=True)

    _HISTDIST_PIPELINE = pipeline
    _HISTDIST_DEVICE = device
    print(f"[7/7] ✅ HistDiST loaded on {device} ({pt_dtype})", flush=True)


def generate_histdist(tiles_np: np.ndarray, num_steps_inversion: int = 50, num_steps_denoising: int = 50, skip_inversion: bool = True) -> np.ndarray:
    """
    Generate IHC prediction from H&E tiles.
    Args:
        tiles_np: NumPy array of shape (B, H, W, 3) or (H, W, 3), dtype uint8.
    Returns:
        NumPy array of IHC predictions, same shape and dtype.
    """
    global _HISTDIST_PIPELINE, _HISTDIST_DEVICE
    if _HISTDIST_PIPELINE is None:
        raise RuntimeError("HistDiST pipeline not loaded. Call load_histdist(checkpoint_dir) first.")

    is_unbatched = tiles_np.ndim == 3
    if is_unbatched:
        tiles_np = np.expand_dims(tiles_np, axis=0)

    # numpy uint8 [0, 255] -> torch bfloat16 [0, 1] -> [B, 3, H, W]
    pt_dtype = next(_HISTDIST_PIPELINE.vae.parameters()).dtype
    tiles_t = (
        torch.from_numpy(np.ascontiguousarray(tiles_np))
        .permute(0, 3, 1, 2)
        .to(device=_HISTDIST_DEVICE, dtype=pt_dtype)
        .div(255.0)
    )
    # Map from [0, 1] to [-1, 1] as expected by SD VAE and pipeline.generate()
    tiles_t = tiles_t * 2.0 - 1.0

    with torch.no_grad():
        with torch.autocast(
            device_type=_HISTDIST_DEVICE.type,
            dtype=pt_dtype,
            enabled=(_HISTDIST_DEVICE.type == "cuda"),
        ):
            pred_t = _HISTDIST_PIPELINE.generate(
                tiles_t,
                num_steps_inversion=num_steps_inversion,
                num_steps_denoising=num_steps_denoising,
                phikon_embeds=None,
                show_progress=False,
                skip_inversion=skip_inversion,
            )

    # torch float [0, 1] [B, 3, H, W] -> numpy uint8 [0, 255] [B, H, W, 3]
    pred_np = (
        pred_t.float().clamp(0.0, 1.0).permute(0, 2, 3, 1).mul(255).byte().cpu().numpy()
    )

    return pred_np[0] if is_unbatched else pred_np
