"""MCCL adapter for the centralized NumPy image-generation contract."""

from __future__ import annotations

import os

import numpy as np
import torch


_MCCL_GENERATOR = None
_MCCL_DEVICE = None
_MCCL_USE_BF16 = False


def load_mccl(checkpoint_dir: str, device: str | None = None) -> None:
    """Load the first model stored in an MCCL Accelerate checkpoint.

    MCCL training registers the generator first, followed by the discriminator
    and PatchNCE projection heads. Preparing only the generator therefore maps
    Accelerate's ``model.safetensors``/``pytorch_model.bin`` entry to the model
    needed for inference without constructing GigaPath or the training losses.
    """
    global _MCCL_GENERATOR, _MCCL_DEVICE, _MCCL_USE_BF16

    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"MCCL checkpoint directory not found: {checkpoint_dir}")

    from accelerate import Accelerator
    from src.models.MCCL.generator import ResnetGenerator

    accelerator = Accelerator()
    generator = ResnetGenerator(
        input_nc=3,
        output_nc=3,
        ngf=64,
        n_blocks=6,
    )
    generator = accelerator.prepare(generator)
    accelerator.load_state(checkpoint_dir)
    generator = accelerator.unwrap_model(generator)
    generator.eval()

    resolved_device = torch.device(device) if device else accelerator.device
    generator = generator.to(device=resolved_device)

    _MCCL_GENERATOR = generator
    _MCCL_DEVICE = resolved_device
    _MCCL_USE_BF16 = resolved_device.type == "cuda" and torch.cuda.is_bf16_supported()


def generate_mccl(tiles_np: np.ndarray) -> np.ndarray:
    """Generate IHC tiles from an RGB uint8 NHWC batch using MCCL."""
    if _MCCL_GENERATOR is None:
        raise RuntimeError("MCCL generator not loaded. Call load_mccl(checkpoint_dir) first.")

    tiles_np = np.asarray(tiles_np)
    is_unbatched = tiles_np.ndim == 3
    if is_unbatched:
        tiles_np = tiles_np[None, ...]
    if tiles_np.ndim != 4 or tiles_np.shape[-1] != 3:
        raise ValueError(
            "MCCL expects RGB tiles with shape (B, H, W, 3) or (H, W, 3); "
            f"got {tiles_np.shape}"
        )
    if tiles_np.dtype != np.uint8:
        raise TypeError(f"MCCL expects uint8 input tiles; got {tiles_np.dtype}")

    tiles_t = torch.from_numpy(np.ascontiguousarray(tiles_np))
    tiles_t = tiles_t.permute(0, 3, 1, 2).to(
        device=_MCCL_DEVICE,
        dtype=torch.float32,
    )
    tiles_t = tiles_t / 127.5 - 1.0

    with torch.inference_mode():
        with torch.autocast(
            device_type=_MCCL_DEVICE.type,
            dtype=torch.bfloat16,
            enabled=_MCCL_USE_BF16,
        ):
            pred_t = _MCCL_GENERATOR(tiles_t)

    pred_np = (
        ((pred_t.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return pred_np[0] if is_unbatched else pred_np
