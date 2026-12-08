"""UNIStainNet adapter for the centralized NumPy image-generation contract.

Mirrors the pattern of mccl_generate.py / histdist_generate.py.
Loaded via ``setup_generator("unistainnet", checkpoint=..., device=...)``
from scripts/eval/01_run_inference.py and any other centralized caller.

Contract
--------
* ``load_unistainnet(checkpoint_path, device=None)``
  Loads the Lightning checkpoint into global state. Only the generator_ema
  weights and the trainer hparams are restored; the UNI backbone is re-loaded
  lazily from HuggingFace (same as training — excluded from the checkpoint by
  ``on_save_checkpoint`` / ``on_load_checkpoint``).

* ``generate_unistainnet(tiles_np)``
  Accepts a NumPy uint8 NHWC batch and returns a uint8 NHWC batch of the same
  shape. Extracts UNI features on-the-fly (same path as the training forward).
  Uses bfloat16 on CUDA devices that support it.
"""

from __future__ import annotations

import numpy as np
import torch

_UNI_TRAINER = None
_UNI_DEVICE: torch.device | None = None
_UNI_USE_BF16: bool = False
_UNI_GUIDANCE_SCALE: float = 1.0  # 1.0 = legacy behaviour (null-class, unconditional)
_UNI_POSITIVE_CLASS: int = 1  # "DAB-positive" class id, see complete_dataset.py label derivation


def set_guidance_scale(scale: float) -> None:
    """Set the classifier-free-guidance scale used by generate_unistainnet.

    scale <= 1.0 reproduces the original unconditional (null-class) inference.
    scale > 1.0 extrapolates from the unconditional prediction toward the
    DAB-positive class prediction via trainer.generate() (see UNIStainNetTrainer.generate).
    """
    global _UNI_GUIDANCE_SCALE
    _UNI_GUIDANCE_SCALE = float(scale)


def load_unistainnet(checkpoint_path: str, device: str | torch.device | None = None) -> None:
    """Load a UNIStainNet Lightning checkpoint into global state.

    Parameters
    ----------
    checkpoint_path:
        Path to a ``.ckpt`` file produced by ModelCheckpoint (e.g. ``last.ckpt``
        or ``epoch=049-lpips=0.1234.ckpt``).
    device:
        Target device string or ``torch.device``.  Defaults to CUDA if available.
    """
    global _UNI_TRAINER, _UNI_DEVICE, _UNI_USE_BF16
    import os

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"UNIStainNet checkpoint not found: {checkpoint_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # Import here to avoid circular deps and to keep the module lightweight
    # when used in CPU-only environments.
    from src.train.UNIStainNet.trainer import UNIStainNetTrainer

    # Lightning restores all hparams from the checkpoint; UNI backbone weights
    # are NOT stored in the checkpoint (excluded by on_save_checkpoint) and are
    # loaded lazily on first forward pass from HuggingFace Hub.
    trainer = UNIStainNetTrainer.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        strict=False,          # UNI backbone keys are absent → strict=False
    )
    trainer.eval()
    trainer = trainer.to(device)

    _UNI_TRAINER = trainer
    _UNI_DEVICE = device
    _UNI_USE_BF16 = (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    print(f"[UNIStainNet] Loaded checkpoint: {checkpoint_path}")
    print(f"[UNIStainNet] Device: {device} | bfloat16: {_UNI_USE_BF16}")


def generate_unistainnet(tiles_np: np.ndarray) -> np.ndarray:
    """Generate IHC tiles from RGB H&E uint8 NHWC tiles using UNIStainNet.

    Parameters
    ----------
    tiles_np:
        NumPy array, shape ``(B, H, W, 3)`` or ``(H, W, 3)``, dtype ``uint8``,
        values in ``[0, 255]``.

    Returns
    -------
    NumPy array of the same shape and dtype as the input.
    """
    if _UNI_TRAINER is None:
        raise RuntimeError(
            "UNIStainNet not loaded. Call load_unistainnet(checkpoint_path) first."
        )

    tiles_np = np.asarray(tiles_np)
    is_unbatched = tiles_np.ndim == 3
    if is_unbatched:
        tiles_np = tiles_np[None, ...]

    if tiles_np.ndim != 4 or tiles_np.shape[-1] != 3:
        raise ValueError(
            f"UNIStainNet expects RGB tiles with shape (B, H, W, 3) or (H, W, 3); "
            f"got {tiles_np.shape}"
        )
    if tiles_np.dtype != np.uint8:
        raise TypeError(
            f"UNIStainNet expects uint8 input tiles; got {tiles_np.dtype}"
        )

    # uint8 [0,255] NHWC → float32 [-1,1] NCHW
    tiles_t = (
        torch.from_numpy(np.ascontiguousarray(tiles_np))
        .permute(0, 3, 1, 2)          # NHWC → NCHW
        .float()
        .div(127.5)
        .sub(1.0)
        .to(_UNI_DEVICE)
    )

    with torch.inference_mode():
        with torch.autocast(
            device_type=_UNI_DEVICE.type,
            dtype=torch.bfloat16,
            enabled=_UNI_USE_BF16,
        ):
            # _extract_uni_features + generator_ema forward (same as val step)
            uni_features = _UNI_TRAINER._extract_uni_features(tiles_t)
            B = tiles_t.shape[0]
            if _UNI_GUIDANCE_SCALE <= 1.0:
                # Legacy behaviour: null class (2), unconditional, no CFG.
                labels = torch.full(
                    (B,), _UNI_TRAINER.hparams.null_class,
                    dtype=torch.long, device=_UNI_DEVICE,
                )
                pred_t = _UNI_TRAINER.generator_ema(tiles_t, uni_features, labels)
            else:
                # CFG: extrapolate from unconditional toward the DAB-positive class.
                labels = torch.full(
                    (B,), _UNI_POSITIVE_CLASS,
                    dtype=torch.long, device=_UNI_DEVICE,
                )
                pred_t = _UNI_TRAINER.generate(
                    tiles_t, uni_features, labels,
                    guidance_scale=_UNI_GUIDANCE_SCALE,
                )

    # float [-1,1] NCHW → uint8 [0,255] NHWC
    pred_np = (
        ((pred_t.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)           # NCHW → NHWC
        .cpu()
        .numpy()
    )

    return pred_np[0] if is_unbatched else pred_np

