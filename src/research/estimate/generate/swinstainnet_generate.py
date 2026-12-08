"""SwinStainNet (SwinNet) adapter for the centralized NumPy image-generation contract."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml


_SWIN_MODEL = None
_SWIN_DEVICE = None
_SWIN_USE_BF16 = False
_SWIN_OUTPUT_ACTIVATION = "tanh"


def _load_state_dict_from_path(checkpoint_path: str) -> dict:
    """Load a state_dict from a file (.pt/.pth/.safetensors) or Accelerate directory."""
    p = Path(checkpoint_path)
    if p.is_dir():
        for candidate in ("model.safetensors", "pytorch_model.bin", "model.pt", "best_model.pt"):
            cpath = p / candidate
            if cpath.exists():
                p = cpath
                break
        else:
            raise FileNotFoundError(
                f"No model weight file found inside SwinStainNet checkpoint directory: {checkpoint_path}"
            )

    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p), device="cpu")

    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model", "generator"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def load_swinstainnet(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    device: Optional[str] = None,
) -> None:
    """Load a trained SwinStainNet model for inference."""
    global _SWIN_MODEL, _SWIN_DEVICE, _SWIN_USE_BF16, _SWIN_OUTPUT_ACTIVATION

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"SwinStainNet checkpoint not found: {checkpoint_path}")

    from src.models.SwinStainNet import SwinStainNet

    cfg: dict = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    output_activation = str(cfg.get("output_activation", "tanh")).lower()

    model = SwinStainNet(
        ctranspath_model_name=cfg.get("ctranspath_model_name", "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath"),
        ctranspath_pretrained=False,
        encoder_input_size=int(cfg.get("encoder_input_size", 224)),
        structure_channels=int(cfg.get("structure_channels", 64)),
        use_final_context_fusion=bool(cfg.get("use_final_context_fusion", True)),
        use_multiscale_context_gates=bool(cfg.get("use_multiscale_context_gates", False)),
        use_deep_edge_supervision=bool(cfg.get("use_deep_edge_supervision", False)),
        use_dab_guided_rgb=bool(cfg.get("use_dab_guided_rgb", True)),
        use_dab_presence_head=bool(cfg.get("use_dab_presence_head", False)),
        use_dab_presence_gate=bool(cfg.get("use_dab_presence_gate", False)),
        normalize_ctranspath_input=bool(cfg.get("normalize_ctranspath_input", True)),
        output_activation=output_activation,
    )

    state_dict = _load_state_dict_from_path(checkpoint_path)
    # Strip DDP 'module.' / torch.compile '_orig_mod.' prefixes if present
    cleaned = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            continue
        ck = k
        for prefix in ("module.", "_orig_mod."):
            if ck.startswith(prefix):
                ck = ck[len(prefix):]
        cleaned[ck] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"[SwinStainNet] Warning: {len(missing)} missing keys when loading checkpoint (first 5: {missing[:5]}).")
    if unexpected:
        print(f"[SwinStainNet] Warning: {len(unexpected)} unexpected keys when loading checkpoint (first 5: {unexpected[:5]}).")

    if device is None:
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)

    model.eval().to(resolved_device)

    _SWIN_MODEL = model
    _SWIN_DEVICE = resolved_device
    _SWIN_USE_BF16 = resolved_device.type == "cuda" and torch.cuda.is_bf16_supported()
    _SWIN_OUTPUT_ACTIVATION = output_activation


@torch.no_grad()
def generate_swinstainnet(tiles_np: np.ndarray) -> np.ndarray:
    """Generate virtual IHC tiles from an RGB uint8 NHWC batch using SwinStainNet."""
    if _SWIN_MODEL is None:
        raise RuntimeError("SwinStainNet not loaded. Call load_swinstainnet(checkpoint_path) first.")

    tiles_np = np.asarray(tiles_np)
    is_unbatched = tiles_np.ndim == 3
    if is_unbatched:
        tiles_np = tiles_np[None, ...]
    if tiles_np.ndim != 4 or tiles_np.shape[-1] != 3:
        raise ValueError(f"SwinStainNet expects RGB tiles with shape (B, H, W, 3); got {tiles_np.shape}")
    if tiles_np.dtype != np.uint8:
        raise TypeError(f"SwinStainNet expects uint8 input tiles; got {tiles_np.dtype}")

    # uint8 [0, 255] NHWC -> float32 [-1, 1] NCHW (as expected by SwinStainNet)
    x = (
        torch.from_numpy(np.ascontiguousarray(tiles_np))
        .permute(0, 3, 1, 2)
        .float()
        .to(_SWIN_DEVICE)
        .div(127.5)
        .sub(1.0)
    )

    if _SWIN_USE_BF16:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = _SWIN_MODEL(x)
    else:
        out = _SWIN_MODEL(x)

    if isinstance(out, dict):
        pred = out.get("rgb", out.get("pred", next(iter(out.values()))))
    elif isinstance(out, (tuple, list)):
        pred = out[0]
    else:
        pred = out

    if _SWIN_OUTPUT_ACTIVATION == "tanh":
        pred = (pred.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    else:
        pred = pred.float().clamp(0.0, 1.0)
    out_np = (pred.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return out_np[0] if is_unbatched else out_np
