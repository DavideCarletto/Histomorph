from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import torch
import wandb
from accelerate import PartialState
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from src.dataloader.complete_dataset import HistologyCompletePatchDataset
from src.models.SwinStainNet.model import SwinStainNet
from src.train.SwinStainNet.trainer import SwinStainNetTrainer


class _SwinStainNetDataset(HistologyCompletePatchDataset):
    """Rescales [0, 1] tensors from HistologyCompletePatchDataset to [-1, 1] for SwinStainNet."""

    def __getitem__(self, idx: int):
        sample = super().__getitem__(idx)
        sample["HE"] = sample["HE"] * 2.0 - 1.0
        sample["IHC"] = sample["IHC"] * 2.0 - 1.0
        return sample


DEFAULT_CONFIG = {
    # Data. On the cluster, prefer --dataset_root or DATASET_PATH.
    "dataset_root": None,
    "splits_config": "yaml_configs/splits/fold_0.yaml",
    "image_size": 512,
    "crop_size": 512,
    "num_workers": 4,
    "train_split": "train",
    "val_split": "val",
    "seed": 42,
    "sampling_ratio": 1.0,
    "sampler_type": "class",
    "dab_stratified_threshold": 0.0202277481349,
    "dab_stratified_low_ratio": 0.05,
    "dab_stratified_high_ratio": 0.25,
    "dab_stratified_bucket_weights": "1:1:1:1",
    "dab_stratified_pixel_stride": 4,
    "dab_stratified_zero_baseline": True,
    "hard_negative_manifest": None,
    "hard_negative_weight": 1.0,
    "augment_ihc_target": False,
    "max_samples": None,
    "max_samples_val": None,

    # SwinStainNet-CTransPath architecture.
    # The model combines a CTransPath semantic encoder, a full-resolution
    # structural branch, context fusion, optional DAB-guided RGB fusion, and
    # optional auxiliary DAB/presence heads.
    "ctranspath_model_name": "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
    "ctranspath_pretrained": True,
    "ctranspath_checkpoint": None,
    "encoder_input_size": 224,
    "freeze_encoder": True,
    "encoder_trainable_stages": 0,
    "encoder_lr_scale": 0.1,
    "decoder_channels": 256,
    "use_structure_branch": True,
    "structure_channels": 64,
    "use_final_context_fusion": True,
    "final_context_gate_bias": -2.0,
    "use_multiscale_context_gates": False,
    "multiscale_context_gate_bias": -1.0,
    "context_gate_scale_init": 1.0,
    "use_deep_edge_supervision": False,
    "use_dab_guided_rgb": True,
    "dab_rgb_fusion_scale_init": 1.0,
    "use_dab_presence_head": False,
    "use_dab_presence_gate": False,
    "normalize_ctranspath_input": True,
    "output_activation": "tanh",

    # Legacy architecture fields accepted by older configs. They are ignored by
    # the current CTransPath-backed implementation.
    "patch_size": 4,
    "embed_dim": 96,
    "window_size": 8,
    "encoder_depths": [2, 2, 6, 2],
    "encoder_heads": [3, 6, 12, 24],
    "decoder_depths": [2, 2, 2],
    "decoder_heads": [12, 6, 3],
    "mlp_ratio": 4.0,
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.1,

    # Training.
    "batch_size": 4,
    "num_epochs": 50,
    "precision": "bfloat16",
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "warmup_epochs": 5,
    "gradient_accumulation_steps": 1,
    "log_steps": 50,
    "lpips_size": 128,
    "min_lr": 1e-6,

    # Loss weights for the selected two-stage recipe. The morphology anchor uses
    # L1, SSIM, RGB edge, LPIPS, and deep hematoxylin edge supervision. DAB-aware
    # refinement adds RGB region penalties plus auxiliary DAB/presence losses.
    "lambda_l1": 1.0,
    "lambda_ssim": 0.5,
    "lambda_edge": 0.0,
    "lambda_deep_hematoxylin_edge": 0.0,
    "deep_hematoxylin_edge_weights": "0.25,0.5,1.0",
    "lambda_lpips": 1.0,

    # Experimental morphology/statistical losses retained for reproducibility.
    # They were used in ablations but were not selected for the final recipe.
    "lambda_deep_edge": 0.0,
    "deep_edge_weights": "0.25,0.5,1.0",
    "lambda_hematoxylin_edge": 0.0,
    "lambda_hematoxylin_ms_ssim": 0.0,
    "lambda_rgb_color_stats": 0.0,
    "lambda_stain_color_stats": 0.0,
    "lambda_ihc_background_color_stats": 0.0,
    "lambda_pathology_feature": 0.0,
    "pathology_feature_weights": "1,1,1,1",

    # DAB-aware losses for CYP11B2 signal consistency.
    "lambda_dab_positive": 0.0,
    "lambda_dab_false_positive": 0.0,
    "lambda_dab_aux_area": 0.0,
    "lambda_dab_aux_false_positive": 0.0,
    "lambda_dab_aux_focal_tversky": 0.0,
    "lambda_dab_aux_focal_bce": 0.0,
    "lambda_dab_presence": 0.0,
    "lambda_dab_negative_patch": 0.0,
    "lambda_dab_aux_negative_patch": 0.0,
    "dab_presence_area_threshold": 0.01,
    "dab_aux_focal_bce_alpha": 0.75,
    "dab_aux_focal_bce_gamma": 2.0,
    "dab_focal_tversky_alpha": 0.7,
    "dab_focal_tversky_beta": 0.3,
    "dab_focal_tversky_gamma": 1.33,
    "dab_positive_normalization": "abs",
    "dab_positive_abs_scale": 1.0,
    "dab_positive_threshold": 0.25,
    "dab_positive_sharpness": 20.0,

    # Experimental DAB losses retained for reproducibility. They tested direct
    # reconstruction, intensity, block, and weighted DAB constraints, but were
    # not part of the final selected SwiNet training recipe.
    "lambda_dab": 0.0,
    "lambda_dab_positive_intensity": 0.0,
    "lambda_dab_area": 0.0,
    "lambda_dab_focal_tversky": 0.0,
    "lambda_dab_aux": 0.0,
    "lambda_dab_aux_positive": 0.0,
    "lambda_dab_aux_block": 0.0,
    "lambda_dab_presence_negative": 0.0,
    "lambda_dab_weighted_recon": 0.0,
    "dab_weighted_recon_power": 1.0,
    "dab_weighted_recon_source": "norm",
    "dab_weighted_recon_abs_scale": 1.0,
    "lambda_dab_block": 0.0,
    "lambda_dab_continuous_block": 0.0,
    "lambda_dab_aux_continuous_block": 0.0,
    "dab_block_size": 32,

    # Logging/checkpointing.
    "checkpoint_dir": "weights/swinstainnet",
    "save_every": 10,
    "val_every": 1,
    "wandb_project": "SwinNet",
    "wandb_entity": None,
    "wandb_group": None,
    "wandb_run_name": "SwinStainNet-CTransPath-UNet-Run1",
    "resume_from_checkpoint": None,
    "pretrained_weights": None,
    "trainable_scope": "all",
}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_config(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_int_list(value: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def resolve_precision(requested: str) -> str:
    requested = requested.lower()
    if requested in {"bfloat16", "bf16"}:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return "bfloat16"
        print("bfloat16 requested but unsupported; falling back to float32.")
        return "float32"
    if requested in {"float32", "fp32"}:
        return "float32"
    raise ValueError(f"Unsupported precision: {requested}")


def build_model(cfg: dict) -> SwinStainNet:
    return SwinStainNet(
        image_size=cfg["image_size"],
        ctranspath_model_name=cfg["ctranspath_model_name"],
        ctranspath_pretrained=bool(cfg["ctranspath_pretrained"]),
        ctranspath_checkpoint=cfg.get("ctranspath_checkpoint"),
        encoder_input_size=int(cfg["encoder_input_size"]),
        freeze_encoder=bool(cfg["freeze_encoder"]),
        encoder_trainable_stages=int(cfg["encoder_trainable_stages"]),
        decoder_channels=int(cfg["decoder_channels"]),
        use_structure_branch=bool(cfg["use_structure_branch"]),
        structure_channels=int(cfg["structure_channels"]),
        use_final_context_fusion=bool(cfg["use_final_context_fusion"]),
        final_context_gate_bias=float(cfg["final_context_gate_bias"]),
        use_multiscale_context_gates=bool(cfg["use_multiscale_context_gates"]),
        multiscale_context_gate_bias=float(cfg["multiscale_context_gate_bias"]),
        context_gate_scale_init=float(cfg["context_gate_scale_init"]),
        use_deep_edge_supervision=bool(cfg["use_deep_edge_supervision"]),
        use_dab_guided_rgb=bool(cfg["use_dab_guided_rgb"]),
        dab_rgb_fusion_scale_init=float(cfg["dab_rgb_fusion_scale_init"]),
        use_dab_presence_head=bool(cfg["use_dab_presence_head"]),
        use_dab_presence_gate=bool(cfg["use_dab_presence_gate"]),
        normalize_ctranspath_input=bool(cfg["normalize_ctranspath_input"]),
        output_activation=cfg["output_activation"],
    )


def _find_weight_file(path: str) -> str:
    if os.path.isfile(path):
        return path

    if not os.path.isdir(path):
        raise FileNotFoundError(f"pretrained_weights path not found: {path}")

    latest_path = os.path.join(path, "latest_checkpoint")
    if os.path.isdir(latest_path):
        path = latest_path

    preferred_names = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.bin",
        "model.pt",
        "model.pth",
        "checkpoint.pt",
        "checkpoint.pth",
    )
    for name in preferred_names:
        candidate = os.path.join(path, name)
        if os.path.isfile(candidate):
            return candidate

    valid_exts = (".safetensors", ".bin", ".pt", ".pth")
    excluded_prefixes = ("optimizer", "scheduler", "random_states", "scaler", "custom_state")
    for name in sorted(os.listdir(path)):
        lower = name.lower()
        if lower.endswith(valid_exts) and not lower.startswith(excluded_prefixes):
            return os.path.join(path, name)

    raise FileNotFoundError(f"No model weight file found under: {path}")


def _load_weight_file(path: str) -> dict:
    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "A .safetensors checkpoint was provided, but safetensors is not installed."
            ) from exc
        return load_file(path, device="cpu")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        return checkpoint
    raise TypeError(f"Unsupported checkpoint format in {path}: {type(checkpoint)!r}")


def load_pretrained_weights(model: SwinStainNet, path: str) -> None:
    weight_file = _find_weight_file(path)
    state_dict = _load_weight_file(weight_file)
    cleaned_state = {}
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        clean_key = key
        for prefix in ("module.", "_orig_mod."):
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix):]
        cleaned_state[clean_key] = value

    missing, unexpected = model.load_state_dict(cleaned_state, strict=False)
    print(f"Loaded pretrained SwinStainNet weights from: {weight_file}")
    print(f"  missing keys: {len(missing)} | unexpected keys: {len(unexpected)}")
    if unexpected:
        print(f"  first unexpected keys: {unexpected[:5]}")
    if missing:
        print(f"  first missing keys: {missing[:5]}")


def apply_trainable_scope(model: SwinStainNet, scope: str) -> None:
    scope = (scope or "all").lower()
    if scope == "all":
        return

    allowed_scopes = {"dab_aux", "dab_fusion", "dab_rgb_head"}
    if scope not in allowed_scopes:
        raise ValueError(
            f"Unsupported trainable_scope={scope!r}. "
            f"Choose one of: all, {', '.join(['dab_aux', 'dab_fusion', 'dab_rgb_head'])}."
        )

    trainable_prefixes = ["decoder.dab_head", "decoder.dab_presence_head"]
    if scope in {"dab_fusion", "dab_rgb_head"}:
        trainable_prefixes.extend([
            "decoder.dab_rgb_fusion",
            "decoder.dab_rgb_fusion_scale",
        ])
    if scope == "dab_rgb_head":
        trainable_prefixes.append("decoder.rgb_head")

    total_params = 0
    trainable_params = 0
    trainable_names = []
    for name, param in model.named_parameters():
        total_params += param.numel()
        is_trainable = any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in trainable_prefixes
        )
        param.requires_grad = is_trainable
        if is_trainable:
            trainable_params += param.numel()
            trainable_names.append(name)

    if trainable_params == 0:
        raise RuntimeError(
            f"trainable_scope={scope!r} did not match any model parameters. "
            f"Expected prefixes: {trainable_prefixes}"
        )

    print(
        f"Applied trainable_scope={scope}: "
        f"{trainable_params:,}/{total_params:,} parameters trainable."
    )
    print(f"  trainable prefixes: {trainable_prefixes}")
    print(f"  first trainable parameters: {trainable_names[:8]}")


def build_optimizer(model: SwinStainNet, cfg: dict) -> torch.optim.Optimizer:
    lr = float(cfg.get("lr", 1e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    encoder_lr_scale = float(cfg.get("encoder_lr_scale", 0.1))

    encoder_ids = {id(param) for param in model.encoder_parameters()}
    encoder_params = [
        param for param in model.parameters()
        if param.requires_grad and id(param) in encoder_ids
    ]
    decoder_params = [
        param for param in model.parameters()
        if param.requires_grad and id(param) not in encoder_ids
    ]

    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": lr, "weight_decay": weight_decay})
    if encoder_params:
        param_groups.append({
            "params": encoder_params,
            "lr": lr * encoder_lr_scale,
            "weight_decay": weight_decay,
        })
    if not param_groups:
        raise RuntimeError("No trainable SwinStainNet parameters found.")
    return torch.optim.AdamW(param_groups)


def build_dataloaders(cfg: dict):
    from src.dataloader.dataloader_complete import (
        create_balanced_dataloader,
        create_normal_dataloader,
    )

    splits_config = cfg.get("splits_config")
    if not splits_config:
        raise ValueError("splits_config must be set (e.g. --splits_config yaml_configs/splits/fold_0.yaml).")

    target_dab_high_fraction = float(cfg.get("target_dab_high_fraction", 0.5))
    dab_high_threshold = float(cfg.get("dab_stratified_threshold", 0.02))

    train_loader = create_balanced_dataloader(
        dataset_root=cfg["dataset_root"],
        splits_config=splits_config,
        split=cfg.get("train_split", "train"),
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        seed=cfg["seed"],
        target_dab_high_fraction=target_dab_high_fraction,
        dataset_cls=_SwinStainNetDataset,
        max_samples=cfg.get("max_samples"),
        dab_high_threshold=dab_high_threshold,
    )
    val_loader = create_normal_dataloader(
        dataset_root=cfg["dataset_root"],
        splits_config=splits_config,
        split=cfg.get("val_split", "val"),
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        seed=cfg["seed"],
        dataset_cls=_SwinStainNetDataset,
        max_samples=cfg.get("max_samples_val"),
        dab_high_threshold=dab_high_threshold,
    )
    return train_loader, val_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SwinStainNet")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML override. Defaults are defined in this script.")
    parser.add_argument("--dataset_root", type=str, default=None, help="Override dataset_root from YAML or DATASET_PATH.")
    parser.add_argument("--splits_config", type=str, default=None, help="Path to YAML fold split config.")
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--crop_size", type=int, default=None)
    parser.add_argument("--train_split", type=str, default=None)
    parser.add_argument("--val_split", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sampling_ratio", type=float, default=None)
    parser.add_argument("--sampler_type", type=str, default=None, choices=["class", "dab_stratified"])
    parser.add_argument("--dab_stratified_threshold", type=float, default=None)
    parser.add_argument("--dab_stratified_low_ratio", type=float, default=None)
    parser.add_argument("--dab_stratified_high_ratio", type=float, default=None)
    parser.add_argument("--dab_stratified_bucket_weights", type=str, default=None)
    parser.add_argument("--dab_stratified_pixel_stride", type=int, default=None)
    parser.add_argument(
        "--dab_stratified_zero_baseline",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--hard_negative_manifest", type=str, default=None)
    parser.add_argument("--hard_negative_weight", type=float, default=None)
    parser.add_argument("--augment_ihc_target", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument(
        "--pretrained_weights",
        type=str,
        default=None,
        help="Load only model weights before training; optimizer and scheduler start from scratch.",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_samples_val", type=int, default=None)
    parser.add_argument("--ctranspath_model_name", type=str, default=None)
    parser.add_argument("--ctranspath_pretrained", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ctranspath_checkpoint", type=str, default=None)
    parser.add_argument("--encoder_input_size", type=int, default=None)
    parser.add_argument("--freeze_encoder", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--encoder_trainable_stages", type=int, default=None)
    parser.add_argument("--encoder_lr_scale", type=float, default=None)
    parser.add_argument("--decoder_channels", type=int, default=None)
    parser.add_argument("--use_structure_branch", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--structure_channels", type=int, default=None)
    parser.add_argument("--use_final_context_fusion", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--final_context_gate_bias", type=float, default=None)
    parser.add_argument("--use_multiscale_context_gates", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--multiscale_context_gate_bias", type=float, default=None)
    parser.add_argument("--context_gate_scale_init", type=float, default=None)
    parser.add_argument("--use_deep_edge_supervision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_dab_guided_rgb", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dab_rgb_fusion_scale_init", type=float, default=None)
    parser.add_argument("--use_dab_presence_head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_dab_presence_gate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--normalize_ctranspath_input", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--encoder_depths", type=str, default=None, help="Comma-separated list, e.g. 2,2,6,2.")
    parser.add_argument("--encoder_heads", type=str, default=None, help="Comma-separated list, e.g. 3,6,12,24.")
    parser.add_argument("--decoder_depths", type=str, default=None, help="Comma-separated list, e.g. 2,2,2.")
    parser.add_argument("--decoder_heads", type=str, default=None, help="Comma-separated list, e.g. 12,6,3.")
    parser.add_argument("--mlp_ratio", type=float, default=None)
    parser.add_argument("--drop_rate", type=float, default=None)
    parser.add_argument("--attn_drop_rate", type=float, default=None)
    parser.add_argument("--drop_path_rate", type=float, default=None)
    parser.add_argument("--output_activation", type=str, default=None, choices=["tanh", "sigmoid", "none"])
    parser.add_argument("--precision", type=str, default=None, choices=["float32", "fp32", "bfloat16", "bf16"])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--log_steps", type=int, default=None)
    parser.add_argument("--lpips_size", type=int, default=None)
    parser.add_argument("--min_lr", type=float, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--val_every", type=int, default=None)
    parser.add_argument("--lambda_l1", type=float, default=None)
    parser.add_argument("--lambda_ssim", type=float, default=None)
    parser.add_argument("--lambda_edge", type=float, default=None)
    parser.add_argument("--lambda_deep_hematoxylin_edge", type=float, default=None)
    parser.add_argument("--deep_hematoxylin_edge_weights", type=str, default=None)
    parser.add_argument("--lambda_lpips", type=float, default=None)
    parser.add_argument("--lambda_deep_edge", type=float, default=None)
    parser.add_argument("--deep_edge_weights", type=str, default=None)
    parser.add_argument("--lambda_hematoxylin_edge", type=float, default=None)
    parser.add_argument("--lambda_hematoxylin_ms_ssim", type=float, default=None)
    parser.add_argument("--lambda_rgb_color_stats", type=float, default=None)
    parser.add_argument("--lambda_stain_color_stats", type=float, default=None)
    parser.add_argument("--lambda_ihc_background_color_stats", type=float, default=None)
    parser.add_argument("--lambda_pathology_feature", type=float, default=None)
    parser.add_argument("--pathology_feature_weights", type=str, default=None)
    parser.add_argument("--lambda_dab_positive", type=float, default=None)
    parser.add_argument("--lambda_dab_false_positive", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_area", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_false_positive", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_focal_tversky", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_focal_bce", type=float, default=None)
    parser.add_argument("--lambda_dab_presence", type=float, default=None)
    parser.add_argument("--lambda_dab_negative_patch", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_negative_patch", type=float, default=None)
    parser.add_argument("--dab_presence_area_threshold", type=float, default=None)
    parser.add_argument("--dab_aux_focal_bce_alpha", type=float, default=None)
    parser.add_argument("--dab_aux_focal_bce_gamma", type=float, default=None)
    parser.add_argument("--dab_focal_tversky_alpha", type=float, default=None)
    parser.add_argument("--dab_focal_tversky_beta", type=float, default=None)
    parser.add_argument("--dab_focal_tversky_gamma", type=float, default=None)
    parser.add_argument("--dab_positive_normalization", type=str, default=None, choices=["abs", "max"])
    parser.add_argument("--dab_positive_abs_scale", type=float, default=None)
    parser.add_argument("--dab_positive_threshold", type=float, default=None)
    parser.add_argument("--dab_positive_sharpness", type=float, default=None)
    parser.add_argument("--lambda_dab", type=float, default=None)
    parser.add_argument("--lambda_dab_positive_intensity", type=float, default=None)
    parser.add_argument("--lambda_dab_area", type=float, default=None)
    parser.add_argument("--lambda_dab_focal_tversky", type=float, default=None)
    parser.add_argument("--lambda_dab_aux", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_positive", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_block", type=float, default=None)
    parser.add_argument("--lambda_dab_presence_negative", type=float, default=None)
    parser.add_argument("--lambda_dab_weighted_recon", type=float, default=None)
    parser.add_argument("--dab_weighted_recon_power", type=float, default=None)
    parser.add_argument("--dab_weighted_recon_source", type=str, default=None, choices=["norm", "abs"])
    parser.add_argument("--dab_weighted_recon_abs_scale", type=float, default=None)
    parser.add_argument("--lambda_dab_block", type=float, default=None)
    parser.add_argument("--lambda_dab_continuous_block", type=float, default=None)
    parser.add_argument("--lambda_dab_aux_continuous_block", type=float, default=None)
    parser.add_argument("--dab_block_size", type=int, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--run_group", type=str, default=None)
    parser.add_argument(
        "--trainable_scope",
        type=str,
        default=None,
        choices=["all", "dab_aux", "dab_fusion", "dab_rgb_head"],
        help=(
            "Restrict SwinStainNet optimization. 'all' keeps standard training; "
            "'dab_aux' trains only auxiliary DAB/presence heads; 'dab_fusion' "
            "also trains DAB-to-RGB fusion; 'dab_rgb_head' also trains RGB head."
        ),
    )
    parser.add_argument("--no_wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    cfg = DEFAULT_CONFIG.copy()
    if args.config:
        cfg.update(load_config(args.config))

    for key in (
        "checkpoint_dir",
        "splits_config",
        "image_size",
        "crop_size",
        "train_split",
        "val_split",
        "seed",
        "sampling_ratio",
        "sampler_type",
        "dab_stratified_threshold",
        "dab_stratified_low_ratio",
        "dab_stratified_high_ratio",
        "dab_stratified_bucket_weights",
        "dab_stratified_pixel_stride",
        "dab_stratified_zero_baseline",
        "hard_negative_manifest",
        "hard_negative_weight",
        "augment_ihc_target",
        "batch_size",
        "num_epochs",
        "num_workers",
        "max_samples",
        "max_samples_val",
        "ctranspath_model_name",
        "ctranspath_pretrained",
        "ctranspath_checkpoint",
        "encoder_input_size",
        "freeze_encoder",
        "encoder_trainable_stages",
        "encoder_lr_scale",
        "decoder_channels",
        "use_structure_branch",
        "structure_channels",
        "use_final_context_fusion",
        "final_context_gate_bias",
        "use_multiscale_context_gates",
        "multiscale_context_gate_bias",
        "context_gate_scale_init",
        "use_deep_edge_supervision",
        "use_dab_guided_rgb",
        "dab_rgb_fusion_scale_init",
        "use_dab_presence_head",
        "use_dab_presence_gate",
        "normalize_ctranspath_input",
        "patch_size",
        "embed_dim",
        "window_size",
        "mlp_ratio",
        "drop_rate",
        "attn_drop_rate",
        "drop_path_rate",
        "output_activation",
        "precision",
        "lr",
        "weight_decay",
        "warmup_epochs",
        "gradient_accumulation_steps",
        "log_steps",
        "lpips_size",
        "min_lr",
        "save_every",
        "val_every",
        "lambda_l1",
        "lambda_ssim",
        "lambda_edge",
        "lambda_deep_hematoxylin_edge",
        "deep_hematoxylin_edge_weights",
        "lambda_lpips",
        "lambda_deep_edge",
        "deep_edge_weights",
        "lambda_hematoxylin_edge",
        "lambda_hematoxylin_ms_ssim",
        "lambda_rgb_color_stats",
        "lambda_stain_color_stats",
        "lambda_ihc_background_color_stats",
        "lambda_pathology_feature",
        "pathology_feature_weights",
        "lambda_dab_positive",
        "lambda_dab_false_positive",
        "lambda_dab_aux_area",
        "lambda_dab_aux_false_positive",
        "lambda_dab_aux_focal_tversky",
        "lambda_dab_aux_focal_bce",
        "lambda_dab_presence",
        "lambda_dab_negative_patch",
        "lambda_dab_aux_negative_patch",
        "dab_presence_area_threshold",
        "dab_aux_focal_bce_alpha",
        "dab_aux_focal_bce_gamma",
        "dab_focal_tversky_alpha",
        "dab_focal_tversky_beta",
        "dab_focal_tversky_gamma",
        "dab_positive_normalization",
        "dab_positive_abs_scale",
        "dab_positive_threshold",
        "dab_positive_sharpness",
        "lambda_dab",
        "lambda_dab_positive_intensity",
        "lambda_dab_area",
        "lambda_dab_focal_tversky",
        "lambda_dab_aux",
        "lambda_dab_aux_positive",
        "lambda_dab_aux_block",
        "lambda_dab_presence_negative",
        "lambda_dab_weighted_recon",
        "dab_weighted_recon_power",
        "dab_weighted_recon_source",
        "dab_weighted_recon_abs_scale",
        "lambda_dab_block",
        "lambda_dab_continuous_block",
        "lambda_dab_aux_continuous_block",
        "dab_block_size",
        "wandb_project",
        "wandb_entity",
        "wandb_run_name",
        "pretrained_weights",
        "trainable_scope",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    for key in ("encoder_depths", "encoder_heads", "decoder_depths", "decoder_heads"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = parse_int_list(value)
    if args.run_name is not None:
        cfg["wandb_run_name"] = args.run_name
    if args.run_group is not None:
        cfg["wandb_group"] = args.run_group

    dataset_root = args.dataset_root or cfg.get("dataset_root") or os.environ.get("DATASET_PATH")
    if not dataset_root:
        raise EnvironmentError("dataset_root not set. Pass --dataset_root, set DATASET_PATH, or fill it in the YAML.")
    cfg["dataset_root"] = dataset_root

    set_seed(int(cfg.get("seed", 42)))
    precision = resolve_precision(cfg.get("precision", "bfloat16"))

    state = PartialState()
    wandb_run = None
    if state.is_main_process and not args.no_wandb:
        wandb_key = os.environ.get("WANDB_API_KEY")
        if wandb_key:
            wandb.login(key=wandb_key, relogin=True)
        wandb_run = wandb.init(
            project=cfg.get("wandb_project", "SwinNet"),
            entity=cfg.get("wandb_entity") or None,
            group=cfg.get("wandb_group") or None,
            name=cfg.get("wandb_run_name", "SwinStainNet-CTransPath-UNet"),
            config=cfg,
        )

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg)
    if cfg.get("pretrained_weights"):
        load_pretrained_weights(model, cfg["pretrained_weights"])
    apply_trainable_scope(model, cfg.get("trainable_scope", "all"))
    optimizer = build_optimizer(model, cfg)

    trainer = SwinStainNetTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        config=cfg,
        precision=precision,
        resume_from_checkpoint=args.resume_from_checkpoint or cfg.get("resume_from_checkpoint"),
        wandb_run=wandb_run,
    )

    try:
        trainer.train()
    except KeyboardInterrupt:
        if state.is_main_process:
            print("Training interrupted. Saving emergency checkpoint...")
        trainer.save_checkpoint(is_best=False)
    finally:
        if state.is_main_process and wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
