"""Fold-aware MCCL training on the patches_v4 CompleteDataset.

This is the MCCL counterpart of HistDiST's train_histdist_complete.py. It uses
the YAML patient/pair splits, reads HSV stain ratios directly from the dataset
stats, applies MCCL-specific synchronized D4 augmentation, and uses balanced
sampling for the training split only.

Example:
  accelerate launch scripts/train/MCCL/train_mccl_complete.py \
      --config yaml_configs/mccl/mccl_experiment.yaml \
      dataset_root=/data/processed/patches_v4 checkpoint_dir=/checkpoints/mccl fold=0
"""

import os
import sys

import torch
import torch.optim as optim
import wandb
from accelerate import PartialState
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataloader.dataloader_complete import (  # noqa: E402
    create_balanced_dataloader,
    create_normal_dataloader,
)
from src.dataloader.mccl_dataset import MCCLCompleteDataset  # noqa: E402
from src.models.MCCL.ckd_loss import CKDLoss  # noqa: E402
from src.models.MCCL.cut_losses import (  # noqa: E402
    AdversarialLoss,
    DABChannelLoss,
    PatchNCELoss,
    SSIMLoss,
)
from src.models.MCCL.mcc_loss import MCCLoss  # noqa: E402
from src.models.MCCL.mccl_model import MCCLModel  # noqa: E402
from src.train.MCCL.trainer import MCCLTrainer  # noqa: E402


DEFAULTS = OmegaConf.create(
    {
        # Data and folds
        "dataset_root": None,
        "proc_e_dir": None,
        "proc_h_dir": None,
        "proc_d_dir": None,
        "fold": 0,
        "splits_dir": "yaml_configs/splits",
        "splits_config": None,
        "batch_size": 8,
        "num_workers": 8,
        "balanced_sampling": True,
        "balanced_num_samples": 20000,
        "dab_ratio_column": "dab_ratio_512_tissue",
        "dab_high_threshold": 0.02,
        "target_dab_high_fraction": 0.5,
        "augmentation": True,
        "max_samples": None,
        "max_samples_val": None,
        # Optimization
        "epochs": 50,
        "lr": 1.0e-4,
        "lr_g": None,
        "lr_d": None,
        "beta1": 0.5,
        "precision": "bfloat16",
        "adv_type": "lsgan",
        # Losses
        "lambda_adv": 1.0,
        "lambda_nce": 1.0,
        "lambda_c": 1.0,
        "lambda_m": 1.0,
        "lambda_s": 0.05,
        "lambda_dab": 0.0,
        "dab_pos_weight": 0.0,
        "dab_pos_threshold": 0.05,
        # Checkpointing and logging
        "checkpoint_dir": "checkpoints/mccl",
        "save_every": 5,
        "val_every_n_epochs": 5,
        "resume_from_checkpoint": None,
        "log_steps": 50,
        "wandb_project": "MCCL_cluster",
        "wandb_entity": None,
        "run_name": "MCCL_complete",
        "run_group": "MCCL_4fold",
        "seed": 42,
    }
)


def load_config(argv: list[str]) -> DictConfig:
    """Load --config YAML followed by OmegaConf dot-list overrides."""
    config_path = None
    overrides = []
    index = 0
    while index < len(argv):
        if argv[index] == "--config":
            if index + 1 >= len(argv):
                raise ValueError("--config requires a YAML path")
            config_path = argv[index + 1]
            index += 2
        else:
            overrides.append(argv[index])
            index += 1

    cfg = DEFAULTS.copy()
    if config_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def _fold_name_and_config(cfg: DictConfig) -> tuple[str, str]:
    fold_value = str(cfg.fold).strip()
    fold_name = fold_value if fold_value.startswith("fold_") else f"fold_{fold_value}"
    splits_path = (
        str(cfg.splits_config)
        if cfg.splits_config is not None
        else os.path.join(str(cfg.splits_dir), f"{fold_name}.yaml")
    )
    if not os.path.isfile(splits_path):
        raise FileNotFoundError(f"Splits YAML config not found: {splits_path}")
    return fold_name, splits_path


def _validate_config(cfg: DictConfig) -> None:
    if cfg.dataset_root is None:
        env_dataset = os.environ.get("DATASET_PATH")
        if env_dataset:
            cfg.dataset_root = env_dataset
    if cfg.dataset_root is None:
        raise ValueError("dataset_root must be provided in YAML, CLI override, or DATASET_PATH env var")
    if cfg.checkpoint_dir is None:
        raise ValueError("checkpoint_dir must be provided in YAML or as a CLI override")
    if not os.path.isdir(str(cfg.dataset_root)):
        raise FileNotFoundError(f"Dataset root not found: {cfg.dataset_root}")
    channel_dirs = [cfg.proc_e_dir, cfg.proc_h_dir, cfg.proc_d_dir]
    if any(path is not None for path in channel_dirs) and not all(
        path is not None for path in channel_dirs
    ):
        raise ValueError("Set all three proc_*_dir values or leave all three null")
    for path in channel_dirs:
        if path is not None and not os.path.isdir(str(path)):
            raise FileNotFoundError(f"Precomputed MCCL channel directory not found: {path}")
    if int(cfg.epochs) <= 0:
        raise ValueError("epochs must be positive")
    if cfg.balanced_num_samples is not None and int(cfg.balanced_num_samples) <= 0:
        raise ValueError("balanced_num_samples must be positive or null")
    if str(cfg.dab_ratio_column) != "dab_ratio_512_tissue":
        raise ValueError(
            "patches_v4 MCCL training must use the HSV tissue ratio "
            "dab_ratio_512_tissue; "
            f"got {cfg.dab_ratio_column!r}"
        )
    if abs(float(cfg.dab_high_threshold) - 0.02) > 1.0e-12:
        raise ValueError(
            "patches_v4 MCCL training uses the fixed HSV threshold 0.02; "
            f"got {cfg.dab_high_threshold}"
        )
    if not 0.0 <= float(cfg.target_dab_high_fraction) <= 1.0:
        raise ValueError("target_dab_high_fraction must be between 0 and 1")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_training(cfg: DictConfig) -> None:
    load_dotenv()
    _validate_config(cfg)
    fold_name, splits_path = _fold_name_and_config(cfg)
    _set_seed(int(cfg.seed))

    state = PartialState()
    checkpoint_dir = os.path.join(str(cfg.checkpoint_dir), fold_name)
    run_name = f"{cfg.run_name}_{fold_name}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    state.print(f"Fold: {fold_name} | splits: {splits_path}")
    state.print(f"Dataset: {cfg.dataset_root}")
    state.print(f"Checkpoint directory: {checkpoint_dir}")
    state.print(
        "Offline MCCL channels: "
        + (
            "enabled"
            if cfg.proc_e_dir is not None
            else "disabled (MCCL stain channels derived online for its feature losses)"
        )
    )
    state.print(
        "MCCL augmentation: "
        + (
            "synchronized D4 on train only"
            if bool(cfg.augmentation)
            else "disabled"
        )
    )
    state.print(
        f"HSV stained rule from patches_v4 stats: {cfg.dab_ratio_column} "
        f"> {float(cfg.dab_high_threshold):.1%} | balanced sampler target: "
        f"{float(cfg.target_dab_high_fraction):.1%}"
    )

    dataset_kwargs = {
        "dataset_cls": MCCLCompleteDataset,
        "proc_e_dir": cfg.proc_e_dir,
        "proc_h_dir": cfg.proc_h_dir,
        "proc_d_dir": cfg.proc_d_dir,
        "dab_ratio_column": str(cfg.dab_ratio_column),
        "dab_high_threshold": float(cfg.dab_high_threshold),
        "require_dab_ratio_column": True,
    }
    loader_factory = (
        create_balanced_dataloader if bool(cfg.balanced_sampling) else create_normal_dataloader
    )
    train_loader = loader_factory(
        dataset_root=str(cfg.dataset_root),
        splits_config=splits_path,
        split="train",
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        seed=int(cfg.seed),
        max_samples=cfg.max_samples,
        augmentation=bool(cfg.augmentation),
        **dataset_kwargs,
        **(
            {
                "num_samples": cfg.balanced_num_samples,
                "target_dab_high_fraction": float(cfg.target_dab_high_fraction),
            }
            if bool(cfg.balanced_sampling)
            else {}
        ),
    )
    val_loader = create_normal_dataloader(
        dataset_root=str(cfg.dataset_root),
        splits_config=splits_path,
        split="val",
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        seed=int(cfg.seed),
        max_samples=cfg.max_samples_val,
        augmentation=False,
        **dataset_kwargs,
    )

    model = MCCLModel(adv_type=str(cfg.adv_type))
    lr_g = float(cfg.lr_g) if cfg.lr_g is not None else float(cfg.lr)
    lr_d = float(cfg.lr_d) if cfg.lr_d is not None else float(cfg.lr)
    optimizer_g = optim.Adam(
        list(model.generator.parameters()) + list(model.nce_mlps.parameters()),
        lr=lr_g,
        betas=(float(cfg.beta1), 0.999),
    )
    optimizer_d = optim.Adam(
        model.discriminator.parameters(),
        lr=lr_d,
        betas=(float(cfg.beta1), 0.999),
    )
    criterions = {
        "adv": AdversarialLoss(adv_type=str(cfg.adv_type)),
        "nce": PatchNCELoss(),
        "ssim": SSIMLoss(),
        "ckd": CKDLoss(),
        "mcc": MCCLoss(),
        "dab": DABChannelLoss(
            positive_weight=float(cfg.dab_pos_weight),
            positive_threshold=float(cfg.dab_pos_threshold),
        ),
    }

    trainer_config = OmegaConf.to_container(cfg, resolve=True)
    train_stats = train_loader.dataset.get_stats()
    val_stats = val_loader.dataset.get_stats()
    state.print(
        f"Train dataset: {train_stats['total_samples']:,} patches | "
        f"DAB-high={train_stats['dab_high']:,} ({train_stats['dab_high'] / train_stats['total_samples']:.1%}) "
        f"| patients={train_stats['num_patients']}"
    )
    state.print(
        f"Validation (unweighted): {val_stats['total_samples']:,} patches | "
        f"DAB-high={val_stats['dab_high']:,} ({val_stats['dab_high'] / val_stats['total_samples']:.1%}) "
        f"| patients={val_stats['num_patients']}"
    )
    trainer_config.update(
        {
            "lr_g": lr_g,
            "lr_d": lr_d,
            "checkpoint_dir": checkpoint_dir,
            "run_name": run_name,
            "fold": fold_name,
            "splits_config": splits_path,
            "train_dataset_stats": train_stats,
            "val_dataset_stats": val_stats,
        }
    )

    wandb_run = None
    if state.is_main_process:
        wandb_run = wandb.init(
            project=str(cfg.wandb_project),
            entity=str(cfg.wandb_entity) if cfg.wandb_entity else None,
            name=run_name,
            group=str(cfg.run_group) if cfg.run_group else None,
            config=trainer_config,
        )

    trainer = MCCLTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizers=(optimizer_g, optimizer_d),
        criterions=criterions,
        config=trainer_config,
        precision=str(cfg.precision),
        resume_from_checkpoint=cfg.resume_from_checkpoint,
        wandb_run=wandb_run,
    )
    try:
        trainer.train()
    except KeyboardInterrupt:
        state.print("Interrupted; saving emergency checkpoint.")
        trainer.save_checkpoint()
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    run_training(load_config(sys.argv[1:]))
