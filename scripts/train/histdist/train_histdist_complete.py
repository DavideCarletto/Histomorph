"""
Training entry point for HistDiST using CompleteDataset (HistDiSTCompleteDataset).

Features:
- Supports fold-based splits (e.g. fold_0 .. fold_4 in yaml_configs/splits)
- Automatically appends the fold name to the model/run_name and checkpoint save directory
- Balanced sampling via WeightedRandomSampler (50/50 stained/unstained)
- Fixed reproducible seed (default: 42)

Usage:
  accelerate launch scripts/train/histdist/train_histdist_complete.py \
      --config yaml_configs/histdist/histdist_experiment.yaml \
      dataset_root=/path/to/data/patched fold=0 phikon_cache_dir=/path/to/phikon_cache
"""

import os
import sys
import torch
import wandb

torch.set_float32_matmul_precision("high")

from dotenv import load_dotenv
from omegaconf import OmegaConf, DictConfig
from accelerate import PartialState

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from src.models.histdist.pipeline import HistDiSTPipeline
from src.train.histdist.trainer import HistDiSTTrainer
from src.dataloader.dataloader_complete import (
    create_normal_dataloader,
    create_balanced_dataloader,
)

load_dotenv()

# ------------------------------------------------------------------
# Defaults (HistDiST paper hyperparameters + CompleteDataset / fold support)
# ------------------------------------------------------------------
DEFAULTS = OmegaConf.create({
    # Model
    "pretrained_model_name_or_path": "botp/stable-diffusion-v1-5",
    "phikon_model_id": "owkin/phikon",
    "vae_scale_factor": 0.18215,
    "load_phikon": False,          # True = on-the-fly, False = use precomputed cache
    # Data & Fold
    "dataset_root": None,
    "phikon_cache_dir": None,      # Directory with precomputed Phikon embeddings
    "fold": 0,                     # Fold integer or name (e.g., 0 -> fold_0.yaml)
    "splits_dir": "yaml_configs/splits",
    "splits_config": None,         # Explicit YAML path override for splits
    "batch_size": 16,
    "num_workers": 8,
    "balanced_sampling": True,     # WeightedRandomSampler — 50/50 stained/unstained
    "balanced_num_samples": None,  # Epoch size (None = len(dataset); set e.g. 22000 for cross-fold consistency)
    # Training (paper values)
    "num_epochs": 100,
    "lr": 2.0e-4,
    "weight_decay": 1.0e-2,
    "warmup_steps": 1500,          # capped at 3 epochs in practice
    "eta_min": 1.0e-6,
    "snr_gamma": 5.0,
    "bias_he_ihc": 0.7,            # 0 = only H&E gen, 1 = only IHC translation
                                   # Increased from 0.5: more training on IHC task
                                   # helps model learn stained/unstained distinction
    "ema_decay": 0.9999,
    # Loss coefficients: total = lambda_mse * MSE + lambda_mae * MAE
    "lambda_mse": 1.0,
    "lambda_mae": 0.0,
    # Stained translation weight: multiplier applied to stained (DAB-high) samples
    # during Task 2 (HE→IHC translation). 1.0 = disabled. Override in YAML.
    "stained_translation_weight": 1.0,
    # Fine-tuning: set True to ignore the saved LR schedule on resume
    "reset_scheduler": False,
    "cuda_gc_every": 100,
    # Checkpointing
    "checkpoint_dir": "checkpoints/histdist",
    "save_every": 10,
    "val_every_n_epochs": 5,
    "resume_from_checkpoint": None,
    # Logging
    "wandb_project": "histdist",
    "wandb_entity": None,
    "run_name": "HistDiST_default",
    "sample_log_every_n_epochs": 5,
    "label_names": ["unstained", "stained"],
    # Random seed
    "seed": 42,
})


def load_config(argv: list) -> DictConfig:
    cfg = DEFAULTS.copy()
    config_path = None
    remaining = []
    i = 0
    while i < len(argv):
        if argv[i] == "--config" and i + 1 < len(argv):
            config_path = argv[i + 1]
            i += 2
        else:
            remaining.append(argv[i])
            i += 1
    if config_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    if remaining:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(remaining))
    return cfg


def get_precision():
    if not torch.cuda.is_available():
        return "float32"
    return "bfloat16" if torch.cuda.is_bf16_supported() else "float32"



def run_training(cfg: DictConfig):
    load_dotenv()
    if cfg.dataset_root is None:
        env_dataset = os.environ.get("DATASET_PATH")
        if env_dataset:
            cfg.dataset_root = env_dataset
    if cfg.dataset_root is None:
        raise ValueError("dataset_root must be specified via YAML, CLI (dataset_root=/path/to/data), or DATASET_PATH env var")
    if cfg.checkpoint_dir is None:
        raise ValueError("checkpoint_dir must be specified via YAML or CLI (checkpoint_dir=/path/to/checkpoints)")

    # 1. Resolve fold name and splits YAML path
    fold_str = str(cfg.fold).strip()
    if fold_str.isdigit():
        fold_name = f"fold_{fold_str}"
    elif not fold_str.startswith("fold_"):
        fold_name = f"fold_{fold_str}"
    else:
        fold_name = fold_str

    if cfg.splits_config is not None:
        splits_config_path = cfg.splits_config
    else:
        splits_config_path = os.path.join(cfg.splits_dir, f"{fold_name}.yaml")

    if not os.path.exists(splits_config_path):
        raise FileNotFoundError(f"Splits YAML config file not found at: {splits_config_path}")

    # 2. Associate save dir and W&B run name with the fold
    checkpoint_dir = os.path.join(cfg.checkpoint_dir, fold_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    run_name = f"{cfg.run_name}_{fold_name}"

    print(f"📁 Fold: {fold_name} | Splits config: {splits_config_path}")
    print(f"💾 Save directory (fold-specific): {checkpoint_dir}")
    print(f"🧪 Run Name: {run_name}")
    print(f"🌱 Seed: {cfg.seed}")

    # 3. Initialize dataloaders
    dataloader_fn = create_balanced_dataloader if cfg.balanced_sampling else create_normal_dataloader
    sampling_mode = "balanced (WeightedRandomSampler)" if cfg.balanced_sampling else "normal (no weighting)"
    print(f"Initializing dataloaders — sampling: {sampling_mode}")

    balanced_num_samples = cfg.get("balanced_num_samples", None)  # None → len(dataset)
    train_dataloader = dataloader_fn(
        dataset_root=cfg.dataset_root,
        splits_config=splits_config_path,
        split="train",
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        sem_cache_dir=cfg.phikon_cache_dir,
        seed=cfg.seed,
        **(dict(num_samples=balanced_num_samples) if cfg.balanced_sampling else {}),
    )
    val_dataloader = create_normal_dataloader(
        dataset_root=cfg.dataset_root,
        splits_config=splits_config_path,
        split="val",
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        sem_cache_dir=cfg.phikon_cache_dir,
        seed=cfg.seed,
    )

    # 4. Initialize pipeline
    print("Initializing HistDiSTPipeline...")
    pipeline = HistDiSTPipeline(
        pretrained_model_name_or_path=cfg.pretrained_model_name_or_path,
        phikon_model_id=cfg.phikon_model_id,
        vae_scale_factor=cfg.vae_scale_factor,
        load_phikon=cfg.load_phikon,
    )

    precision = get_precision()
    print(f"Precision: {precision}")

    run = None
    if PartialState().is_main_process:
        run = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity or None,
            name=run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # 5. Start training
    print(f"Starting HistDiST training ({fold_name})...")
    trainer = HistDiSTTrainer(
        pipeline=pipeline,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        num_epochs=cfg.num_epochs,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        checkpoint_dir=checkpoint_dir,
        save_every=cfg.save_every,
        val_every_n_epochs=cfg.val_every_n_epochs,
        precision=precision,
        resume_from_checkpoint=cfg.resume_from_checkpoint,
        wandb_run=run,
        sample_log_every_n_epochs=cfg.sample_log_every_n_epochs,
        warmup_steps=cfg.warmup_steps,
        eta_min=cfg.eta_min,
        ema_decay=cfg.ema_decay,
        snr_gamma=cfg.snr_gamma,
        bias_he_ihc=cfg.bias_he_ihc,
        lambda_mse=cfg.lambda_mse,
        lambda_mae=cfg.lambda_mae,
        stained_translation_weight=cfg.stained_translation_weight,
        reset_scheduler=cfg.reset_scheduler,
        cuda_gc_every=cfg.cuda_gc_every,
        label_names=list(cfg.label_names),
    )
    trainer.train()

    if run is not None:
        run.finish()


if __name__ == "__main__":
    cfg_arg = load_config(sys.argv[1:])
    run_training(cfg_arg)
