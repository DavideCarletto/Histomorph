"""
UNIStainNet — training script.

Usage:
    # Full training (reads yaml_configs/unistainnet/run_report.yaml)
    python scripts/train/UNIStainNet/train.py
    python scripts/train/UNIStainNet/train.py --config yaml_configs/unistainnet/paper_uncond_disc.yaml
    python scripts/train/UNIStainNet/train.py --config yaml_configs/unistainnet/paper_uncond_disc.yaml --devices 2

    # Smoke test (tiny model, 2 epochs, 5 batches, no checkpointing)
    python scripts/train/UNIStainNet/train.py --smoke
    python scripts/train/UNIStainNet/train.py --smoke --batch_size 4
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

import torch
from dotenv import load_dotenv
from huggingface_hub import login as hf_login
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

from src.config.unistainnet_config import UNIStainNetConfig
from src.train.UNIStainNet.trainer import UNIStainNetTrainer
from src.dataloader.dataloader_complete import (
    create_balanced_dataloader,
    create_normal_dataloader,
)
from src.dataloader.complete_dataset import HistologyCompletePatchDataset

load_dotenv()

torch.set_float32_matmul_precision("medium")

DEFAULT_CONFIG = "yaml_configs/unistainnet/run_report.yaml"


def get_precision(requested: str) -> str:
    if not torch.cuda.is_available():
        print("CUDA not available — using float32.")
        return "32-true"
    if requested in ("bfloat16", "bf16", "bf16-mixed"):
        if torch.cuda.is_bf16_supported():
            return "bf16-mixed"
        print("bfloat16 not supported on this GPU — fallback to 16-mixed.")
        return "16-mixed"
    if requested in ("float16", "fp16", "16-mixed"):
        return "16-mixed"
    return "32-true"


def _apply_smoke_overrides(cfg: UNIStainNetConfig, batch_size: int | None) -> UNIStainNetConfig:
    """Patch config for a fast smoke test: small model, few steps, no checkpointing."""
    cfg.batch_size            = batch_size or 2
    cfg.num_epochs            = 2
    cfg.max_train_samples     = 20
    cfg.max_val_samples       = 10
    cfg.ndf                   = 32
    cfg.class_dim             = 32
    cfg.disc_n_layers         = 2
    cfg.warmup_steps          = 5
    cfg.lpips_weight          = 1.0
    cfg.adversarial_weight    = 0.0
    cfg.dab_intensity_weight  = 0.0
    cfg.adversarial_start_step = 99999
    cfg.uni_spatial_size      = 4
    cfg.wandb_project         = "unistainnet-tests"
    cfg.wandb_run_name        = "smoke-test"
    return cfg


def main():
    parser = argparse.ArgumentParser(description="UNIStainNet training.")
    parser.add_argument("--config",         default=DEFAULT_CONFIG, help="Path to YAML config.")
    parser.add_argument("--devices",        type=int, default=1,    help="Number of GPUs.")
    parser.add_argument("--smoke",          action="store_true",    help="Run a quick smoke test.")
    parser.add_argument("--batch_size",     type=int, default=None, help="Override batch size.")
    parser.add_argument("--dataset_root",   type=str, default=None, help="Override dataset_root (HPC: $SCRATCH_FLASH/...).")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Override checkpoint_dir (HPC: $HOME/checkpoints/...).")
    parser.add_argument("--resume_from",    type=str, default=None, help="Path to a .ckpt file to resume from.")
    parser.add_argument("--num_workers",    type=int, default=None, help="Override num_workers for DataLoaders.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Override wandb run name.")
    parser.add_argument("--num_epochs",     type=int, default=None, help="Override num_epochs.")
    # Fold-based splits (patches_v4 pipeline — aligned with MCCL / HistDiST)
    parser.add_argument("--fold",           type=int, default=None,
                        help="Fold index (0-3). Resolves splits_config from splits_dir/fold_N.yaml.")
    parser.add_argument("--splits_dir",     type=str, default=None,
                        help="Directory containing fold_N.yaml files (default: yaml_configs/splits).")
    parser.add_argument("--splits_config",  type=str, default=None,
                        help="Explicit path to a splits YAML (overrides --fold / --splits_dir).")
    args = parser.parse_args()

    cfg = UNIStainNetConfig.from_yaml(args.config)
    if args.smoke:
        cfg = _apply_smoke_overrides(cfg, args.batch_size)
    elif args.batch_size:
        cfg.batch_size = args.batch_size

    if args.checkpoint_dir: cfg.checkpoint_dir = args.checkpoint_dir
    if args.wandb_run_name: cfg.wandb_run_name = args.wandb_run_name
    if args.num_epochs:     cfg.num_epochs     = args.num_epochs

    dataset_root = args.dataset_root or cfg.dataset_root or os.environ.get("DATASET_PATH")
    if not dataset_root:
        raise EnvironmentError(
            "dataset_root not set. Pass --dataset_root, set DATASET_PATH, or fill it in the YAML."
        )

    # ── Resolve splits_config ──────────────────────────────────────────────────
    # Priority: --splits_config (explicit) > --fold (resolves from splits_dir) > cfg.splits_config
    splits_config = args.splits_config or cfg.splits_config
    fold = args.fold if args.fold is not None else cfg.fold

    if splits_config is None and fold is not None:
        splits_dir = args.splits_dir or cfg.splits_dir or "yaml_configs/splits"
        splits_config = os.path.join(splits_dir, f"fold_{fold}.yaml")

    if splits_config is None and not args.smoke:
        raise EnvironmentError(
            "splits_config not set. Pass --fold N, --splits_config path/to/fold_N.yaml, "
            "or set 'splits_config' / 'fold' in the YAML."
        )

    # ── Fold-aware naming (checkpoint dir + wandb run) ─────────────────────────
    if fold is not None:
        if not args.checkpoint_dir:
            cfg.checkpoint_dir = os.path.join(cfg.checkpoint_dir, f"fold_{fold}")
        if not args.wandb_run_name:
            cfg.wandb_run_name = f"{cfg.wandb_run_name}-fold{fold}"

    if hf_token := os.environ.get("HF_TOKEN"):
        hf_login(token=hf_token)

    precision = get_precision(cfg.precision)
    print(
        f"Mode: {'SMOKE TEST' if args.smoke else 'FULL TRAINING'} | "
        f"Fold: {fold} | Precision: {precision} | GPUs: {args.devices}"
    )

    nw = args.num_workers if args.num_workers is not None else (2 if args.smoke else 4)

    print("Loading dataloaders...")
    if args.smoke:
        # Smoke: use a tiny in-memory dataset — no real patches needed.
        from torch.utils.data import TensorDataset, DataLoader
        def _fake_batch():
            return {
                "he":        torch.rand(2, 3, 512, 512),
                "ihc":       torch.rand(2, 3, 512, 512),
                "label":     torch.zeros(2, dtype=torch.long),
                "is_stained": torch.zeros(2, dtype=torch.bool),
            }
        class _FakeDataset(torch.utils.data.Dataset):
            def __init__(self, n):
                self.n = n
                self.samples = [{"class_label": 0}] * n
            def __len__(self): return self.n
            def __getitem__(self, i):
                return {"he": torch.rand(3,512,512), "ihc": torch.rand(3,512,512),
                        "label": torch.tensor(0), "is_stained": torch.tensor(False)}
            def get_sample_weights(self, **kw): return [1.0] * self.n
        train_ds = _FakeDataset(cfg.max_train_samples or 20)
        val_ds   = _FakeDataset(cfg.max_val_samples   or 10)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False)
    else:
        train_loader = create_balanced_dataloader(
            dataset_root=dataset_root,
            splits_config=splits_config,
            split="train",
            batch_size=cfg.batch_size,
            num_workers=nw,
            num_samples=cfg.balanced_num_samples,
            target_dab_high_fraction=cfg.target_dab_high_fraction,
            dataset_cls=HistologyCompletePatchDataset,
            max_samples=cfg.max_train_samples,
            dab_ratio_column=cfg.dab_ratio_column,
            dab_high_threshold=cfg.dab_high_threshold,
        )
        val_loader = create_normal_dataloader(
            dataset_root=dataset_root,
            splits_config=splits_config,
            split="val",
            batch_size=cfg.batch_size,
            num_workers=nw,
            dataset_cls=HistologyCompletePatchDataset,
            max_samples=cfg.max_val_samples,
            dab_ratio_column=cfg.dab_ratio_column,
            dab_high_threshold=cfg.dab_high_threshold,
        )
    print(f"Train: {len(train_loader.dataset)} samples | Val: {len(val_loader.dataset)} samples")

    print("Initializing model...")
    model = UNIStainNetTrainer(
        num_classes=cfg.num_classes,
        null_class=cfg.null_class,
        class_dim=cfg.class_dim,
        uni_dim=cfg.uni_dim,
        ndf=cfg.ndf,
        disc_n_layers=cfg.disc_n_layers,
        uncond_disc_weight=cfg.uncond_disc_weight,
        crop_disc_weight=cfg.crop_disc_weight,
        crop_size=cfg.crop_size,
        input_skip=cfg.input_skip,
        edge_encoder=cfg.edge_encoder,
        edge_base_ch=cfg.edge_base_ch,
        gen_lr=cfg.gen_lr,
        disc_lr=cfg.disc_lr,
        warmup_steps=cfg.warmup_steps,
        lpips_weight=cfg.lpips_weight,
        lpips_256_weight=cfg.lpips_256_weight,
        lpips_512_weight=cfg.lpips_512_weight,
        adversarial_weight=cfg.adversarial_weight,
        adversarial_start_step=cfg.adversarial_start_step,
        dab_intensity_weight=cfg.dab_intensity_weight,
        dab_contrast_weight=cfg.dab_contrast_weight,
        dab_sharpness_weight=cfg.dab_sharpness_weight,
        gram_style_weight=cfg.gram_style_weight,
        edge_weight=cfg.edge_weight,
        he_edge_weight=cfg.he_edge_weight,
        bg_white_weight=cfg.bg_white_weight,
        bg_threshold=cfg.bg_threshold,
        l1_lowres_weight=cfg.l1_lowres_weight,
        feat_match_weight=cfg.feat_match_weight,
        patchnce_weight=cfg.patchnce_weight,
        patchnce_layers=cfg.patchnce_layers,
        patchnce_n_patches=cfg.patchnce_n_patches,
        patchnce_temperature=cfg.patchnce_temperature,
        dab_wasserstein_weight=cfg.dab_wasserstein_weight,
        r1_weight=cfg.r1_weight,
        r1_every=cfg.r1_every,
        cfg_drop_class_prob=cfg.cfg_drop_class_prob,
        cfg_drop_uni_prob=cfg.cfg_drop_uni_prob,
        cfg_drop_both_prob=cfg.cfg_drop_both_prob,
        ema_decay=cfg.ema_decay,
        disable_uni=cfg.disable_uni,
        disable_class=cfg.disable_class,
        uni_spatial_size=cfg.uni_spatial_size,
        uni_spade_at_512=cfg.uni_spade_at_512,
        image_size=cfg.image_size,
        extract_uni_on_the_fly=True,
        uni_spatial_pool_size=cfg.uni_spatial_size,
        label_names=cfg.label_names,
    )

    # ── wandb / WandbLogger ────────────────────────────────────────────────────
    # DO NOT call wandb.init() manually here.
    #
    # Root cause of duplicate runs: in DDP, every srun task runs this entire
    # main() function. Any explicit wandb.init() call gets executed on every
    # task — and in wandb ≥ 0.26, task N connects to task 0's "wandb-core"
    # service via WANDB_SERVICE, making WANDB_MODE=disabled and SLURM_PROCID
    # checks ineffective.
    #
    # The correct approach: pass WandbLogger to the Trainer and let Lightning
    # manage it. Lightning's LoggerConnector only accesses logger.experiment
    # (which lazily calls wandb.init()) when trainer.is_global_zero is True.
    # All other ranks get a no-op path — wandb.init() is never called on them.
    logger = WandbLogger(
        project=cfg.wandb_project,
        name=cfg.wandb_run_name,
        save_dir="logs",
        config=cfg.as_dict(),   # forwarded to wandb.init() via **kwargs
        resume="allow",          # forwarded to wandb.init() via **kwargs
    )

    callbacks = [LearningRateMonitor(logging_interval="step")]
    if not args.smoke:
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        has_val = len(val_loader.dataset) > 0
        checkpoint_cb = ModelCheckpoint(
            dirpath=cfg.checkpoint_dir,
            filename="epoch={epoch:03d}" + ("-lpips={val/lpips:.4f}" if has_val else ""),
            monitor="val/lpips" if has_val else None,
            mode="min",
            save_top_k=3 if has_val else -1,
            save_last=True,
            every_n_epochs=cfg.save_every,
            auto_insert_metric_name=False,
        )
        if not has_val:
            print("WARNING: empty val dataset — saving checkpoints every epoch without monitor.")
        callbacks.append(checkpoint_cb)

    # DDP needs find_unused_parameters=True: the conditional adversarial branch
    # (active only after `adversarial_start_step`) and the optional crop/uncond
    # discriminators leave some params without gradient in early/late training.
    if args.devices > 1:
        strategy = DDPStrategy(find_unused_parameters=True)
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        max_epochs=cfg.num_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices,
        strategy=strategy,
        precision=precision,
        logger=logger,
        log_every_n_steps=1 if args.smoke else cfg.log_steps,
        check_val_every_n_epoch=cfg.val_every_n_epochs,
        callbacks=callbacks,
        enable_checkpointing=not args.smoke,
        limit_train_batches=5 if args.smoke else 1.0,
        limit_val_batches=3 if args.smoke else 1.0,
    )

    if args.smoke:
        ckpt_path = None
    else:
        ckpt_path = args.resume_from or cfg.resume_from_checkpoint or None

    print(f"Starting {'smoke test' if args.smoke else 'training'}: {cfg.num_epochs} epochs, batch_size={cfg.batch_size}")
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
    print("Done.")
    # Lightning calls wandb.finish() automatically via WandbLogger teardown.


if __name__ == "__main__":
    main()
