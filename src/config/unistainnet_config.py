import os
import yaml
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class UNIStainNetConfig:
    # Data — fold-based splits (patches_v4 pipeline)
    dataset_root: Optional[str] = None
    splits_config: Optional[str] = None       # path to yaml_configs/splits/fold_N.yaml
    fold: Optional[int] = None                # fold index (informative — used for naming)
    splits_dir: str = "yaml_configs/splits"   # directory containing fold_N.yaml files
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    # Balanced sampler params (aligned with MCCL / HistDiST)
    balanced_num_samples: int = 20000         # samples per epoch (fixed across folds)
    dab_ratio_column: str = "dab_ratio_512_tissue"
    dab_high_threshold: float = 0.02          # >threshold → stained (class 1)
    # Fraction of stained patches per epoch drawn by WeightedRandomSampler.
    # 0.5 = MCCL/HistDiST calibration on patches_v4 (default).
    # 0.30 = old report value (calibrated on the previous dataset — may differ).
    target_dab_high_fraction: float = 0.5

    # Architecture 
    num_classes: int = 3           
    null_class: int = 2
    class_dim: int = 64
    uni_dim: int = 1024            
    uni_spatial_size: int = 32      
    image_size: int = 512           
    input_skip: bool = False
    edge_encoder: bool = False      
    edge_base_ch: int = 32
    uni_spade_at_512: bool = False  

    # Discriminator
    ndf: int = 64
    disc_n_layers: int = 3
    uncond_disc: bool = False
    crop_disc: bool = False
    crop_size: int = 128

    # Optimizers
    gen_lr: float = 1e-4
    disc_lr: float = 4e-4
    warmup_steps: int = 1000
    batch_size: int = 4
    num_epochs: int = 50
    precision: str = "bfloat16"

    # Loss weights
    lpips_weight: float = 1.0
    lpips_256_weight: float = 0.5
    adversarial_weight: float = 1.0
    adversarial_start_step: int = 2000
    dab_intensity_weight: float = 0.1
    bg_white_weight: float = 0.0
    bg_threshold: float = 0.85
    r1_weight: float = 10.0
    r1_every: int = 16
    # Optional / advanced losses (off by default)
    feat_match_weight: float = 0.0
    uncond_disc_weight: float = 0.0
    crop_disc_weight: float = 0.0
    dab_contrast_weight: float = 0.0
    dab_sharpness_weight: float = 0.0
    gram_style_weight: float = 0.0
    edge_weight: float = 0.0
    he_edge_weight: float = 0.0
    l1_lowres_weight: float = 0.0
    lpips_512_weight: float = 0.0
    patchnce_weight: float = 0.0
    patchnce_layers: List[int] = field(default_factory=lambda: [2, 3, 4])
    patchnce_n_patches: int = 256
    patchnce_temperature: float = 0.07
    dab_wasserstein_weight: float = 0.0

    # CFG dropout
    cfg_drop_class_prob: float = 0.10
    cfg_drop_uni_prob: float = 0.10
    cfg_drop_both_prob: float = 0.05

    # EMA
    ema_decay: float = 0.999

    # Ablations
    disable_uni: bool = False
    disable_class: bool = False

    # Logging / checkpointing
    log_steps: int = 50
    val_every_n_epochs: int = 1
    checkpoint_dir: str = "weights/unistainnet"
    save_every: int = 10
    wandb_project: str = "Histomorph-Virtual-Staining"
    wandb_run_name: str = "UNIStainNet-Run1"

    # UNI model 
    uni_model_id: str = "hf-hub:MahmoodLab/uni"

    # Resume
    resume_from_checkpoint: Optional[str] = None

    # Label names (wandb sample grids
    label_names: List[str] = field(default_factory=lambda: ["unstained", "stained", "null"])

    @staticmethod
    def from_yaml(yaml_path: str) -> "UNIStainNetConfig":
        import dataclasses
        with open(yaml_path) as f:
            d = yaml.safe_load(f) or {}
        d.pop("preprocessing", None)
        # Expand env vars in string values (e.g. "${DATASET_PATH}")
        d = {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in d.items()}
        # Strip unknown keys so old YAMLs don't crash on new fields and vice-versa
        known = {f.name for f in dataclasses.fields(UNIStainNetConfig)}
        unknown = set(d) - known
        if unknown:
            import warnings
            warnings.warn(
                f"UNIStainNetConfig: ignoring unknown YAML keys: {sorted(unknown)}",
                stacklevel=2,
            )
            d = {k: v for k, v in d.items() if k in known}
        return UNIStainNetConfig(**d)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
