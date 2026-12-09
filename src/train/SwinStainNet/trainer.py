from __future__ import annotations

import copy
import os
import shutil
import math

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm.auto import tqdm
import wandb

from src.models.SwinStainNet.losses import (
    CharbonnierLoss,
    EdgeLoss,
    FocalBCEWithLogitsLoss,
    FocalTverskyLoss,
    HematoxylinExtractor,
    MultiScaleSSIMLoss,
    SSIMLoss,
)
from src.utils.dab import DABExtractor


class SwinStainNetTrainer:
    """Accelerate trainer for supervised SwinStainNet training."""

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        config: dict,
        precision: str = "bfloat16",
        resume_from_checkpoint: str | None = None,
        wandb_run=None,
    ):
        self.config = config
        self.precision = precision
        self.resume_from_checkpoint = resume_from_checkpoint
        self.wandb_run = wandb_run

        self.optimizer = optimizer
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.checkpoint_dir = config.get("checkpoint_dir", "weights/swinstainnet")
        self.num_epochs = int(config.get("num_epochs", 50))
        self.save_every = int(config.get("save_every", 10))
        self.val_every = int(config.get("val_every", 1))

        mixed_precision = "bf16" if precision == "bfloat16" else "no"
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
            kwargs_handlers=[ddp_kwargs],
        )
        self.device = self.accelerator.device
        self.accelerator.print(f"Starting SwinStainNet training on {self.device} | Precision: {precision}")
        self._validate_loss_config()

        self._setup(model, train_loader, val_loader)

    def _validate_loss_config(self) -> None:
        if (
            float(self.config.get("lambda_deep_edge", 0.0)) > 0.0
            and not bool(self.config.get("use_deep_edge_supervision", False))
        ):
            raise ValueError(
                "lambda_deep_edge is greater than zero, but use_deep_edge_supervision is disabled."
            )
        if (
            float(self.config.get("lambda_deep_edge", 0.0)) > 0.0
            and not bool(self.config.get("use_structure_branch", True))
        ):
            raise ValueError("Deep edge supervision requires the U-Net structure branch.")
        if (
            float(self.config.get("lambda_deep_hematoxylin_edge", 0.0)) > 0.0
            and not bool(self.config.get("use_deep_edge_supervision", False))
        ):
            raise ValueError(
                "lambda_deep_hematoxylin_edge is greater than zero, but "
                "use_deep_edge_supervision is disabled."
            )
        if (
            float(self.config.get("lambda_deep_hematoxylin_edge", 0.0)) > 0.0
            and not bool(self.config.get("use_structure_branch", True))
        ):
            raise ValueError("Deep hematoxylin supervision requires the U-Net structure branch.")
        if (
            float(self.config.get("lambda_dab_block", 0.0)) > 0.0
            or float(self.config.get("lambda_dab_aux_block", 0.0)) > 0.0
            or float(self.config.get("lambda_dab_continuous_block", 0.0)) > 0.0
            or float(self.config.get("lambda_dab_aux_continuous_block", 0.0)) > 0.0
        ):
            block_size = int(self.config.get("dab_block_size", 32))
            if block_size <= 0:
                raise ValueError("dab_block_size must be greater than zero.")

    def _setup(self, model, train_loader, val_loader) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.criterion_l1 = CharbonnierLoss().to(self.device)
        self.criterion_ssim = SSIMLoss().to(self.device)
        self.criterion_edge = EdgeLoss().to(self.device)
        self.hematoxylin_extractor = HematoxylinExtractor().to(self.device)
        self.criterion_hematoxylin_ms_ssim = MultiScaleSSIMLoss().to(self.device)
        self.criterion_dab_focal_tversky = FocalTverskyLoss(
            alpha=float(self.config.get("dab_focal_tversky_alpha", 0.7)),
            beta=float(self.config.get("dab_focal_tversky_beta", 0.3)),
            gamma=float(self.config.get("dab_focal_tversky_gamma", 1.33)),
        ).to(self.device)
        self.criterion_dab_aux_focal_bce = FocalBCEWithLogitsLoss(
            alpha=float(self.config.get("dab_aux_focal_bce_alpha", 0.75)),
            gamma=float(self.config.get("dab_aux_focal_bce_gamma", 2.0)),
        ).to(self.device)
        self.dab_extractor = DABExtractor(device=self.device, zero_baseline=True)
        self.pathology_encoder = None
        if float(self.config.get("lambda_pathology_feature", 0.0)) > 0.0:
            self.pathology_encoder = copy.deepcopy(model.encoder).to(self.device)
            self.pathology_encoder.requires_grad_(False)
            self.pathology_encoder.eval()
            self.pathology_encoder_input_size = int(getattr(model, "encoder_input_size", 224))
            self.pathology_encoder_mean = model.ctranspath_mean.detach().clone().to(self.device)
            self.pathology_encoder_std = model.ctranspath_std.detach().clone().to(self.device)
        self.criterion_lpips = None
        if float(self.config.get("lambda_lpips", 1.0)) > 0.0:
            self.criterion_lpips = self._build_lpips().to(self.device)
            self.criterion_lpips.requires_grad_(False)
            self.criterion_lpips.eval()

        (
            self.model,
            self.optimizer,
            self.train_loader,
        ) = self.accelerator.prepare(
            model,
            self.optimizer,
            train_loader,
        )
        self.val_loader = self.accelerator.prepare(val_loader) if val_loader is not None else None
        self.scheduler = self._build_scheduler(self.train_loader)

        self._raw_model = self.accelerator.unwrap_model(self.model)

        if self.resume_from_checkpoint and os.path.exists(self.resume_from_checkpoint):
            self.accelerator.print(f"Resuming from checkpoint: {self.resume_from_checkpoint}")
            self.accelerator.load_state(self.resume_from_checkpoint)
            custom_path = os.path.join(self.resume_from_checkpoint, "custom_state.pt")
            if os.path.exists(custom_path):
                custom = torch.load(custom_path, map_location=self.device, weights_only=False)
                self.current_epoch = int(custom.get("epoch", 0))
                self.best_val_loss = float(custom.get("best_val_loss", float("inf")))
                if "scheduler_state" in custom:
                    self.scheduler.load_state_dict(custom["scheduler_state"])
            self.accelerator.print(f"Restored at epoch {self.current_epoch}")

    def _build_lpips(self):
        try:
            import lpips
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "LPIPS loss is enabled for SwinStainNet, but the 'lpips' package is not installed. "
                "Install it or set lambda_lpips: 0.0 in the config."
            ) from exc

        return lpips.LPIPS(net="alex")

    def _build_scheduler(self, train_loader):
        warmup_epochs = int(self.config.get("warmup_epochs", 5))
        grad_accum = max(1, int(self.config.get("gradient_accumulation_steps", 1)))
        num_processes = max(1, int(self.accelerator.num_processes))
        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
        warmup_steps = max(1, warmup_epochs * steps_per_epoch)
        total_steps = max(1, self.num_epochs * steps_per_epoch)
        warmup = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=float(self.config.get("min_lr", 1e-6)),
        )
        self.accelerator.print(
            "SwinStainNet scheduler: "
            f"warmup_steps={warmup_steps}, total_steps={total_steps}, "
            f"steps_per_epoch={steps_per_epoch}, processes={num_processes}, grad_accum={grad_accum}"
        )
        return SequentialLR(self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    def _compute_losses(
        self,
        generated,
        target,
        he,
        aux_outputs: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the configured SwinStainNet training losses.

        Final selected morphology losses:
            lambda_l1: robust pixel reconstruction with Charbonnier/L1.
            lambda_ssim: local structural similarity in RGB space.
            lambda_edge: Sobel edge consistency for tissue morphology.
            lambda_lpips: perceptual similarity on resized RGB patches.
            lambda_deep_hematoxylin_edge: intermediate hematoxylin-structure
                edge supervision from decoder auxiliary heads.

        Final selected DAB-aware losses:
            lambda_dab_positive: positive-region overlap from RGB-derived DAB.
            lambda_dab_false_positive: suppress RGB-derived DAB outside GT DAB.
            lambda_dab_negative_patch: suppress RGB-derived DAB on globally
                negative patches.
            lambda_dab_aux_area: match auxiliary DAB positive area.
            lambda_dab_aux_false_positive: suppress auxiliary DAB outside GT DAB.
            lambda_dab_aux_negative_patch: suppress auxiliary DAB on globally
                negative patches.
            lambda_dab_aux_focal_tversky: sparse auxiliary DAB overlap loss.
            lambda_dab_aux_focal_bce: sparse auxiliary DAB pixel BCE on logits.
            lambda_dab_presence: patch-level BCE for DAB presence.

        Experimental losses kept for reproducibility, but not selected in the
        final recipe:
            lambda_deep_edge: RGB deep supervision at decoder stages.
            lambda_hematoxylin_edge: final-output hematoxylin edge consistency.
            lambda_hematoxylin_ms_ssim: multiscale hematoxylin SSIM.
            lambda_rgb_color_stats: per-image RGB mean/std matching.
            lambda_ihc_background_color_stats: DAB-negative background color
                statistics matching.
            lambda_stain_color_stats: coarse hematoxylin/DAB stain statistics.
            lambda_pathology_feature: frozen CTransPath feature consistency.
            lambda_dab: absolute RGB-derived DAB optical-density L1.
            lambda_dab_positive_intensity: RGB-derived DAB intensity on GT
                positive pixels.
            lambda_dab_area: RGB-derived DAB positive-area ratio matching.
            lambda_dab_focal_tversky: sparse RGB-derived DAB overlap loss.
            lambda_dab_block: block-level RGB DAB coverage matching.
            lambda_dab_continuous_block: block-level continuous RGB DAB matching.
            lambda_dab_aux: auxiliary DAB probability L1.
            lambda_dab_aux_positive: auxiliary DAB Dice overlap.
            lambda_dab_aux_block: block-level auxiliary DAB coverage matching.
            lambda_dab_aux_continuous_block: block-level continuous auxiliary
                DAB matching.
            lambda_dab_presence_negative: extra negative-only presence penalty.
            lambda_dab_weighted_recon: reconstruction reweighted by GT DAB.
        """
        generated_loss = self._to_loss_range(generated)
        target_loss = target.clamp(-1.0, 1.0)
        generated_rgb01 = self._loss_range_to_rgb01(generated_loss)
        target_rgb01 = self._loss_range_to_rgb01(target_loss)
        he_loss = he.clamp(-1.0, 1.0)

        lambda_hematoxylin_edge = float(self.config.get("lambda_hematoxylin_edge", 0.0))
        lambda_hematoxylin_ms_ssim = float(self.config.get("lambda_hematoxylin_ms_ssim", 0.0))
        lambda_deep_hematoxylin_edge = float(
            self.config.get("lambda_deep_hematoxylin_edge", 0.0)
        )
        lambda_stain_color_stats = float(self.config.get("lambda_stain_color_stats", 0.0))
        needs_hematoxylin = (
            lambda_hematoxylin_edge > 0.0
            or lambda_hematoxylin_ms_ssim > 0.0
            or lambda_deep_hematoxylin_edge > 0.0
            or lambda_stain_color_stats > 0.0
        )
        if needs_hematoxylin:
            generated_hematoxylin_raw = self.hematoxylin_extractor(
                generated_loss.float(),
                normalize="none",
                input_range="-1,1",
            )
            he_hematoxylin_raw = self.hematoxylin_extractor(
                he_loss.float(),
                normalize="none",
                input_range="-1,1",
            ).detach()
            generated_hematoxylin, he_hematoxylin = self._normalize_hematoxylin_pair(
                generated_hematoxylin_raw,
                he_hematoxylin_raw,
            )
        else:
            generated_hematoxylin_raw = None
            he_hematoxylin_raw = None
            generated_hematoxylin = None
            he_hematoxylin = None

        loss_l1 = self.criterion_l1(generated_loss, target_loss)
        loss_ssim = self.criterion_ssim(generated_loss, target_loss)
        lambda_edge = float(self.config.get("lambda_edge", 0.0))
        if lambda_edge > 0.0:
            loss_edge = self.criterion_edge(generated_loss, target_loss)
        else:
            loss_edge = generated.new_tensor(0.0)

        lambda_deep_edge = float(self.config.get("lambda_deep_edge", 0.0))
        if lambda_deep_edge > 0.0:
            loss_deep_edge = self._deep_edge_supervision_loss(aux_outputs or {}, target_loss)
        else:
            loss_deep_edge = generated.new_tensor(0.0)

        loss_hematoxylin_edge = (
            self.criterion_edge(generated_hematoxylin, he_hematoxylin)
            if lambda_hematoxylin_edge > 0.0
            else generated.new_tensor(0.0)
        )
        loss_hematoxylin_ms_ssim = (
            self.criterion_hematoxylin_ms_ssim(generated_hematoxylin, he_hematoxylin)
            if lambda_hematoxylin_ms_ssim > 0.0
            else generated.new_tensor(0.0)
        )
        loss_deep_hematoxylin_edge = (
            self._deep_hematoxylin_edge_loss(aux_outputs or {}, he_hematoxylin_raw)
            if lambda_deep_hematoxylin_edge > 0.0
            else generated.new_tensor(0.0)
        )

        # Experimental, not selected: optional color/statistical losses operate
        # on global or masked channel statistics. They are disabled unless their
        # weights are explicitly set.
        lambda_rgb_color_stats = float(self.config.get("lambda_rgb_color_stats", 0.0))
        loss_rgb_color_stats = (
            self._channel_statistics_loss(generated_rgb01, target_rgb01)
            if lambda_rgb_color_stats > 0.0
            else generated.new_tensor(0.0)
        )
        lambda_ihc_background_color_stats = float(self.config.get("lambda_ihc_background_color_stats", 0.0))
        loss_ihc_background_color_stats = (
            self._ihc_background_color_statistics_loss(generated_rgb01, target_rgb01)
            if lambda_ihc_background_color_stats > 0.0
            else generated.new_tensor(0.0)
        )
        loss_stain_color_stats = (
            self._stain_statistics_loss(
                generated_hematoxylin_raw,
                he_hematoxylin_raw,
                generated_rgb01,
                target_rgb01,
            )
            if lambda_stain_color_stats > 0.0
            else generated.new_tensor(0.0)
        )

        # Experimental, not selected: frozen CTransPath feature consistency
        # compares generated and source H&E features in semantic feature space.
        lambda_pathology_feature = float(self.config.get("lambda_pathology_feature", 0.0))
        loss_pathology_feature = (
            self._pathology_feature_loss(generated_loss, he_loss)
            if lambda_pathology_feature > 0.0
            else generated.new_tensor(0.0)
        )

        lambda_lpips = float(self.config.get("lambda_lpips", 1.0))
        if lambda_lpips > 0.0:
            if self.criterion_lpips is None:
                raise RuntimeError("LPIPS criterion is not initialized while lambda_lpips is greater than zero.")
            lpips_size = int(self.config.get("lpips_size", 128))
            gen_lpips = F.interpolate(generated_loss, size=lpips_size, mode="bilinear", align_corners=False)
            target_lpips = F.interpolate(target_loss, size=lpips_size, mode="bilinear", align_corners=False)
            loss_lpips = self.criterion_lpips(gen_lpips.float(), target_lpips.float()).mean()
        else:
            loss_lpips = generated.new_tensor(0.0)

        # DAB-related losses can supervise either DAB extracted from the RGB
        # output or the auxiliary DAB head. Each term is gated by its own weight;
        # only the final selected subset should be enabled for the final recipe.
        lambda_dab = float(self.config.get("lambda_dab", 0.0))
        lambda_dab_positive_intensity = float(
            self.config.get("lambda_dab_positive_intensity", 0.0)
        )
        lambda_dab_positive = float(self.config.get("lambda_dab_positive", 0.0))
        lambda_dab_aux = float(self.config.get("lambda_dab_aux", 0.0))
        lambda_dab_aux_positive = float(self.config.get("lambda_dab_aux_positive", 0.0))
        lambda_dab_weighted_recon = float(self.config.get("lambda_dab_weighted_recon", 0.0))
        lambda_dab_area = float(self.config.get("lambda_dab_area", 0.0))
        lambda_dab_false_positive = float(self.config.get("lambda_dab_false_positive", 0.0))
        lambda_dab_block = float(self.config.get("lambda_dab_block", 0.0))
        lambda_dab_continuous_block = float(self.config.get("lambda_dab_continuous_block", 0.0))
        lambda_dab_aux_area = float(self.config.get("lambda_dab_aux_area", 0.0))
        lambda_dab_aux_false_positive = float(self.config.get("lambda_dab_aux_false_positive", 0.0))
        lambda_dab_aux_block = float(self.config.get("lambda_dab_aux_block", 0.0))
        lambda_dab_aux_continuous_block = float(
            self.config.get("lambda_dab_aux_continuous_block", 0.0)
        )
        lambda_dab_focal_tversky = float(self.config.get("lambda_dab_focal_tversky", 0.0))
        lambda_dab_aux_focal_tversky = float(
            self.config.get("lambda_dab_aux_focal_tversky", 0.0)
        )
        lambda_dab_aux_focal_bce = float(
            self.config.get("lambda_dab_aux_focal_bce", 0.0)
        )
        lambda_dab_presence = float(self.config.get("lambda_dab_presence", 0.0))
        lambda_dab_presence_negative = float(
            self.config.get("lambda_dab_presence_negative", 0.0)
        )
        lambda_dab_negative_patch = float(self.config.get("lambda_dab_negative_patch", 0.0))
        lambda_dab_aux_negative_patch = float(
            self.config.get("lambda_dab_aux_negative_patch", 0.0)
        )
        needs_dab_targets = (
            lambda_dab > 0.0
            or lambda_dab_positive_intensity > 0.0
            or lambda_dab_positive > 0.0
            or lambda_dab_aux > 0.0
            or lambda_dab_aux_positive > 0.0
            or lambda_dab_weighted_recon > 0.0
            or lambda_dab_area > 0.0
            or lambda_dab_false_positive > 0.0
            or lambda_dab_block > 0.0
            or lambda_dab_continuous_block > 0.0
            or lambda_dab_aux_area > 0.0
            or lambda_dab_aux_false_positive > 0.0
            or lambda_dab_aux_block > 0.0
            or lambda_dab_aux_continuous_block > 0.0
            or lambda_dab_focal_tversky > 0.0
            or lambda_dab_aux_focal_tversky > 0.0
            or lambda_dab_aux_focal_bce > 0.0
            or lambda_dab_presence > 0.0
            or lambda_dab_presence_negative > 0.0
            or lambda_dab_negative_patch > 0.0
            or lambda_dab_aux_negative_patch > 0.0
        )
        if needs_dab_targets:
            dab_target_abs = self.dab_extractor.extract_dab_intensity(target_rgb01.float(), normalize="none")
            dab_target_norm = self._normalize_dab_for_positive_loss(dab_target_abs)
            dab_target_binary = self._binary_dab_target(dab_target_norm)
            dab_presence_target = self._dab_presence_target(dab_target_binary)
        else:
            dab_target_abs = generated.new_tensor(0.0)
            dab_target_norm = None
            dab_target_binary = None
            dab_presence_target = None

        if (
            lambda_dab > 0.0
            or lambda_dab_positive_intensity > 0.0
            or lambda_dab_positive > 0.0
            or lambda_dab_area > 0.0
            or lambda_dab_false_positive > 0.0
            or lambda_dab_block > 0.0
            or lambda_dab_continuous_block > 0.0
            or lambda_dab_focal_tversky > 0.0
            or lambda_dab_negative_patch > 0.0
        ):
            dab_gen_abs = self.dab_extractor.extract_dab_intensity(generated_rgb01.float(), normalize="none")
            dab_gen_norm = self._normalize_dab_for_positive_loss(dab_gen_abs)
            gen_pos = self._soft_dab_positive_map(dab_gen_norm)
            loss_dab = F.l1_loss(dab_gen_abs, dab_target_abs) if lambda_dab > 0.0 else generated.new_tensor(0.0)
            loss_dab_positive_intensity = (
                self._masked_dab_intensity_loss(
                    dab_gen_abs,
                    dab_target_abs,
                    dab_target_binary,
                )
                if lambda_dab_positive_intensity > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_positive = (
                self._soft_dab_dice_loss(dab_gen_norm, dab_target_norm)
                if lambda_dab_positive > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_area = (
                self._dab_area_ratio_loss(gen_pos, dab_target_binary)
                if lambda_dab_area > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_false_positive = (
                self._dab_false_positive_loss(gen_pos, dab_target_binary)
                if lambda_dab_false_positive > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_block = (
                self._dab_block_coverage_loss(gen_pos, dab_target_binary)
                if lambda_dab_block > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_continuous_block = (
                self._dab_block_coverage_loss(dab_gen_norm, dab_target_norm)
                if lambda_dab_continuous_block > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_focal_tversky = (
                self.criterion_dab_focal_tversky(gen_pos, dab_target_binary)
                if lambda_dab_focal_tversky > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_negative_patch = (
                self._dab_negative_patch_loss(gen_pos, dab_presence_target)
                if lambda_dab_negative_patch > 0.0
                else generated.new_tensor(0.0)
            )
        else:
            loss_dab = generated.new_tensor(0.0)
            loss_dab_positive_intensity = generated.new_tensor(0.0)
            loss_dab_positive = generated.new_tensor(0.0)
            loss_dab_area = generated.new_tensor(0.0)
            loss_dab_false_positive = generated.new_tensor(0.0)
            loss_dab_block = generated.new_tensor(0.0)
            loss_dab_continuous_block = generated.new_tensor(0.0)
            loss_dab_focal_tversky = generated.new_tensor(0.0)
            loss_dab_negative_patch = generated.new_tensor(0.0)

        dab_presence_logits = (aux_outputs or {}).get("dab_presence_logits")
        if lambda_dab_presence > 0.0 or lambda_dab_presence_negative > 0.0:
            if dab_presence_logits is None:
                raise RuntimeError(
                    "DAB presence losses are enabled but the model did not return "
                    "dab_presence_logits. Enable use_dab_presence_head."
                )
            dab_presence_logits = dab_presence_logits.float().view(-1)
            loss_dab_presence = (
                F.binary_cross_entropy_with_logits(dab_presence_logits, dab_presence_target)
                if lambda_dab_presence > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_presence_negative = (
                self._dab_presence_negative_loss(dab_presence_logits, dab_presence_target)
                if lambda_dab_presence_negative > 0.0
                else generated.new_tensor(0.0)
            )
        else:
            loss_dab_presence = generated.new_tensor(0.0)
            loss_dab_presence_negative = generated.new_tensor(0.0)

        dab_aux = (aux_outputs or {}).get("dab")
        if dab_aux is not None and (
            lambda_dab_aux > 0.0
            or lambda_dab_aux_positive > 0.0
            or lambda_dab_aux_area > 0.0
            or lambda_dab_aux_false_positive > 0.0
            or lambda_dab_aux_block > 0.0
            or lambda_dab_aux_continuous_block > 0.0
            or lambda_dab_aux_focal_tversky > 0.0
            or lambda_dab_aux_focal_bce > 0.0
            or lambda_dab_aux_negative_patch > 0.0
        ):
            dab_aux = dab_aux.float()
            dab_aux_map = dab_aux[:, 0] if dab_aux.ndim == 4 else dab_aux
            dab_aux_logits = (aux_outputs or {}).get("dab_logits")
            if dab_aux_logits is None:
                # Backward-compatible fallback for custom decoders that only
                # expose probabilities.
                dab_aux_logits = torch.logit(dab_aux.clamp(1e-6, 1.0 - 1e-6))
            dab_aux_logits = dab_aux_logits.float()
            dab_aux_logits_map = (
                dab_aux_logits[:, 0] if dab_aux_logits.ndim == 4 else dab_aux_logits
            )
            aux_pos = torch.sigmoid(dab_aux_logits_map)
            loss_dab_aux = (
                F.l1_loss(dab_aux_map, dab_target_norm)
                if lambda_dab_aux > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_positive = (
                self._dice_loss_from_probabilities(aux_pos, dab_target_binary)
                if lambda_dab_aux_positive > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_area = (
                self._dab_area_ratio_loss(aux_pos, dab_target_binary)
                if lambda_dab_aux_area > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_false_positive = (
                self._dab_false_positive_loss(aux_pos, dab_target_binary)
                if lambda_dab_aux_false_positive > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_block = (
                self._dab_block_coverage_loss(aux_pos, dab_target_binary)
                if lambda_dab_aux_block > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_continuous_block = (
                self._dab_block_coverage_loss(dab_aux_map, dab_target_norm)
                if lambda_dab_aux_continuous_block > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_focal_tversky = (
                self.criterion_dab_focal_tversky(aux_pos, dab_target_binary)
                if lambda_dab_aux_focal_tversky > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_focal_bce = (
                self.criterion_dab_aux_focal_bce(dab_aux_logits_map, dab_target_binary)
                if lambda_dab_aux_focal_bce > 0.0
                else generated.new_tensor(0.0)
            )
            loss_dab_aux_negative_patch = (
                self._dab_negative_patch_loss(aux_pos, dab_presence_target)
                if lambda_dab_aux_negative_patch > 0.0
                else generated.new_tensor(0.0)
            )
        else:
            loss_dab_aux = generated.new_tensor(0.0)
            loss_dab_aux_positive = generated.new_tensor(0.0)
            loss_dab_aux_area = generated.new_tensor(0.0)
            loss_dab_aux_false_positive = generated.new_tensor(0.0)
            loss_dab_aux_block = generated.new_tensor(0.0)
            loss_dab_aux_continuous_block = generated.new_tensor(0.0)
            loss_dab_aux_focal_tversky = generated.new_tensor(0.0)
            loss_dab_aux_focal_bce = generated.new_tensor(0.0)
            loss_dab_aux_negative_patch = generated.new_tensor(0.0)

        if lambda_dab_weighted_recon > 0.0:
            dab_weight_source = str(self.config.get("dab_weighted_recon_source", "norm")).lower()
            if dab_weight_source == "abs":
                abs_scale = float(self.config.get("dab_weighted_recon_abs_scale", 1.0))
                if abs_scale <= 0.0:
                    raise ValueError("dab_weighted_recon_abs_scale must be greater than zero.")
                dab_weight_input = dab_target_abs / abs_scale
            elif dab_weight_source == "norm":
                dab_weight_input = dab_target_norm
            else:
                raise ValueError("dab_weighted_recon_source must be one of: 'norm', 'abs'")
            dab_weight = self._dab_reconstruction_weight(dab_weight_input)
            loss_dab_weighted_recon = self._weighted_l1_loss(generated_loss, target_loss, dab_weight)
        else:
            loss_dab_weighted_recon = generated.new_tensor(0.0)

        total = (
            float(self.config.get("lambda_l1", 1.0)) * loss_l1
            + float(self.config.get("lambda_ssim", 0.5)) * loss_ssim
            + lambda_edge * loss_edge
            + lambda_deep_edge * loss_deep_edge
            + lambda_hematoxylin_edge * loss_hematoxylin_edge
            + lambda_hematoxylin_ms_ssim * loss_hematoxylin_ms_ssim
            + lambda_deep_hematoxylin_edge * loss_deep_hematoxylin_edge
            + lambda_rgb_color_stats * loss_rgb_color_stats
            + lambda_ihc_background_color_stats * loss_ihc_background_color_stats
            + lambda_stain_color_stats * loss_stain_color_stats
            + lambda_pathology_feature * loss_pathology_feature
            + lambda_lpips * loss_lpips
            + lambda_dab * loss_dab
            + lambda_dab_positive_intensity * loss_dab_positive_intensity
            + lambda_dab_positive * loss_dab_positive
            + lambda_dab_area * loss_dab_area
            + lambda_dab_false_positive * loss_dab_false_positive
            + lambda_dab_block * loss_dab_block
            + lambda_dab_continuous_block * loss_dab_continuous_block
            + lambda_dab_focal_tversky * loss_dab_focal_tversky
            + lambda_dab_presence * loss_dab_presence
            + lambda_dab_presence_negative * loss_dab_presence_negative
            + lambda_dab_negative_patch * loss_dab_negative_patch
            + lambda_dab_aux * loss_dab_aux
            + lambda_dab_aux_positive * loss_dab_aux_positive
            + lambda_dab_aux_area * loss_dab_aux_area
            + lambda_dab_aux_false_positive * loss_dab_aux_false_positive
            + lambda_dab_aux_block * loss_dab_aux_block
            + lambda_dab_aux_continuous_block * loss_dab_aux_continuous_block
            + lambda_dab_aux_focal_tversky * loss_dab_aux_focal_tversky
            + lambda_dab_aux_focal_bce * loss_dab_aux_focal_bce
            + lambda_dab_aux_negative_patch * loss_dab_aux_negative_patch
            + lambda_dab_weighted_recon * loss_dab_weighted_recon
        )
        return {
            "total": total,
            "l1": loss_l1,
            "ssim": loss_ssim,
            "edge": loss_edge,
            "deep_edge": loss_deep_edge,
            "hematoxylin_edge": loss_hematoxylin_edge,
            "hematoxylin_ms_ssim": loss_hematoxylin_ms_ssim,
            "deep_hematoxylin_edge": loss_deep_hematoxylin_edge,
            "rgb_color_stats": loss_rgb_color_stats,
            "ihc_background_color_stats": loss_ihc_background_color_stats,
            "stain_color_stats": loss_stain_color_stats,
            "pathology_feature": loss_pathology_feature,
            "lpips": loss_lpips,
            "dab": loss_dab,
            "dab_positive_intensity": loss_dab_positive_intensity,
            "dab_positive": loss_dab_positive,
            "dab_area": loss_dab_area,
            "dab_false_positive": loss_dab_false_positive,
            "dab_block": loss_dab_block,
            "dab_continuous_block": loss_dab_continuous_block,
            "dab_focal_tversky": loss_dab_focal_tversky,
            "dab_presence": loss_dab_presence,
            "dab_presence_negative": loss_dab_presence_negative,
            "dab_negative_patch": loss_dab_negative_patch,
            "dab_aux": loss_dab_aux,
            "dab_aux_positive": loss_dab_aux_positive,
            "dab_aux_area": loss_dab_aux_area,
            "dab_aux_false_positive": loss_dab_aux_false_positive,
            "dab_aux_block": loss_dab_aux_block,
            "dab_aux_continuous_block": loss_dab_aux_continuous_block,
            "dab_aux_focal_tversky": loss_dab_aux_focal_tversky,
            "dab_aux_focal_bce": loss_dab_aux_focal_bce,
            "dab_aux_negative_patch": loss_dab_aux_negative_patch,
            "dab_weighted_recon": loss_dab_weighted_recon,
        }

    @staticmethod
    def _channel_statistics_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Match per-image channel mean/std without enforcing pixel alignment."""
        prediction = prediction.float().clamp(0.0, 1.0)
        target = target.float().clamp(0.0, 1.0)
        dims = (-2, -1)
        pred_mean = prediction.mean(dim=dims)
        target_mean = target.detach().mean(dim=dims)
        pred_std = prediction.std(dim=dims)
        target_std = target.detach().std(dim=dims)
        return F.l1_loss(pred_mean, target_mean) + F.l1_loss(pred_std, target_std)

    def _stain_statistics_loss(
        self,
        generated_hematoxylin_raw: torch.Tensor,
        he_hematoxylin_raw: torch.Tensor,
        generated_rgb01: torch.Tensor,
        target_rgb01: torch.Tensor,
    ) -> torch.Tensor:
        """Match coarse H/DAB stain statistics while preserving morphology losses.

        Hematoxylin statistics are compared to the source H&E structure signal,
        while DAB statistics are compared to the target IHC stain distribution.
        This encourages an IHC-like palette without requiring exact DAB pixels
        to align across serial sections.
        """
        if generated_hematoxylin_raw is None or he_hematoxylin_raw is None:
            raise RuntimeError(
                "Stain color statistics require hematoxylin extraction. "
                "This should be enabled automatically when lambda_stain_color_stats > 0."
            )
        generated_dab = self.dab_extractor.extract_dab_intensity(generated_rgb01.float(), normalize="none").unsqueeze(1)
        target_dab = self.dab_extractor.extract_dab_intensity(target_rgb01.float(), normalize="none").unsqueeze(1)
        generated_stains = torch.cat([generated_hematoxylin_raw.float(), generated_dab], dim=1)
        target_stains = torch.cat([he_hematoxylin_raw.detach().float(), target_dab.detach()], dim=1)
        return self._channel_statistics_loss(generated_stains, target_stains)

    def _ihc_background_color_statistics_loss(
        self,
        generated_rgb01: torch.Tensor,
        target_rgb01: torch.Tensor,
    ) -> torch.Tensor:
        """Match IHC-like background color only where target DAB is absent.

        A global RGB statistics loss can push the whole prediction toward the
        average brown/orange color of DAB-positive targets. This masked variant
        uses the target IHC only to identify DAB-negative background pixels and
        matches color statistics there, encouraging the gray/blue IHC palette
        without asking every pixel to become brown.
        """
        target_dab_abs = self.dab_extractor.extract_dab_intensity(target_rgb01.float(), normalize="none")
        target_dab_norm = self._normalize_dab_for_positive_loss(target_dab_abs)
        background_mask = 1.0 - self._binary_dab_target(target_dab_norm)
        return self._masked_channel_statistics_loss(
            generated_rgb01.float().clamp(0.0, 1.0),
            target_rgb01.float().clamp(0.0, 1.0),
            background_mask.unsqueeze(1),
        )

    @staticmethod
    def _masked_channel_statistics_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Match channel mean/std under a spatial mask."""
        mask = mask.detach().to(dtype=prediction.dtype, device=prediction.device)
        if mask.shape[-2:] != prediction.shape[-2:]:
            mask = F.interpolate(mask, size=prediction.shape[-2:], mode="nearest")
        denom = mask.sum(dim=(-2, -1)).clamp(min=1.0)
        pred_mean = (prediction * mask).sum(dim=(-2, -1)) / denom
        target_mean = (target.detach() * mask).sum(dim=(-2, -1)) / denom
        pred_var = (((prediction - pred_mean[..., None, None]) * mask) ** 2).sum(dim=(-2, -1)) / denom
        target_var = (((target.detach() - target_mean[..., None, None]) * mask) ** 2).sum(dim=(-2, -1)) / denom
        pred_std = pred_var.clamp(min=1e-8).sqrt()
        target_std = target_var.clamp(min=1e-8).sqrt()
        return F.l1_loss(pred_mean, target_mean) + F.l1_loss(pred_std, target_std)

    def _deep_edge_supervision_loss(
        self,
        aux_outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        stage_names = ("64", "128", "256")
        raw_weights = str(self.config.get("deep_edge_weights", "0.25,0.5,1.0"))
        weights = [float(value.strip()) for value in raw_weights.replace(":", ",").split(",") if value.strip()]
        if len(weights) != len(stage_names):
            raise ValueError(
                "deep_edge_weights must provide three values for 64/128/256, "
                f"got {raw_weights!r}."
            )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError("deep_edge_weights must be non-negative and contain at least one positive value.")

        weighted_losses = []
        for stage_name, weight in zip(stage_names, weights):
            prediction = aux_outputs.get(f"deep_edge_{stage_name}")
            if prediction is None:
                raise RuntimeError(
                    "Deep edge loss is enabled but the model did not return "
                    f"deep_edge_{stage_name}. Enable use_deep_edge_supervision."
                )
            prediction = self._to_loss_range(prediction)
            target_scaled = F.interpolate(
                target,
                size=prediction.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            weighted_losses.append(float(weight) * self.criterion_edge(prediction, target_scaled))
        return sum(weighted_losses) / sum(weights)

    def _deep_hematoxylin_edge_loss(
        self,
        aux_outputs: dict[str, torch.Tensor],
        he_hematoxylin_raw: torch.Tensor,
    ) -> torch.Tensor:
        stage_names = ("64", "128", "256")
        raw_weights = str(
            self.config.get(
                "deep_hematoxylin_edge_weights",
                self.config.get("deep_edge_weights", "0.25,0.5,1.0"),
            )
        )
        weights = [
            float(value.strip())
            for value in raw_weights.replace(":", ",").split(",")
            if value.strip()
        ]
        if len(weights) != len(stage_names):
            raise ValueError(
                "deep_hematoxylin_edge_weights must provide three values for "
                f"64/128/256, got {raw_weights!r}."
            )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError(
                "deep_hematoxylin_edge_weights must be non-negative and contain "
                "at least one positive value."
            )

        weighted_losses = []
        for stage_name, weight in zip(stage_names, weights):
            prediction = aux_outputs.get(f"deep_edge_{stage_name}")
            if prediction is None:
                raise RuntimeError(
                    "Deep hematoxylin edge loss is enabled but the model did not "
                    f"return deep_edge_{stage_name}. Enable use_deep_edge_supervision."
                )
            prediction_hematoxylin_raw = self.hematoxylin_extractor(
                self._to_loss_range(prediction).float(),
                normalize="none",
                input_range="-1,1",
            )
            target_raw_scaled = F.interpolate(
                he_hematoxylin_raw,
                size=prediction_hematoxylin_raw.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            prediction_hematoxylin, target_scaled = self._normalize_hematoxylin_pair(
                prediction_hematoxylin_raw,
                target_raw_scaled,
            )
            weighted_losses.append(
                float(weight) * self.criterion_edge(prediction_hematoxylin, target_scaled)
            )
        return sum(weighted_losses) / sum(weights)

    @staticmethod
    def _normalize_hematoxylin_pair(
        prediction: torch.Tensor,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize both maps with the detached H&E reference scale.

        Using a separate prediction maximum would let a nearly flat output
        amplify tiny artifacts and satisfy structural losses without learning
        the actual tissue contrast.
        """
        scale = reference.detach().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        # Keep values above the reference maximum differentiable so excessive
        # hematoxylin is penalized instead of being hidden by saturation.
        return (prediction / scale).clamp_min(0.0), (reference / scale).clamp(0.0, 1.0)

    def _prepare_pathology_encoder_input(self, image: torch.Tensor) -> torch.Tensor:
        image = ((image.clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(0.0, 1.0)
        if image.shape[-2:] != (
            self.pathology_encoder_input_size,
            self.pathology_encoder_input_size,
        ):
            image = F.interpolate(
                image,
                size=(self.pathology_encoder_input_size, self.pathology_encoder_input_size),
                mode="bilinear",
                align_corners=False,
            )
        mean = self.pathology_encoder_mean.to(device=image.device, dtype=image.dtype)
        std = self.pathology_encoder_std.to(device=image.device, dtype=image.dtype)
        return (image - mean) / std

    def _pathology_feature_loss(
        self,
        generated: torch.Tensor,
        he: torch.Tensor,
    ) -> torch.Tensor:
        if self.pathology_encoder is None:
            raise RuntimeError(
                "Pathology feature loss is enabled but its frozen CTransPath encoder "
                "was not initialized."
            )
        generated_input = self._prepare_pathology_encoder_input(generated)
        he_input = self._prepare_pathology_encoder_input(he)
        with torch.no_grad():
            he_features = self.pathology_encoder(he_input)
        generated_features = self.pathology_encoder(generated_input)

        raw_weights = str(self.config.get("pathology_feature_weights", "1,1,1,1"))
        weights = [
            float(value.strip())
            for value in raw_weights.replace(":", ",").split(",")
            if value.strip()
        ]
        if len(weights) != len(generated_features):
            raise ValueError(
                "pathology_feature_weights must match the number of CTransPath "
                f"feature maps ({len(generated_features)}), got {raw_weights!r}."
            )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError(
                "pathology_feature_weights must be non-negative and contain at "
                "least one positive value."
            )

        losses = []
        for generated_feature, he_feature, weight in zip(
            generated_features,
            he_features,
            weights,
        ):
            generated_feature = F.normalize(generated_feature.float(), dim=1)
            he_feature = F.normalize(he_feature.float(), dim=1)
            losses.append(float(weight) * F.l1_loss(generated_feature, he_feature))
        return sum(losses) / sum(weights)

    def _context_diagnostic_logs(
        self,
        aux_outputs: dict[str, torch.Tensor],
        prefix: str,
    ) -> dict[str, float]:
        logs = {}
        for key, value in aux_outputs.items():
            if (
                not key.startswith(("context_", "dab_rgb_"))
                or not torch.is_tensor(value)
                or value.numel() != 1
            ):
                continue
            logs[f"{prefix}/{key}"] = float(value.detach().float().item())
        return logs

    def _learning_rate_logs(self) -> dict[str, float]:
        logs = {"train/lr": float(self.optimizer.param_groups[0]["lr"])}
        if len(self.optimizer.param_groups) > 1:
            logs["train/encoder_lr"] = float(self.optimizer.param_groups[1]["lr"])
        return logs

    def _to_loss_range(self, tensor: torch.Tensor) -> torch.Tensor:
        """Map generated tensors to the target/LPIPS/SSIM range [-1, 1]."""
        activation = str(self.config.get("output_activation", "tanh")).lower()
        if activation == "sigmoid":
            return tensor.clamp(0.0, 1.0) * 2.0 - 1.0
        if activation == "tanh":
            return tensor.clamp(-1.0, 1.0)
        if activation == "none":
            return tensor.clamp(-1.0, 1.0)
        raise ValueError("output_activation must be one of: 'tanh', 'sigmoid', 'none'")

    def _loss_range_to_rgb01(self, tensor: torch.Tensor) -> torch.Tensor:
        return ((tensor.clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(0.0, 1.0)

    def _soft_dab_dice_loss(
        self,
        dab_gen: torch.Tensor,
        dab_target: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        gen_pos = self._soft_dab_positive_map(dab_gen)
        target_pos = self._soft_dab_positive_map(dab_target)
        intersection = (gen_pos * target_pos).sum(dim=(1, 2))
        denominator = gen_pos.sum(dim=(1, 2)) + target_pos.sum(dim=(1, 2))
        dice = (2.0 * intersection + eps) / (denominator + eps)
        return 1.0 - dice.mean()

    def _soft_dab_positive_map(self, dab_map: torch.Tensor) -> torch.Tensor:
        threshold = float(self.config.get("dab_positive_threshold", 0.25))
        sharpness = float(self.config.get("dab_positive_sharpness", 20.0))
        return torch.sigmoid((dab_map - threshold) * sharpness)

    def _binary_dab_target(self, dab_target: torch.Tensor) -> torch.Tensor:
        """Create the fixed binary supervision mask used by the DAB head."""
        threshold = float(self.config.get("dab_positive_threshold", 0.25))
        return (dab_target >= threshold).to(dtype=dab_target.dtype)

    def _dab_presence_target(self, target_pos: torch.Tensor) -> torch.Tensor:
        """Patch-level DAB presence label derived from GT positive area."""
        area_threshold = float(self.config.get("dab_presence_area_threshold", 0.01))
        if area_threshold < 0.0:
            raise ValueError("dab_presence_area_threshold must be non-negative.")
        area = target_pos.detach().float().mean(dim=(1, 2))
        return (area >= area_threshold).to(dtype=target_pos.dtype)

    @staticmethod
    def _dab_presence_negative_loss(
        presence_logits: torch.Tensor,
        presence_target: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        negative = (1.0 - presence_target).to(dtype=presence_logits.dtype)
        negative_loss = F.softplus(presence_logits) * negative
        return negative_loss.sum() / negative.sum().clamp(min=eps)

    @staticmethod
    def _dab_negative_patch_loss(
        probability: torch.Tensor,
        presence_target: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Suppress any predicted DAB on patches whose GT has no DAB presence."""
        probability = probability.clamp(0.0, 1.0)
        negative = (1.0 - presence_target).to(device=probability.device, dtype=probability.dtype)
        per_patch_area = probability.mean(dim=(1, 2))
        return (per_patch_area * negative).sum() / negative.sum().clamp(min=eps)

    @staticmethod
    def _dice_loss_from_probabilities(
        probability: torch.Tensor,
        target: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        probability = probability.clamp(0.0, 1.0)
        target = target.to(dtype=probability.dtype).clamp(0.0, 1.0)
        intersection = (probability * target).sum(dim=(1, 2))
        denominator = probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        dice = (2.0 * intersection + eps) / (denominator + eps)
        return 1.0 - dice.mean()

    @staticmethod
    def _masked_dab_intensity_loss(
        generated: torch.Tensor,
        target: torch.Tensor,
        positive_mask: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Match DAB optical density only where the GT is DAB-positive."""
        mask = positive_mask.to(device=generated.device, dtype=generated.dtype)
        weighted_error = (generated - target).abs() * mask
        return weighted_error.sum() / mask.sum().clamp(min=eps)

    def _dab_area_ratio_loss(self, gen_pos: torch.Tensor, target_pos: torch.Tensor) -> torch.Tensor:
        gen_area = gen_pos.mean(dim=(1, 2))
        target_area = target_pos.mean(dim=(1, 2))
        return F.l1_loss(gen_area, target_area)

    def _dab_false_positive_loss(self, gen_pos: torch.Tensor, target_pos: torch.Tensor) -> torch.Tensor:
        # Penalize generated DAB probability where the GT soft DAB mask is negative.
        return (gen_pos * (1.0 - target_pos)).mean()

    def _dab_block_coverage_loss(self, gen_pos: torch.Tensor, target_pos: torch.Tensor) -> torch.Tensor:
        """Match local DAB-positive coverage instead of only global image area."""
        block_size = int(self.config.get("dab_block_size", 32))
        if block_size <= 0:
            raise ValueError("dab_block_size must be greater than zero.")

        gen = gen_pos.clamp(0.0, 1.0)
        target = target_pos.to(device=gen.device, dtype=gen.dtype).clamp(0.0, 1.0).detach()
        if gen.ndim == 3:
            gen = gen.unsqueeze(1)
        if target.ndim == 3:
            target = target.unsqueeze(1)
        if gen.shape[-2:] != target.shape[-2:]:
            target = F.interpolate(target, size=gen.shape[-2:], mode="nearest")

        height, width = gen.shape[-2:]
        if height < block_size or width < block_size:
            return F.smooth_l1_loss(gen, target)

        crop_h = height - (height % block_size)
        crop_w = width - (width % block_size)
        gen = gen[..., :crop_h, :crop_w]
        target = target[..., :crop_h, :crop_w]
        gen_coverage = F.avg_pool2d(gen, kernel_size=block_size, stride=block_size)
        target_coverage = F.avg_pool2d(target, kernel_size=block_size, stride=block_size)
        return F.smooth_l1_loss(gen_coverage, target_coverage)

    def _normalize_dab_for_positive_loss(self, dab_abs: torch.Tensor) -> torch.Tensor:
        """Normalize absolute DAB OD maps before soft positive-area losses.

        Per-image max normalization is available for backwards compatibility, but
        absolute scaling is the default because max normalization can turn weak
        unstained background variation into false positive supervision.
        """
        mode = str(self.config.get("dab_positive_normalization", "abs")).lower()
        if mode == "abs":
            scale = float(self.config.get("dab_positive_abs_scale", 1.0))
            if scale <= 0.0:
                raise ValueError("dab_positive_abs_scale must be greater than zero.")
            return (dab_abs / scale).clamp(0.0, 1.0)
        if mode == "max":
            mx = dab_abs.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            return (dab_abs / mx).clamp(0.0, 1.0)
        raise ValueError("dab_positive_normalization must be one of: 'abs', 'max'")

    def _dab_reconstruction_weight(self, dab_target: torch.Tensor) -> torch.Tensor:
        threshold = float(self.config.get("dab_positive_threshold", 0.25))
        sharpness = float(self.config.get("dab_positive_sharpness", 20.0))
        power = float(self.config.get("dab_weighted_recon_power", 1.0))

        dab_target = dab_target.detach().clamp(0.0, 1.0)
        soft_positive = torch.sigmoid((dab_target - threshold) * sharpness)
        weight = (soft_positive * dab_target).clamp(0.0, 1.0)
        if power != 1.0:
            weight = weight.pow(power)
        return weight

    def _weighted_l1_loss(
        self,
        generated: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if weight.ndim == 3:
            weight = weight.unsqueeze(1)
        weight = weight.to(device=generated.device, dtype=generated.dtype)
        weighted_abs = (generated - target).abs() * weight
        denom = weight.sum().clamp(min=eps) * generated.shape[1]
        return weighted_abs.sum() / denom

    def train_epoch(self) -> dict[str, float]:
        self.model.train()
        totals = {
            "total": 0.0,
            "l1": 0.0,
            "ssim": 0.0,
            "edge": 0.0,
            "deep_edge": 0.0,
            "hematoxylin_edge": 0.0,
            "hematoxylin_ms_ssim": 0.0,
            "deep_hematoxylin_edge": 0.0,
            "pathology_feature": 0.0,
            "lpips": 0.0,
            "dab": 0.0,
            "dab_positive_intensity": 0.0,
            "dab_positive": 0.0,
            "dab_area": 0.0,
            "dab_false_positive": 0.0,
            "dab_block": 0.0,
            "dab_continuous_block": 0.0,
            "dab_focal_tversky": 0.0,
            "dab_presence": 0.0,
            "dab_presence_negative": 0.0,
            "dab_negative_patch": 0.0,
            "dab_aux": 0.0,
            "dab_aux_positive": 0.0,
            "dab_aux_area": 0.0,
            "dab_aux_false_positive": 0.0,
            "dab_aux_block": 0.0,
            "dab_aux_continuous_block": 0.0,
            "dab_aux_focal_tversky": 0.0,
            "dab_aux_focal_bce": 0.0,
            "dab_aux_negative_patch": 0.0,
            "dab_weighted_recon": 0.0,
        }
        num_steps = 0

        iterator = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs}",
            disable=not self.accelerator.is_main_process,
        )

        for step, batch in enumerate(iterator):
            he = batch["HE"].to(self.device, non_blocking=True)
            target = batch["IHC"].to(self.device, non_blocking=True)

            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    model_output = self.model(he, return_aux=True)
                    generated, aux_outputs = self._split_model_output(model_output)
                    losses = self._compute_losses(generated, target, he, aux_outputs)

                self.accelerator.backward(losses["total"])
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                if self.accelerator.sync_gradients:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

            for key in totals:
                gathered = self.accelerator.gather_for_metrics(losses[key].detach().reshape(1))
                totals[key] += float(gathered.mean().item())
            num_steps += 1

            if self.accelerator.is_main_process:
                iterator.set_postfix(loss=losses["total"].detach().item())
                if self.wandb_run is not None and step % int(self.config.get("log_steps", 50)) == 0:
                    log_values = {
                        "train/total": losses["total"].detach().item(),
                        "train/l1": losses["l1"].detach().item(),
                        "train/ssim": losses["ssim"].detach().item(),
                        "train/edge": losses["edge"].detach().item(),
                        "train/deep_edge": losses["deep_edge"].detach().item(),
                        "train/hematoxylin_edge": losses["hematoxylin_edge"].detach().item(),
                        "train/hematoxylin_ms_ssim": losses["hematoxylin_ms_ssim"].detach().item(),
                        "train/deep_hematoxylin_edge": losses["deep_hematoxylin_edge"].detach().item(),
                        "train/pathology_feature": losses["pathology_feature"].detach().item(),
                        "train/lpips": losses["lpips"].detach().item(),
                        "train/dab": losses["dab"].detach().item(),
                        "train/dab_positive_intensity": losses["dab_positive_intensity"].detach().item(),
                        "train/dab_positive": losses["dab_positive"].detach().item(),
                        "train/dab_area": losses["dab_area"].detach().item(),
                        "train/dab_false_positive": losses["dab_false_positive"].detach().item(),
                        "train/dab_block": losses["dab_block"].detach().item(),
                        "train/dab_continuous_block": losses["dab_continuous_block"].detach().item(),
                        "train/dab_focal_tversky": losses["dab_focal_tversky"].detach().item(),
                        "train/dab_presence": losses["dab_presence"].detach().item(),
                        "train/dab_presence_negative": losses["dab_presence_negative"].detach().item(),
                        "train/dab_negative_patch": losses["dab_negative_patch"].detach().item(),
                        "train/dab_aux": losses["dab_aux"].detach().item(),
                        "train/dab_aux_positive": losses["dab_aux_positive"].detach().item(),
                        "train/dab_aux_area": losses["dab_aux_area"].detach().item(),
                        "train/dab_aux_false_positive": losses["dab_aux_false_positive"].detach().item(),
                        "train/dab_aux_block": losses["dab_aux_block"].detach().item(),
                        "train/dab_aux_continuous_block": losses["dab_aux_continuous_block"].detach().item(),
                        "train/dab_aux_focal_tversky": losses["dab_aux_focal_tversky"].detach().item(),
                        "train/dab_aux_focal_bce": losses["dab_aux_focal_bce"].detach().item(),
                        "train/dab_aux_negative_patch": losses["dab_aux_negative_patch"].detach().item(),
                        "train/dab_weighted_recon": losses["dab_weighted_recon"].detach().item(),
                        "epoch": self.current_epoch,
                    }
                    log_values.update(self._learning_rate_logs())
                    log_values.update(self._context_diagnostic_logs(aux_outputs, "train"))
                    self.wandb_run.log(log_values)

        return {key: value / max(1, num_steps) for key, value in totals.items()}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {
                "total": float("inf"),
                "l1": float("inf"),
                "ssim": float("inf"),
                "edge": float("inf"),
                "deep_edge": float("inf"),
                "hematoxylin_edge": float("inf"),
                "hematoxylin_ms_ssim": float("inf"),
                "deep_hematoxylin_edge": float("inf"),
                "pathology_feature": float("inf"),
                "lpips": float("inf"),
                "dab": float("inf"),
                "dab_positive_intensity": float("inf"),
                "dab_positive": float("inf"),
                "dab_area": float("inf"),
                "dab_false_positive": float("inf"),
                "dab_block": float("inf"),
                "dab_continuous_block": float("inf"),
                "dab_focal_tversky": float("inf"),
                "dab_presence": float("inf"),
                "dab_presence_negative": float("inf"),
                "dab_negative_patch": float("inf"),
                "dab_aux": float("inf"),
                "dab_aux_positive": float("inf"),
                "dab_aux_area": float("inf"),
                "dab_aux_false_positive": float("inf"),
                "dab_aux_block": float("inf"),
                "dab_aux_continuous_block": float("inf"),
                "dab_aux_focal_tversky": float("inf"),
                "dab_aux_focal_bce": float("inf"),
                "dab_aux_negative_patch": float("inf"),
                "dab_weighted_recon": float("inf"),
            }

        self.model.eval()
        totals = {
            "total": 0.0,
            "l1": 0.0,
            "ssim": 0.0,
            "edge": 0.0,
            "deep_edge": 0.0,
            "hematoxylin_edge": 0.0,
            "hematoxylin_ms_ssim": 0.0,
            "deep_hematoxylin_edge": 0.0,
            "pathology_feature": 0.0,
            "lpips": 0.0,
            "dab": 0.0,
            "dab_positive_intensity": 0.0,
            "dab_positive": 0.0,
            "dab_area": 0.0,
            "dab_false_positive": 0.0,
            "dab_block": 0.0,
            "dab_continuous_block": 0.0,
            "dab_focal_tversky": 0.0,
            "dab_presence": 0.0,
            "dab_presence_negative": 0.0,
            "dab_negative_patch": 0.0,
            "dab_aux": 0.0,
            "dab_aux_positive": 0.0,
            "dab_aux_area": 0.0,
            "dab_aux_false_positive": 0.0,
            "dab_aux_block": 0.0,
            "dab_aux_continuous_block": 0.0,
            "dab_aux_focal_tversky": 0.0,
            "dab_aux_focal_bce": 0.0,
            "dab_aux_negative_patch": 0.0,
            "dab_weighted_recon": 0.0,
        }
        num_steps = 0
        image_log_candidates = None
        context_diagnostic_totals: dict[str, float] = {}
        context_diagnostic_steps = 0

        for step, batch in enumerate(self.val_loader):
            he = batch["HE"].to(self.device, non_blocking=True)
            target = batch["IHC"].to(self.device, non_blocking=True)
            with self.accelerator.autocast():
                model_output = self.model(he, return_aux=True)
                generated, aux_outputs = self._split_model_output(model_output)
                losses = self._compute_losses(generated, target, he, aux_outputs)

            for key in totals:
                gathered = self.accelerator.gather_for_metrics(losses[key].detach().reshape(1))
                totals[key] += float(gathered.mean().item())
            num_steps += 1

            diagnostic_logs = self._context_diagnostic_logs(aux_outputs, "val")
            if diagnostic_logs:
                for key, value in diagnostic_logs.items():
                    context_diagnostic_totals[key] = context_diagnostic_totals.get(key, 0.0) + value
                context_diagnostic_steps += 1

            if self.accelerator.is_main_process:
                image_log_candidates = self._update_image_log_candidates(
                    image_log_candidates,
                    he,
                    target,
                    generated,
                    aux_outputs.get("dab"),
                )

        metrics = {key: value / max(1, num_steps) for key, value in totals.items()}
        if self.accelerator.is_main_process and self.wandb_run is not None:
            self._log_images(image_log_candidates)
            log_values = {
                "val/total": metrics["total"],
                "val/l1": metrics["l1"],
                "val/ssim": metrics["ssim"],
                "val/edge": metrics["edge"],
                "val/deep_edge": metrics["deep_edge"],
                "val/hematoxylin_edge": metrics["hematoxylin_edge"],
                "val/hematoxylin_ms_ssim": metrics["hematoxylin_ms_ssim"],
                "val/deep_hematoxylin_edge": metrics["deep_hematoxylin_edge"],
                "val/pathology_feature": metrics["pathology_feature"],
                "val/lpips": metrics["lpips"],
                "val/dab": metrics["dab"],
                "val/dab_positive_intensity": metrics["dab_positive_intensity"],
                "val/dab_positive": metrics["dab_positive"],
                "val/dab_area": metrics["dab_area"],
                "val/dab_false_positive": metrics["dab_false_positive"],
                "val/dab_block": metrics["dab_block"],
                "val/dab_continuous_block": metrics["dab_continuous_block"],
                "val/dab_focal_tversky": metrics["dab_focal_tversky"],
                "val/dab_presence": metrics["dab_presence"],
                "val/dab_presence_negative": metrics["dab_presence_negative"],
                "val/dab_negative_patch": metrics["dab_negative_patch"],
                "val/dab_aux": metrics["dab_aux"],
                "val/dab_aux_positive": metrics["dab_aux_positive"],
                "val/dab_aux_area": metrics["dab_aux_area"],
                "val/dab_aux_false_positive": metrics["dab_aux_false_positive"],
                "val/dab_aux_block": metrics["dab_aux_block"],
                "val/dab_aux_continuous_block": metrics["dab_aux_continuous_block"],
                "val/dab_aux_focal_tversky": metrics["dab_aux_focal_tversky"],
                "val/dab_aux_focal_bce": metrics["dab_aux_focal_bce"],
                "val/dab_aux_negative_patch": metrics["dab_aux_negative_patch"],
                "val/dab_weighted_recon": metrics["dab_weighted_recon"],
                "epoch": self.current_epoch,
            }
            if context_diagnostic_steps > 0:
                log_values.update({
                    key: value / context_diagnostic_steps
                    for key, value in context_diagnostic_totals.items()
                })
            self.wandb_run.log(log_values)
        return metrics

    def _split_model_output(
        self,
        output: torch.Tensor | dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if isinstance(output, dict):
            generated = output.get("rgb")
            if generated is None:
                raise ValueError("SwinStainNet auxiliary output must include an 'rgb' tensor.")
            aux_outputs = {key: value for key, value in output.items() if key != "rgb"}
            return generated, aux_outputs
        return output, {}

    def _to_wandb_image(self, tensor, activation: str = "tanh"):
        # Kept small and explicit to avoid accidental tensor range surprises.
        tensor = tensor.detach().float().cpu()
        if activation == "sigmoid":
            tensor = tensor.clamp(0.0, 1.0)
        else:
            tensor = (tensor.clamp(-1.0, 1.0) + 1.0) / 2.0
        return tensor.clamp(0.0, 1.0).permute(1, 2, 0).numpy()

    def _update_image_log_candidates(self, candidates, he, target, generated, dab_aux=None):
        if candidates is None:
            candidates = {"high": None, "medium": None, "low": None}

        target_rgb01 = self._loss_range_to_rgb01(target.clamp(-1.0, 1.0))
        dab_scores = self._normalize_dab_for_positive_loss(
            self.dab_extractor.extract_dab_intensity(target_rgb01.float(), normalize="none")
        ).mean(dim=(-1, -2))
        medium_target = float(self.config.get("wandb_medium_dab_target", 0.15))

        for idx in range(generated.size(0)):
            score = float(dab_scores[idx].detach().item())
            candidate = {
                "score": score,
                "he": he[idx].detach().cpu(),
                "target": target[idx].detach().cpu(),
                "generated": generated[idx].detach().cpu(),
                "dab_aux": (
                    dab_aux[idx].detach().cpu()
                    if dab_aux is not None
                    else None
                ),
            }

            if candidates["high"] is None or score > candidates["high"]["score"]:
                candidates["high"] = candidate
            if candidates["low"] is None or score < candidates["low"]["score"]:
                candidates["low"] = candidate
            if (
                candidates["medium"] is None
                or abs(score - medium_target) < abs(candidates["medium"]["score"] - medium_target)
            ):
                candidates["medium"] = candidate

        return candidates

    def _log_images(self, candidates) -> None:
        if self.wandb_run is None:
            return
        images = []
        generated_activation = str(self.config.get("output_activation", "tanh")).lower()
        if not candidates:
            return

        for key, dab_label in (("high", "high DAB"), ("medium", "medium DAB"), ("low", "low DAB")):
            candidate = candidates.get(key)
            if candidate is None:
                continue
            score = candidate["score"]
            images.append(
                wandb.Image(
                    self._to_wandb_image(candidate["he"]),
                    caption=f"Input H&E ({dab_label}, score={score:.4f})",
                )
            )
            images.append(
                wandb.Image(
                    self._to_wandb_image(candidate["generated"], activation=generated_activation),
                    caption=f"Generated IHC ({dab_label}, score={score:.4f})",
                )
            )
            images.append(
                wandb.Image(
                    self._to_wandb_image(candidate["target"]),
                    caption=f"Ground Truth IHC ({dab_label}, score={score:.4f})",
                )
            )
            if candidate.get("dab_aux") is not None:
                images.append(
                    wandb.Image(
                        self._to_wandb_image(candidate["dab_aux"], activation="sigmoid"),
                        caption=f"Auxiliary DAB probability ({dab_label}, score={score:.4f})",
                    )
                )
        if images:
            self.wandb_run.log({"val/images": images, "epoch": self.current_epoch})

    def save_checkpoint(self, is_best: bool = False) -> None:
        latest_path = os.path.join(self.checkpoint_dir, "latest_checkpoint")
        self.accelerator.save_state(latest_path)
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            torch.save(
                {
                    "epoch": self.current_epoch + 1,
                    "best_val_loss": self.best_val_loss,
                    "scheduler_state": self.scheduler.state_dict(),
                },
                os.path.join(latest_path, "custom_state.pt"),
            )
            if is_best:
                best_path = os.path.join(self.checkpoint_dir, "best_checkpoint")
                if os.path.exists(best_path):
                    shutil.rmtree(best_path)
                shutil.copytree(latest_path, best_path)
        self.accelerator.wait_for_everyone()

    def train(self) -> None:
        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch()

            should_validate = (epoch + 1) % self.val_every == 0
            val_metrics = self.validate() if should_validate else {"total": self.best_val_loss}
            val_loss = val_metrics["total"]

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            should_save = (epoch + 1) % self.save_every == 0 or is_best or (epoch + 1) == self.num_epochs
            if should_save:
                self.save_checkpoint(is_best=is_best)

            self.accelerator.print(
                f"Epoch {epoch + 1} complete | "
                f"train={train_metrics['total']:.4f} | "
                f"val={val_loss:.4f} | best={self.best_val_loss:.4f}"
            )
