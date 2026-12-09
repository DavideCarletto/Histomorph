"""
HistDiSTTrainer
===============
Trainer for HistDiST with:
- v-prediction loss + Min-SNR weighting
- Joint Training: Task 1 H&E gen + Task 2 H&E→IHC translation (bias_he_ihc)
- EMA, gradient clipping, checkpointing, W&B logging
"""

import os
import gc
import math
import random
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from diffusers.optimization import get_cosine_schedule_with_warmup
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from diffusers.training_utils import EMAModel, compute_snr
from tqdm.auto import tqdm
import wandb

from src.models.histdist.pipeline import HistDiSTPipeline


class HistDiSTTrainer:
    def __init__(
        self,
        pipeline: HistDiSTPipeline,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader = None,
        num_epochs: int = 500,
        lr: float = 2e-4,
        weight_decay: float = 1e-2,
        checkpoint_dir: str = "checkpoints",
        save_every: int = 50,
        val_every_n_epochs: int = 5,
        precision: str = "bfloat16",
        resume_from_checkpoint: str = None,
        # When fine-tuning from a phase-1 checkpoint with a new LR / new schedule,
        # set reset_scheduler=True to ignore the saved scheduler state and build
        # a fresh cosine schedule starting from the current lr/warmup_steps.
        # The epoch counter (start_epoch) is still loaded from the checkpoint.
        reset_scheduler: bool = False,
        wandb_run=None,
        sample_log_every_n_epochs: int = 25,
        # Scheduler
        warmup_steps: int = 250,
        eta_min: float = 1e-6,
        # EMA
        ema_decay: float = 0.9999,
        # Min-SNR weighting (paper: gamma=5)
        snr_gamma: float = 5.0,
        # Joint Training bias (paper: 0.5 → 50% IHC translation, 50% H&E gen)
        bias_he_ihc: float = 0.5,
        # Loss coefficients: total = lambda_mse * MSE + lambda_mae * MAE
        # Default: pure MSE (lambda_mae=0 → no MAE term)
        lambda_mse: float = 1.0,
        lambda_mae: float = 0.0,
        # Stained translation weight: during Task 2, stained samples (label=1)
        # have their per-sample loss multiplied by this factor.
        # 1.0 = disabled (uniform weighting). Increase to push the model to
        # disambiguate stained from unstained (e.g. 2.0 or 3.0).
        stained_translation_weight: float = 1.0,
        # GPU cleanup
        cuda_gc_every: int = 100,
        label_names: list = None,
    ):
        self.pipeline = pipeline
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.num_epochs = num_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.checkpoint_dir = checkpoint_dir
        self.save_every = save_every
        self.val_every_n_epochs = val_every_n_epochs
        self.precision = precision
        self.resume_from_checkpoint = resume_from_checkpoint
        self.reset_scheduler = reset_scheduler

        self.wandb_run = wandb_run
        self.sample_log_every_n_epochs = sample_log_every_n_epochs
        self.warmup_steps = warmup_steps
        self.eta_min = eta_min
        self.ema_decay = ema_decay
        self.snr_gamma = snr_gamma
        self.bias_he_ihc = bias_he_ihc
        self.lambda_mse = lambda_mse
        self.lambda_mae = lambda_mae
        self.stained_translation_weight = stained_translation_weight
        self.cuda_gc_every = cuda_gc_every
        self.label_names = label_names or ["unstained", "stained"]

        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self._global_step = 0
        # Fixed balanced val batch: 2 stained + 2 unstained, built once and reused every epoch
        self._fixed_batch = None

        # Precision
        accel_mixed_precision = "no"
        self.pt_dtype = torch.float32
        if precision == "bfloat16":
            accel_mixed_precision = "bf16"
            self.pt_dtype = torch.bfloat16
        elif precision in ("float16", "fp16"):
            accel_mixed_precision = "fp16"
            self.pt_dtype = torch.float16

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        self.accelerator = Accelerator(
            mixed_precision=accel_mixed_precision,
            kwargs_handlers=[ddp_kwargs],
            rng_types=[]
        )
        self.device = self.accelerator.device
        self.accelerator.print(
            f"🚀 HistDiST Training | Device: {self.device} | Precision: {precision}"
        )
        self._setup()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.pipeline.to(self.device)
        if self.pt_dtype in (torch.float16, torch.bfloat16):
            self.pipeline.vae.to(self.pt_dtype)
            if self.pipeline._phikon_loaded:
                self.pipeline.phikon.to(self.pt_dtype)

        # Pre-compute CLIP null embedding once — reused every Task 1 (HE generation) step.
        # Shape: [1, 77, 768]. Expanded to batch size on the fly via .expand().
        with torch.no_grad():
            self._clip_null_embed = self.pipeline.get_clip_text_embeddings(
                [""], device=self.device
            ).to(dtype=self.pt_dtype)  # [1, 77, 768]
        self.accelerator.print("✅ CLIP null embedding pre-computed for Task 1 (HE generation).")

        # Optimizer — only the UNet is trainable
        self.optimizer = torch.optim.AdamW(
            self.pipeline.unet.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            eps=1e-5,  # Increased epsilon to prevent Adam variance starvation
        )

        # Accelerator prepare model, optimizer, and dataloaders FIRST
        # This gives us the exact sharded dataloader length.
        (
            self.pipeline.unet,
            self.optimizer,
            self.train_dataloader,
        ) = self.accelerator.prepare(
            self.pipeline.unet,
            self.optimizer,
            self.train_dataloader,
        )
        if self.val_dataloader is not None:
            self.val_dataloader = self.accelerator.prepare(self.val_dataloader)

        # LR Scheduler: exact cosine decay with linear warmup & eta_min support.
        grad_accum = self.accelerator.gradient_accumulation_steps
        num_proc = self.accelerator.num_processes
        
        # Calculate EXACT steps per epoch based on the prepared dataloader
        local_batches_per_epoch = len(self.train_dataloader)
        steps_per_epoch = math.ceil(local_batches_per_epoch / grad_accum)
        
        total_optimizer_steps = self.num_epochs * steps_per_epoch
        # Cap warmup at 3 epochs of actual optimizer steps.
        actual_warmup = min(self.warmup_steps, 3 * steps_per_epoch)

        # Custom LambdaLR to clamp the progress (prevents LR from bouncing back up
        # if current_step slightly exceeds total_optimizer_steps) and support eta_min.
        def lr_lambda(current_step):
            if current_step < actual_warmup:
                return float(current_step) / float(max(1, actual_warmup))
            progress = float(current_step - actual_warmup) / float(max(1, total_optimizer_steps - actual_warmup))
            progress = min(1.0, max(0.0, progress)) # Clamp to prevent bouncing
            
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            min_lr_ratio = self.eta_min / self.lr if self.lr > 0 else 0.0
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        
        self.accelerator.print(
            f"📐 Scheduler: warmup={actual_warmup} optimizer steps (capped at 2 epoch={steps_per_epoch}), "
            f"total={total_optimizer_steps} optimizer steps "
            f"({num_proc} GPUs × grad_accum={grad_accum}, "
            f"local_batches/epoch={local_batches_per_epoch})"
        )

        # EMA
        self.ema_model = EMAModel(self.pipeline.unet.parameters(), decay=self.ema_decay)
        self.ema_model.to(self.device)

        # Gradient Checkpointing for larger batch sizes (e.g. 32)
        if hasattr(self.pipeline.unet, "enable_gradient_checkpointing"):
            self.pipeline.unet.enable_gradient_checkpointing()
            self.accelerator.print("🔒 Gradient Checkpointing enabled on UNet.")

        # Do NOT prepare the scheduler. We will step it manually on sync_gradients
        # to avoid any AcceleratedScheduler wrapper bugs.

        # Resume from checkpoint
        if self.resume_from_checkpoint and os.path.exists(self.resume_from_checkpoint):
            self.accelerator.print(f"🔄 Resuming from: {self.resume_from_checkpoint}")
            self.accelerator.load_state(self.resume_from_checkpoint)
            custom_path = os.path.join(self.resume_from_checkpoint, "custom_state.pt")
            if os.path.exists(custom_path):
                state = torch.load(custom_path, map_location=self.device, weights_only=False)
                self.start_epoch = state.get("epoch", 0)
                self.best_val_loss = state.get("best_val_loss", float("inf"))
                self.best_epoch = state.get("best_epoch", 0)
                self._global_step = state.get("global_step", 0)
                if self.reset_scheduler:
                    # Fine-tuning mode: ignore the saved schedule so a fresh
                    # cosine decay runs from lr → eta_min over the remaining epochs.
                    self.accelerator.print(
                        "⚠️  reset_scheduler=True: ignoring saved LR schedule. "
                        f"Fresh schedule: lr={self.lr:.2e} → eta_min={self.eta_min:.2e} "
                        f"over {self.num_epochs - self.start_epoch} remaining epochs."
                    )
                else:
                    if "scheduler_state" in state:
                        try:
                            self.scheduler.load_state_dict(state["scheduler_state"])
                        except Exception as e:
                            print(f"⚠️ Could not load legacy scheduler state: {e}")
                if "ema_state" in state:
                    self.ema_model.load_state_dict(state["ema_state"])
                    self.ema_model.to(self.device)
            self.accelerator.print(f"✅ Resumed at epoch {self.start_epoch}")


        if self.accelerator.is_local_main_process and self.wandb_run is not None:
            self.wandb_run.watch(self.pipeline.unet, log="gradients", log_freq=200)

    # ------------------------------------------------------------------
    # Loss: v-prediction + Min-SNR weighting
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        pred_v: torch.Tensor,
        target_v: torch.Tensor,
        timesteps: torch.Tensor,
        do_translation: bool = False,
        labels: torch.Tensor = None,
    ) -> dict:
        """
        V-prediction loss with Min-SNR weighting (paper §3.2).
        SNR = ᾱ_t / (1 - ᾱ_t); with zero-SNR, SNR=0 at final timestep T.
        For v_prediction, the weight is: min_snr / (snr + 1).

        total = lambda_mse * MSE_weighted + lambda_mae * MAE_weighted

        When do_translation=True and labels are provided, stained samples
        (label=1) get their per-sample weight multiplied by
        stained_translation_weight. This pushes the model to pay more
        attention to correctly rendering DAB-positive regions.
        """
        snr = compute_snr(self.pipeline.scheduler, timesteps)
        # Min-SNR weighting: min(SNR, gamma) / (SNR + 1)
        snr_weights = torch.stack(
            [snr, self.snr_gamma * torch.ones_like(snr)], dim=1
        ).min(dim=1)[0]
        snr_weights = snr_weights / (snr + 1)  # shape: (B,)

        # --- Stained translation weighting ---
        # Only active during Task 2 (translation) and when labels are available.
        stained_frac = None
        if (
            do_translation
            and labels is not None
            and self.stained_translation_weight != 1.0
        ):
            labels_f = labels.to(dtype=snr_weights.dtype, device=snr_weights.device)
            # label=1 → stained_translation_weight, label=0 → 1.0
            sample_multiplier = 1.0 + (self.stained_translation_weight - 1.0) * labels_f
            snr_weights = snr_weights * sample_multiplier
            stained_frac = labels_f.mean().item()  # fraction of stained in this batch

        spatial_dims = list(range(1, pred_v.ndim))
        p = pred_v.float()
        t = target_v.float()

        # --- MSE term ---
        mse_per_sample = (p - t).pow(2).mean(dim=spatial_dims)  # (B,)
        mse_weighted = (mse_per_sample * snr_weights).mean()

        # --- MAE term (only computed when needed) ---
        if self.lambda_mae > 0.0:
            mae_per_sample = (p - t).abs().mean(dim=spatial_dims)  # (B,)
            mae_weighted = (mae_per_sample * snr_weights).mean()
        else:
            mae_weighted = mse_weighted.new_zeros(())

        total_loss = self.lambda_mse * mse_weighted + self.lambda_mae * mae_weighted

        return {
            "total_loss": total_loss,
            "mse_loss": mse_per_sample.mean(),
            "mae_loss": mae_per_sample.mean() if self.lambda_mae > 0.0 else mse_weighted.new_zeros(()),
            "stained_frac": stained_frac,  # None when not applicable
        }

    # ------------------------------------------------------------------
    # Diffusion forward (shared train/val)
    # ------------------------------------------------------------------

    def _diffusion_forward(self, img_he, img_ihc, phikon_embeds, labels=None):
        """
        Runs the joint training step:
          - With prob bias_he_ihc: Task 2 (H&E→IHC translation, conditioned)
          - Otherwise: Task 1 (H&E unconditional generation)

        labels: (B,) int tensor — 0=unstained, 1=stained. Used for
                stained_translation_weight. Pass None to disable weighting.

        Returns: (loss_dict, do_translation)
        """
        B = img_he.size(0)
        vae_dtype = self.pipeline.vae.dtype

        do_translation = random.random() < self.bias_he_ihc

        with torch.no_grad():
            if do_translation:
                # Task 2: H&E → IHC
                latent_clean = self.pipeline.vae.encode(
                    img_ihc.to(vae_dtype)
                ).latent_dist.sample() * self.pipeline.vae_scale_factor
            else:
                # Task 1: H&E unconditional generation
                latent_clean = self.pipeline.vae.encode(
                    img_he.to(vae_dtype)
                ).latent_dist.sample() * self.pipeline.vae_scale_factor

        # Sample timesteps uniformly
        timesteps = torch.randint(
            0,
            self.pipeline.scheduler.config.num_train_timesteps,
            (B,),
            device=self.device,
        ).long()

        noise = torch.randn_like(latent_clean)
        noisy_latent = self.pipeline.scheduler.add_noise(latent_clean, noise, timesteps)

        # Target v_t = sqrt(ᾱ) * ε - sqrt(1-ᾱ) * x0
        target_v = self.pipeline.get_v_target(latent_clean, noise, timesteps)

        # Resolve on-the-fly morphological embeds if not provided
        if phikon_embeds is None:
            phikon_embeds = self.pipeline.get_morphological_conditioning(img_he)

        with self.accelerator.autocast():
            if do_translation:
                pred_v = self.pipeline.forward(
                    img_he, noisy_latent, timesteps, phikon_embeds
                )
            else:
                # Task 1: H&E generation — null CLIP text conditioning.
                # MUST NOT use phikon_embeds here: the model would otherwise see
                # the same phikon(HE) for both HE-gen (target=HE latent) and
                # HE→IHC translation (target=IHC latent), causing it to collapse
                # onto a violet average (the shared "midpoint" of the two targets).
                c_spatial_zeros = torch.zeros(
                    B, 4, noisy_latent.shape[2], noisy_latent.shape[3],
                    device=self.device, dtype=self.pt_dtype
                )
                # Reuse pre-computed null embedding — no text encoder forward needed.
                clip_null = self._clip_null_embed.expand(B, -1, -1)
                unet_input = torch.cat([noisy_latent, c_spatial_zeros], dim=1)
                pred_v = self.pipeline.unet(
                    unet_input, timesteps, encoder_hidden_states=clip_null
                ).sample

            loss = self._compute_loss(pred_v, target_v, timesteps,
                                      do_translation=do_translation, labels=labels)

        return loss, do_translation

    # ------------------------------------------------------------------
    # Train epoch
    # ------------------------------------------------------------------

    def train_epoch(self, epoch: int) -> float:
        self.pipeline.unet.train()
        epoch_loss = 0.0

        pbar = (
            tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            if self.accelerator.is_local_main_process
            else self.train_dataloader
        )

        for batch_idx, batch in enumerate(pbar):
            img_he = batch["HE"].to(self.device)
            img_ihc = batch["IHC"].to(self.device)

            phikon_embeds = batch.get("phikon_embeds")
            if phikon_embeds is not None:
                phikon_embeds = phikon_embeds.to(device=self.device, dtype=self.pt_dtype)

            # Labels (0=unstained, 1=stained) — used for stained_translation_weight.
            # Kept on CPU-friendly long; _compute_loss will move it to device as needed.
            labels = batch.get("label")
            if labels is not None:
                labels = labels.to(self.device)

            with self.accelerator.accumulate(self.pipeline.unet):
                loss, do_translation = self._diffusion_forward(
                    img_he, img_ihc, phikon_embeds, labels=labels
                )
                self.accelerator.backward(loss["total_loss"])

                grad_norm = None
                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.pipeline.unet.parameters(), max_norm=1.0
                    )

                self.optimizer.step()
                # AcceleratedOptimizer.zero_grad() is gated on sync_gradients internally
                self.optimizer.zero_grad()

            # OUTSIDE the accumulate context, strictly on sync_gradients:
            if self.accelerator.sync_gradients:
                self.scheduler.step()
                self.ema_model.step(self.pipeline.unet.parameters())
                self._global_step += 1

            if torch.cuda.is_available() and self.cuda_gc_every > 0 and (self._global_step % self.cuda_gc_every == 0):
                gc.collect()
                torch.cuda.empty_cache()

            epoch_loss += loss["total_loss"].item()

            if self.accelerator.is_local_main_process:
                lr_now = self.scheduler.get_last_lr()[0]
                pbar.set_postfix({
                    "loss": f"{loss['total_loss'].item():.4f}",
                    "task": "IHC" if do_translation else "H&E",
                    "lr": f"{lr_now:.2e}",
                })
                if self.wandb_run is not None:
                    log_data = {
                        "train/step_loss": loss["total_loss"].item(),
                        "train/mse_loss": loss["mse_loss"].item(),
                        "train/learning_rate": lr_now,
                        "train/task_translation": float(do_translation),
                        "epoch": epoch,
                        "global_step": self._global_step,
                    }
                    if self.lambda_mae > 0.0:
                        log_data["train/mae_loss"] = loss["mae_loss"].item()
                    if grad_norm is not None:
                        log_data["train/grad_norm"] = grad_norm.item()
                    # Log stained fraction when weighting is active (do_translation + labels)
                    if loss.get("stained_frac") is not None:
                        log_data["train/stained_frac_in_batch"] = loss["stained_frac"]
                    self.wandb_run.log(log_data)

        # Synchronize all ranks before exiting train_epoch.
        # Without this, Rank 0 may still be inside wandb.log() while the other
        # ranks have already entered the next epoch's dataloader __iter__, which
        # immediately blocks on synchronize_rng_states (NCCL broadcast). If
        # Rank 0 is delayed long enough, the NCCL watchdog fires and kills the
        # job.
        self.accelerator.wait_for_everyone()
        avg = epoch_loss / len(self.train_dataloader)
        avg_t = torch.tensor(avg, device=self.device)
        return self.accelerator.reduce(avg_t, reduction="mean").item()

    # ------------------------------------------------------------------
    # Validate epoch
    # ------------------------------------------------------------------

    def validate_epoch(self, epoch: int) -> float:
        # Unwrap once and keep a stable reference — never overwrite this variable.
        _unet_unwrapped = self.accelerator.unwrap_model(self.pipeline.unet)
        self.ema_model.store(_unet_unwrapped.parameters())
        self.ema_model.copy_to(_unet_unwrapped.parameters())
        self.pipeline.unet.eval()

        # Build fixed balanced batch once — ALL ranks participate (DDP-safe).
        if self._fixed_batch is None:
            self._build_fixed_batch()

        val_loss = 0.0

        # True on ALL ranks when it's a logging epoch — no is_local_main_process guard.
        # This ensures every rank does the same inference work at the same time,
        # keeping them in lockstep and preventing NCCL watchdog timeouts.
        should_run_inference = (epoch + 1) % self.sample_log_every_n_epochs == 0

        # Seed random_idx with epoch so all ranks pick the same val batch.
        n_val = len(self.val_dataloader)
        random_idx = random.Random(epoch).randint(0, max(0, n_val - 1))
        random_logged = False

        pbar = (
            tqdm(self.val_dataloader, desc=f"Val {epoch+1}")
            if self.accelerator.is_local_main_process
            else self.val_dataloader
        )

        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                img_he = batch["HE"].to(self.device)
                img_ihc = batch["IHC"].to(self.device)
                phikon_embeds = batch.get("phikon_embeds")
                if phikon_embeds is not None:
                    phikon_embeds = phikon_embeds.to(device=self.device, dtype=self.pt_dtype)

                loss, _ = self._diffusion_forward(img_he, img_ihc, phikon_embeds)
                val_loss += loss["total_loss"].item()

                # ALL ranks generate at the same batch_idx (random_idx is epoch-seeded).
                # Only the main process logs — no NCCL asymmetry.
                if should_run_inference and not random_logged and batch_idx == random_idx:
                    with torch.no_grad(), self.accelerator.autocast():
                        orig = self.pipeline.unet
                        self.pipeline.unet = _unet_unwrapped
                        try:
                            gen = self.pipeline.generate(
                                img_he[:4],
                                num_steps_inversion=50,
                                num_steps_denoising=50,
                                phikon_embeds=phikon_embeds[:4] if phikon_embeds is not None else None,
                            )
                        finally:
                            self.pipeline.unet = orig
                    if self.accelerator.is_local_main_process and self.wandb_run is not None:
                        self._log_grid(img_he[:4], img_ihc[:4], gen, "val/samples_random", epoch)
                    random_logged = True

        # Fixed batch logging: ALL ranks compute, only main logs.
        # Called BEFORE ema_model.restore() so EMA weights are used for generation.
        if should_run_inference:
            self._log_fixed_batch(epoch, _unet_unwrapped)

        # Restore training weights and reset model state.
        self.ema_model.restore(_unet_unwrapped.parameters())
        self.pipeline.unet.train()
        torch.cuda.empty_cache()
        gc.collect()

        avg = val_loss / len(self.val_dataloader)
        avg_t = torch.tensor(avg, device=self.device)
        avg = self.accelerator.reduce(avg_t, reduction="mean").item()

        if self.accelerator.is_local_main_process and self.wandb_run is not None:
            self.wandb_run.log({"val/epoch_loss": avg, "epoch": epoch})

        return avg

    # ------------------------------------------------------------------
    # Image logging
    # ------------------------------------------------------------------

    def _log_grid(self, he, real_ihc, gen_ihc, key, epoch):
        if self.wandb_run is None:
            return
        n = min(4, he.shape[0])
        he_01 = ((he[:n].float().cpu() + 1.0) / 2.0).clamp(0, 1)
        real_01 = ((real_ihc[:n].float().cpu() + 1.0) / 2.0).clamp(0, 1)
        gen_01 = gen_ihc[:n].float().cpu().clamp(0, 1)
        imgs = []
        for i in range(n):
            imgs.extend([he_01[i], real_01[i], gen_01[i]])
        grid = torchvision.utils.make_grid(imgs, nrow=3, padding=2)
        self.wandb_run.log({
            key: [wandb.Image(grid, caption=f"H&E | Real IHC | Gen IHC — Ep {epoch+1}")],
            "global_step": self._global_step,
        })

    def _build_fixed_batch(self):
        """
        Scans the first N batches of val_dataloader to collect 2 stained + 2 unstained
        samples. ALL ranks participate and each builds its own fixed batch independently
        from its own shard of the val dataloader. This way every rank can run inference
        in lockstep when _log_fixed_batch is called, preventing NCCL desync.
        """
        stained, unstained = [], []
        max_scan = min(10, len(self.val_dataloader))

        for step, batch in enumerate(self.val_dataloader):
            if step >= max_scan:
                break
            labels = batch.get("label")
            if labels is None:
                continue
            n = labels.shape[0] if hasattr(labels, "shape") else len(labels)
            for i in range(n):
                is_s = bool(labels[i].item() if hasattr(labels[i], "item") else labels[i])
                sample = {
                    "HE": batch["HE"][i : i + 1].cpu(),
                    "IHC": batch["IHC"][i : i + 1].cpu(),
                }
                pe = batch.get("phikon_embeds")
                if pe is not None:
                    sample["phikon_embeds"] = pe[i : i + 1].cpu()
                if is_s and len(stained) < 2:
                    stained.append(sample)
                elif not is_s and len(unstained) < 2:
                    unstained.append(sample)
                if len(stained) >= 2 and len(unstained) >= 2:
                    break

        # All ranks sync after scanning.
        self.accelerator.wait_for_everyone()

        if stained or unstained:
            all_s = stained + unstained  # order: stained first, then unstained
            self._fixed_batch = {
                "HE": torch.cat([s["HE"] for s in all_s], dim=0),
                "IHC": torch.cat([s["IHC"] for s in all_s], dim=0),
                "n_stained": len(stained),
                "n_unstained": len(unstained),
            }
            pe_list = [s["phikon_embeds"] for s in all_s if "phikon_embeds" in s]
            if len(pe_list) == len(all_s):
                self._fixed_batch["phikon_embeds"] = torch.cat(pe_list, dim=0)

        if self.accelerator.is_local_main_process:
            self.accelerator.print(
                f"📌 Fixed val batch: {len(stained)} stained + {len(unstained)} unstained"
            )

    def _log_fixed_batch(self, epoch: int, unet_unwrapped):
        """
        Generates IHC predictions for the fixed balanced batch.
        ALL ranks run inference simultaneously (DDP-safe lockstep).
        Only the main process logs to W&B:
          - val/fixed_stained   (H&E | Real IHC | Gen IHC for stained patches)
          - val/fixed_unstained (H&E | Real IHC | Gen IHC for unstained patches)
          - val/denoising_process (intermediate denoising strip on the first sample)
        """
        if self._fixed_batch is None:
            return

        fb = self._fixed_batch
        img_he = fb["HE"].to(self.device)
        img_ihc = fb["IHC"].to(self.device)
        n_s = fb["n_stained"]
        n_u = fb["n_unstained"]

        phikon_embeds = None
        if "phikon_embeds" in fb:
            phikon_embeds = fb["phikon_embeds"].to(device=self.device, dtype=self.pt_dtype)

        # ALL ranks generate — identical GPU work in lockstep, no NCCL asymmetry.
        with torch.no_grad(), self.accelerator.autocast():
            orig = self.pipeline.unet
            self.pipeline.unet = unet_unwrapped
            try:
                gen = self.pipeline.generate(
                    img_he,
                    num_steps_inversion=20,
                    num_steps_denoising=20,
                    phikon_embeds=phikon_embeds,
                )
            finally:
                self.pipeline.unet = orig

        # Only main process logs grids.
        if self.accelerator.is_local_main_process and self.wandb_run is not None:
            for group, start, count in [("stained", 0, n_s), ("unstained", n_s, n_u)]:
                if count == 0:
                    continue
                self._log_grid(
                    img_he[start : start + count],
                    img_ihc[start : start + count],
                    gen[start : start + count],
                    f"val/fixed_{group}",
                    epoch,
                )

        # ALL ranks run denoising strip inference.
        with torch.no_grad(), self.accelerator.autocast():
            orig = self.pipeline.unet
            self.pipeline.unet = unet_unwrapped
            try:
                snapshots = self.pipeline.generate_intermediate(
                    img_he[:1],
                    num_steps_inversion=50,
                    num_steps_denoising=50,
                    phikon_embeds=phikon_embeds[:1] if phikon_embeds is not None else None,
                    save_every=10,
                )
            finally:
                self.pipeline.unet = orig

        # Only main process logs the denoising strip.
        if self.accelerator.is_local_main_process and self.wandb_run is not None:
            interm_imgs = [img[0].float().cpu() for _, img in snapshots]
            captions = [f"step {s}" for s, _ in snapshots]
            if interm_imgs:
                strip = torchvision.utils.make_grid(interm_imgs, nrow=len(interm_imgs), padding=2)
                ndarr = (
                    strip.mul(255).add_(0.5).clamp_(0, 255)
                    .permute(1, 2, 0).to("cpu", torch.uint8).numpy()
                )
                label = "stained" if n_s > 0 else "unstained"
                self.wandb_run.log({
                    "val/denoising_process": wandb.Image(
                        ndarr,
                        caption=f"Denoising ({label}) — Ep {epoch+1} | " + " → ".join(captions),
                    ),
                    "global_step": self._global_step,
                })

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, epoch: int, avg_loss: float, is_best: bool = False):
        self.accelerator.wait_for_everyone()

        # Always save "latest" so resuming is always possible.
        latest_folder = os.path.join(self.checkpoint_dir, "latest")
        self.accelerator.save_state(output_dir=latest_folder)
        if self.accelerator.is_local_main_process:
            self._save_custom_state(latest_folder, epoch, avg_loss)

        # Optionally save a named checkpoint (best or periodic).
        should_save_named = is_best or (
            self.save_every is not None
            and ((epoch + 1) % self.save_every == 0 or (epoch + 1) == self.num_epochs)
        )

        if should_save_named:
            folder = os.path.join(
                self.checkpoint_dir, "best" if is_best else f"epoch_{epoch+1}"
            )
            self.accelerator.save_state(output_dir=folder)
            if self.accelerator.is_local_main_process:
                self._save_custom_state(folder, epoch, avg_loss)
                label = "best" if is_best else f"epoch {epoch+1}"
                print(f"💾 Checkpoint saved ({label}): {folder}")

        self.accelerator.wait_for_everyone()

    def _save_custom_state(self, folder: str, epoch: int, avg_loss: float):
        def _clean_state_dict(sd):
            if isinstance(sd, dict):
                return {k: _clean_state_dict(v) for k, v in sd.items()}
            elif isinstance(sd, list):
                return [_clean_state_dict(v) for v in sd]
            elif isinstance(sd, torch.Tensor):
                return sd.detach().cpu()
            return sd

        state = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "ema_state": _clean_state_dict(self.ema_model.state_dict()),
            "global_step": self._global_step,
            "scheduler_state": self.scheduler.state_dict(),
        }
        if self.wandb_run is not None:
            state["wandb_run_id"] = self.wandb_run.id
        torch.save(state, os.path.join(folder, "custom_state.pt"))

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self):
        for epoch in range(self.start_epoch, self.num_epochs):
            avg_loss = self.train_epoch(epoch)

            if self.accelerator.is_local_main_process:
                print(f"Epoch {epoch+1}/{self.num_epochs} | Loss: {avg_loss:.4f}")
                if self.wandb_run is not None:
                    self.wandb_run.log({"train/epoch_loss": avg_loss, "epoch": epoch})

            # Validate before saving so the latest checkpoint includes val_loss
            # when validation is scheduled for this epoch.
            should_val = (
                self.val_dataloader is not None
                and (
                    (epoch + 1) % self.val_every_n_epochs == 0
                    or (epoch + 1) == self.num_epochs
                )
            )
            val_loss = None
            if should_val:
                val_loss = self.validate_epoch(epoch)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    if self.accelerator.is_local_main_process:
                        print(f"🌟 New best val loss: {self.best_val_loss:.4f} at epoch {epoch+1}")

            checkpoint_loss = val_loss if val_loss is not None else avg_loss
            is_best = val_loss is not None and val_loss == self.best_val_loss
            self.save_checkpoint(epoch, checkpoint_loss, is_best=is_best)

            gc.collect()
            torch.cuda.empty_cache()

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_local_main_process:
            print(f"🎉 Training done! Best val loss: {self.best_val_loss:.4f} at epoch {self.best_epoch+1}")
            if self.wandb_run is not None:
                self.wandb_run.finish()
