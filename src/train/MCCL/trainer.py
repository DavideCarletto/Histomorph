import os
import shutil
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from tqdm.auto import tqdm
import wandb

class MCCLTrainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizers,
        criterions,
        config,
        precision: str = "float32",
        resume_from_checkpoint: str = None,
        wandb_run=None,
    ):
        self.config = config
        self.precision = precision
        self.resume_from_checkpoint = resume_from_checkpoint
        self.wandb_run = wandb_run

        # Unpack the sub-networks from the raw model container
        # Keep a reference to the unwrapped top-level container for its custom methods
        self._raw_model = model
        self.raw_generator = model.generator
        self.raw_discriminator = model.discriminator
        self.raw_nce_mlps = model.nce_mlps
        self.foundation_encoder = model.foundation_encoder

        # Optimizers — stored before prepare()
        self.opt_G, self.opt_D = optimizers
        self._criterions_raw = criterions

        # State tracking
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.checkpoint_dir = config.get("checkpoint_dir", "weights")

        # Set up mixed precision and DDP rules
        accel_mp = "bf16" if precision == "bfloat16" else "no"
        self.pt_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(mixed_precision=accel_mp, kwargs_handlers=[ddp_kwargs])
        self.device = self.accelerator.device

        self.accelerator.print(f"Starting MCCL training on: {self.device} | Precision: {self.precision}")

        self._setup(train_loader, val_loader)

    def _setup(self, train_loader, val_loader):
        """Prepares sub-models individually so DDP registers distinct autograd paths."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.scheduler_G, self.scheduler_D = self._build_schedulers()

        # Move loss functions to local device
        self.crit_adv  = self._criterions_raw['adv'].to(self.device)
        self.crit_nce  = self._criterions_raw['nce'].to(self.device)
        self.crit_ssim = self._criterions_raw['ssim'].to(self.device)
        self.crit_ckd  = self._criterions_raw['ckd'].to(self.device)
        self.crit_mcc  = self._criterions_raw['mcc'].to(self.device)
        self.crit_dab  = self._criterions_raw.get('dab')
        if self.crit_dab is not None:
            self.crit_dab = self.crit_dab.to(self.device)

        # CRITICAL: Prepare components separately so they become standalone DDP units
        (
            self.generator,
            self.discriminator,
            self.nce_mlps,
            self.opt_G,
            self.opt_D,
            self.train_loader,
            self.scheduler_G,
            self.scheduler_D,
        ) = self.accelerator.prepare(
            self.raw_generator,
            self.raw_discriminator,
            self.raw_nce_mlps,
            self.opt_G,
            self.opt_D,
            train_loader,
            self.scheduler_G,
            self.scheduler_D,
        )

        self.val_loader = self.accelerator.prepare(val_loader) if val_loader is not None else None

        # Handle the frozen feature encoder placement
        self.foundation_encoder = self.foundation_encoder.to(self.device)
        if self.pt_dtype == torch.bfloat16:
            self.foundation_encoder.to(torch.bfloat16)

        # Restore from checkpoint if present
        if self.resume_from_checkpoint and os.path.exists(self.resume_from_checkpoint):
            self.accelerator.print(f"Resuming from checkpoint: {self.resume_from_checkpoint}")
            self.accelerator.load_state(self.resume_from_checkpoint)
            custom_path = os.path.join(self.resume_from_checkpoint, "custom_state.pt")
            if os.path.exists(custom_path):
                custom = torch.load(custom_path, map_location=self.device, weights_only=False)
                self.current_epoch = custom.get("next_epoch", custom.get("epoch", 0))
                self.best_val_loss = custom.get("best_val_loss", float("inf"))
            self.accelerator.print(f"Restored at epoch {self.current_epoch}")

    def _encode(self, x):
        """Resize to GigaPath's expected 224x224, then run the frozen foundation encoder."""
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        target_dtype = next(self.foundation_encoder.parameters()).dtype
        x = x.to(dtype=target_dtype, device=self.device)
        return self.foundation_encoder(x)

    def _build_schedulers(self):
        decay_epochs = max(1, self.config['epochs'] // 2)
        sched_G = torch.optim.lr_scheduler.LinearLR(self.opt_G, start_factor=1.0, end_factor=0.01, total_iters=decay_epochs)
        sched_D = torch.optim.lr_scheduler.LinearLR(self.opt_D, start_factor=1.0, end_factor=0.01, total_iters=decay_epochs)
        return sched_G, sched_D

    def _move_to_device(self, batch):
        # CompleteDataset includes string metadata (paths and pair IDs). Keep it
        # on CPU and move only tensors used by training.
        return {
            key: value.to(self.device, non_blocking=True)
            if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def train_epoch(self):
        self.generator.train()
        self.discriminator.train()
        self.nce_mlps.train()
        self.foundation_encoder.eval()

        epoch_losses = {'G_total': 0, 'D_total': 0, 'NCE': 0, 'CKD': 0, 'MCC': 0, 'SSIM': 0, 'DAB': 0}
        local_sample_count = 0
        local_dab_high_count = 0
        local_patients = set()
        local_dab_high_patients = set()

        if self.accelerator.is_main_process:
            pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}/{self.config['epochs']}")
        else:
            pbar = self.train_loader

        for step, batch in enumerate(pbar):
            batch = self._move_to_device(batch)

            labels = batch.get('label')
            if labels is not None:
                labels_flat = labels.detach().view(-1)
                label_values = labels_flat.to(dtype=torch.int64).cpu().tolist()
                local_sample_count += len(label_values)
                local_dab_high_count += sum(label_values)
                patient_ids = batch.get('patient_id', [])
                if isinstance(patient_ids, str):
                    patient_ids = [patient_ids]
                for patient_id, is_dab_high in zip(patient_ids, label_values):
                    patient_id = str(patient_id)
                    local_patients.add(patient_id)
                    if is_dab_high:
                        local_dab_high_patients.add(patient_id)

            # --- Extract Real Foundation Features (Frozen) ---
            with torch.no_grad():
                if 'HE_E' in batch and 'IHC_H' in batch and 'IHC_D' in batch:
                    feat_r_E = self._encode(batch['HE_E'])
                    f_r_dict = {
                        'H': self._encode(batch['IHC_H']),
                        'D': self._encode(batch['IHC_D'])
                    }
                else:
                    # On-the-fly HED extraction belongs to the top-level MCCL
                    # container, not to its ResnetGenerator submodule.
                    feat_r_E = self._raw_model.extract_channel_features(
                        batch['HE'], ['E']
                    )['E']
                    f_r_dict = self._raw_model.extract_channel_features(
                        batch['IHC'], ['H', 'D']
                    )

            # ==========================================
            # 1. Train Discriminator
            # ==========================================
            self.opt_D.zero_grad(set_to_none=True)
            with self.accelerator.autocast():
                # Generate fake images using the isolated generator
                ihc_fake = self.generator(batch['HE'])
                
                # Combine both sets into one single pass for the standalone discriminator
                combined_images = torch.cat([ihc_fake.detach(), batch['IHC']], dim=0)
                pred_combined = self.discriminator(combined_images)
                
                pred_fake, pred_real = torch.chunk(pred_combined, chunks=2, dim=0)
                loss_D = (self.crit_adv(pred_fake, False) + self.crit_adv(pred_real, True)) * 0.5

            self.accelerator.backward(loss_D)
            if self.accelerator.sync_gradients:
                torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
            self.opt_D.step()

            # ==========================================
            # 2. Train Generator
            # ==========================================
            self.opt_G.zero_grad(set_to_none=True)
            with self.accelerator.autocast():
                # Process fake output using the standalone discriminator
                pred_fake_for_G = self.discriminator(ihc_fake)
                loss_G_adv = self.crit_adv(pred_fake_for_G, True, is_discriminator=False)

                loss_ssim = self.crit_ssim(ihc_fake, batch['IHC'])
                loss_dab = ihc_fake.new_tensor(0.0)
                if self.config.get('lambda_dab', 0.0) > 0 and self.crit_dab is not None:
                    dab_fake = self._raw_model.color_transformer.dab_concentration(ihc_fake).float()
                    with torch.no_grad():
                        dab_real = self._raw_model.color_transformer.dab_concentration(batch['IHC']).float()
                    loss_dab = self.crit_dab(dab_fake, dab_real)
                
                # FIX: Route through top-level model helper method
                f_g_dict = self._raw_model.extract_channel_features(ihc_fake, ['H', 'D'])

                loss_ckd = self.crit_ckd(f_r_dict, f_g_dict)
                loss_mcc = self.crit_mcc(feat_r_E, f_r_dict, f_g_dict)

                # NCE Feature Projections
                feats_real = self.generator.module.get_features(batch['HE']) if hasattr(self.generator, 'module') else self.generator.get_features(batch['HE'])
                feats_fake = self.generator.module.get_features(ihc_fake) if hasattr(self.generator, 'module') else self.generator.get_features(ihc_fake)
                
                # FIX: Route patch matching through top-level helper, passing our DDP-ready nce_mlps module wrapper
                feat_k_list, patch_ids = self._raw_model.sample_and_project_nce_features(feats_real, mlp_module=self.nce_mlps)
                feat_q_list, _         = self._raw_model.sample_and_project_nce_features(feats_fake, patch_ids=patch_ids, mlp_module=self.nce_mlps)
                
                batch_size = batch['HE'].size(0)
                loss_nce = sum(
                    self.crit_nce(q, k, num_patches=q.shape[0] // batch_size)
                    for q, k in zip(feat_q_list, feat_k_list)
                ) / len(feat_q_list)

                loss_G_total = (
                    self.config['lambda_adv'] * loss_G_adv +
                    self.config['lambda_nce'] * loss_nce +
                    self.config['lambda_c']   * loss_ckd +
                    self.config['lambda_m']   * loss_mcc +
                    self.config['lambda_s']   * loss_ssim +
                    self.config.get('lambda_dab', 0.0) * loss_dab
                )

            self.accelerator.backward(loss_G_total)
            if self.accelerator.sync_gradients:
                torch.nn.utils.clip_grad_norm_(
                    list(self.generator.parameters()) + list(self.nce_mlps.parameters()),
                    max_norm=1.0
                )
            self.opt_G.step()

            # --- Metrics & Logging ---
            epoch_losses['G_total'] += loss_G_total.item()
            epoch_losses['D_total'] += loss_D.item()
            epoch_losses['NCE']     += loss_nce.item()
            epoch_losses['CKD']     += loss_ckd.item()
            epoch_losses['MCC']     += loss_mcc.item()
            epoch_losses['SSIM']    += loss_ssim.item()
            epoch_losses['DAB']     += loss_dab.item()

            if self.accelerator.is_main_process:
                pbar.set_postfix({'G_Loss': loss_G_total.item(), 'D_Loss': loss_D.item()})
                if step % self.config['log_steps'] == 0 and self.wandb_run is not None:
                    self.wandb_run.log({
                        "Train/Generator_Loss":     loss_G_total.item(),
                        "Train/Discriminator_Loss": loss_D.item(),
                        "Train/NCE_Loss":           loss_nce.item(),
                        "Train/CKD_Loss":           loss_ckd.item(),
                        "Train/MCC_Loss":           loss_mcc.item(),
                        "Train/SSIM_Loss":          loss_ssim.item(),
                        "Train/DAB_Loss":           loss_dab.item(),
                        "Train/Weighted_Adv_Loss":  self.config['lambda_adv'] * loss_G_adv.item(),
                        "Train/Weighted_SSIM_Loss": self.config['lambda_s'] * loss_ssim.item(),
                        "Train/Weighted_DAB_Loss":  self.config.get('lambda_dab', 0.0) * loss_dab.item(),
                        "Learning_Rate_G":          self.opt_G.param_groups[0]['lr'],
                        "Learning_Rate_D":          self.opt_D.param_groups[0]['lr'],
                    })

        if self.current_epoch >= self.config['epochs'] // 2:
            self.scheduler_G.step()
            self.scheduler_D.step()

        counts = torch.tensor(
            [local_sample_count, local_dab_high_count],
            dtype=torch.long,
            device=self.device,
        )
        counts = self.accelerator.reduce(counts, reduction='sum')

        def gather_set(local_values):
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                gathered = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(gathered, sorted(local_values))
                return set().union(*(values or [] for values in gathered))
            return set(local_values)

        sampled_patients = gather_set(local_patients)
        sampled_dab_high_patients = gather_set(local_dab_high_patients)
        sampled_total = int(counts[0].item())
        sampled_high = int(counts[1].item())
        sampled_fraction = sampled_high / sampled_total if sampled_total else 0.0

        self.accelerator.print(
            f"Epoch {self.current_epoch + 1} sampling: "
            f"DAB-high={sampled_high:,}/{sampled_total:,} ({sampled_fraction:.2%}) "
            f"| contributing patients={len(sampled_patients)} "
            f"| DAB-high patients={len(sampled_dab_high_patients)}"
        )
        if self.accelerator.is_main_process and self.wandb_run is not None:
            self.wandb_run.log({
                "Train/Sampled_DAB_High_Fraction": sampled_fraction,
                "Train/Sampled_DAB_High_Count": sampled_high,
                "Train/Sampled_Patch_Count": sampled_total,
                "Train/Sampled_Contributing_Patients": len(sampled_patients),
                "Train/Sampled_DAB_High_Patients": len(sampled_dab_high_patients),
                "Epoch": self.current_epoch,
            })

    @torch.no_grad()
    def validate(self):
        self.generator.eval()
        self.foundation_encoder.eval()
        val_loss_ssim = 0
        val_loss_dab = 0
        lambda_dab = self.config.get('lambda_dab', 0.0)

        for i, batch in enumerate(self.val_loader):
            batch = self._move_to_device(batch)
            ihc_fake = self.generator(batch['HE'])
            loss_ssim = self.crit_ssim(ihc_fake, batch['IHC'])
            val_loss_ssim += loss_ssim.item()
            if lambda_dab > 0 and self.crit_dab is not None:
                dab_fake = self._raw_model.color_transformer.dab_concentration(ihc_fake).float()
                dab_real = self._raw_model.color_transformer.dab_concentration(batch['IHC']).float()
                val_loss_dab += self.crit_dab(dab_fake, dab_real).item()

            if i == 0 and self.accelerator.is_main_process:
                self._log_images(batch['HE'], batch['IHC'], ihc_fake)

        avg_ssim_loss = val_loss_ssim / len(self.val_loader)
        avg_dab_loss = val_loss_dab / len(self.val_loader) if lambda_dab > 0 else 0.0
        selection_loss = avg_ssim_loss + lambda_dab * avg_dab_loss
        if self.accelerator.is_main_process and self.wandb_run is not None:
            self.wandb_run.log({
                "Val/SSIM_Loss": avg_ssim_loss,
                "Val/DAB_Loss": avg_dab_loss,
                "Val/Selection_Loss": selection_loss,
                "Epoch": self.current_epoch,
            })

        return selection_loss

    def _log_images(self, real_A, real_B, fake_B):
        if self.wandb_run is None:
            return
        images = []
        for j in range(min(4, real_A.size(0))):
            input_he = (real_A[j].detach().float().clamp(-1, 1) + 1.0) / 2.0
            generated_ihc = (fake_B[j].detach().float().clamp(-1, 1) + 1.0) / 2.0
            target_ihc = (real_B[j].detach().float().clamp(-1, 1) + 1.0) / 2.0
            images.append(wandb.Image(input_he, caption="Input H&E"))
            images.append(wandb.Image(generated_ihc, caption="Generated IHC"))
            images.append(wandb.Image(target_ihc, caption="Ground Truth IHC"))
        self.wandb_run.log({"Validation_Images": images})

    def save_checkpoint(self, is_best=False):
        checkpoint_path = os.path.join(self.checkpoint_dir, "latest_checkpoint")
        self.accelerator.save_state(checkpoint_path)
        if self.accelerator.is_main_process:
            torch.save(
                {
                    "epoch": self.current_epoch,
                    "next_epoch": self.current_epoch + 1,
                    "best_val_loss": self.best_val_loss,
                },
                os.path.join(checkpoint_path, "custom_state.pt"),
            )
            if is_best:
                best_path = os.path.join(self.checkpoint_dir, "best_checkpoint")
                if os.path.exists(best_path):
                    shutil.rmtree(best_path)
                shutil.copytree(checkpoint_path, best_path)

    def train(self):
        if self.accelerator.is_main_process and self.wandb_run is not None:
            self.wandb_run.watch(self.generator, log="gradients", log_freq=100)

        num_epochs = self.config['epochs']
        val_every = max(1, int(self.config.get('val_every_n_epochs', 1)))
        save_every = max(1, int(self.config.get('save_every', 1)))

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            self.train_epoch()
            is_last_epoch = (epoch + 1) == num_epochs
            should_validate = (epoch + 1) % val_every == 0 or is_last_epoch
            should_save = (epoch + 1) % save_every == 0 or is_last_epoch

            val_loss = None
            is_best = False
            if should_validate and self.val_loader is not None:
                val_loss = self.validate()
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss

            if should_save or is_best:
                self.save_checkpoint(is_best=is_best)

            status = f"Epoch {epoch + 1}/{num_epochs} complete"
            if val_loss is not None:
                status += f". Val selection loss: {val_loss:.4f}"
            if should_save or is_best:
                status += ". Checkpoint saved"
            self.accelerator.print(status + ".")
