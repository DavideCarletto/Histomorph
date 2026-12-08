"""
HistDiSTPipeline
================
Pipeline implementing the HistDiST architecture described in the paper:
  "HistDiST: Histopathological Diffusion-based Stain Transfer" (Großkopf et al., 2025)

Components:
  - SD v1.5 UNet with conv_in modified to 8 channels (4 noisy latent + 4 c_spatial H&E)
  - Phikon (owkin/phikon) as morphological encoder for cross-attention
  - CLIP Text Encoder and Tokenizer from SD v1.5 for text conditioning (Task 2 & DDIM Inversion)
  - AutoencoderKL from SD v1.5 for latent encoding/decoding
  - DDPMScheduler with v_prediction + zero-SNR + trailing timesteps

Dual conditioning (Task 1 - Translation H&E to IHC):
  1. c_spatial: VAE latent of H&E image → concatenated to input noise
  2. c_morphological: Phikon last_hidden_state → UNet cross-attention

Text conditioning (Task 2 - Generation & DDIM Inversion):
  - CLIP text embeddings → UNet cross-attention (with zeros for c_spatial)
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import timm.data
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, DDIMScheduler, DDIMInverseScheduler
from transformers import CLIPTokenizer, CLIPTextModel
from tqdm.auto import tqdm


class HistDiSTPipeline(nn.Module):
    """
    HistDiST Pipeline based on Stable Diffusion v1.5.

    Args:
        pretrained_model_name_or_path: HF model ID or local path for SD v1.5.
        phikon_model_id: HF model ID for Phikon (default: owkin/phikon).
        vae_scale_factor: VAE latent scaling factor (default SD: 0.18215).
        load_phikon: If False, Phikon model is not instantiated (useful when loading precomputed embeddings).
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "botp/stable-diffusion-v1-5",
        phikon_model_id: str = "owkin/phikon",
        vae_scale_factor: float = 0.18215,
        load_phikon: bool = True,
    ):
        super().__init__()

        self.vae_scale_factor = vae_scale_factor
        self._phikon_loaded = load_phikon

        # ------------------------------------------------------------------
        # 1. VAE (frozen)
        # ------------------------------------------------------------------
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model_name_or_path, subfolder="vae"
        )
        self.vae.eval()
        self.vae.requires_grad_(False)

        # ------------------------------------------------------------------
        # 2. UNet SD v1.5 — modified to accept 8 input channels
        #    (4 channels for noisy IHC latent + 4 channels for H&E c_spatial)
        # ------------------------------------------------------------------
        self.unet = UNet2DConditionModel.from_pretrained(
            pretrained_model_name_or_path, subfolder="unet"
        )

        # Expand conv_in from 4 to 8 channels, initializing new weights to 0
        # to preserve pre-trained weights for the original 4 channels.
        in_channels = 8
        out_channels = self.unet.conv_in.out_channels
        self.unet.register_to_config(in_channels=in_channels)

        with torch.no_grad():
            new_conv_in = nn.Conv2d(
                in_channels,
                out_channels,
                self.unet.conv_in.kernel_size,
                self.unet.conv_in.stride,
                self.unet.conv_in.padding,
            )
            new_conv_in.weight.zero_()
            # Copy original weights to the first 4 channels (noisy latent)
            new_conv_in.weight[:, :4, :, :].copy_(self.unet.conv_in.weight)
            new_conv_in.bias.copy_(self.unet.conv_in.bias)
            self.unet.conv_in = new_conv_in

        # ------------------------------------------------------------------
        # 3. Phikon — morphological encoder (frozen)
        #    Produces last_hidden_state: [B, seq_len, 768]
        #    Used as encoder_hidden_states in UNet cross-attention
        # ------------------------------------------------------------------
        if load_phikon:
            # Phikon is a ViT-Base trained on histology (owkin/phikon).
            # Using transformers library directly to avoid timm limitations
            from transformers import AutoModel, AutoImageProcessor

            hf_model_id = phikon_model_id
            if hf_model_id.startswith("hf-hub:"):
                hf_model_id = hf_model_id[len("hf-hub:"):]
            elif hf_model_id.startswith("hf_hub:"):
                hf_model_id = hf_model_id[len("hf_hub:"):]

            self.phikon = AutoModel.from_pretrained(hf_model_id)
            self.phikon.eval()
            self.phikon.requires_grad_(False)

            # Retrieve mean/std for Phikon normalisation
            try:
                processor = AutoImageProcessor.from_pretrained(hf_model_id)
                mean_list = processor.image_mean
                std_list = processor.image_std
                self._phikon_input_size = processor.size.get("height", 224)
            except Exception:
                mean_list = [0.485, 0.456, 0.406]
                std_list = [0.229, 0.224, 0.225]
                self._phikon_input_size = 224

            self.register_buffer(
                "phikon_mean", torch.tensor(mean_list).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "phikon_std", torch.tensor(std_list).view(1, 3, 1, 1)
            )
        else:
            self.phikon = None

        # ------------------------------------------------------------------
        # 4. CLIP Text Encoder & Tokenizer (frozen)
        # ------------------------------------------------------------------
        self.tokenizer = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer"
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder"
        )
        self.text_encoder.eval()
        self.text_encoder.requires_grad_(False)

        # ------------------------------------------------------------------
        # 5. Schedulers — v_prediction + zero-SNR + trailing timesteps
        #    Crucial for removing brightness bias
        # ------------------------------------------------------------------
        self.scheduler = DDPMScheduler.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="scheduler",
            prediction_type="v_prediction",
            timestep_spacing="trailing",
            rescale_betas_zero_snr=True,
        )
        self.inv_scheduler = DDIMInverseScheduler.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="scheduler",
            prediction_type="v_prediction",
            timestep_spacing="trailing",
            rescale_betas_zero_snr=True,
        )
        self.den_scheduler = DDIMScheduler.from_pretrained(
            pretrained_model_name_or_path,
            subfolder="scheduler",
            prediction_type="v_prediction",
            timestep_spacing="trailing",
            rescale_betas_zero_snr=True,
        )
        self._uncond_text_embed = None

    def _get_inv_scheduler(self) -> DDIMInverseScheduler:
        if not hasattr(self, "inv_scheduler") or self.inv_scheduler is None:
            self.inv_scheduler = DDIMInverseScheduler.from_pretrained(
                "botp/stable-diffusion-v1-5",
                subfolder="scheduler",
                prediction_type="v_prediction",
                timestep_spacing="trailing",
                rescale_betas_zero_snr=True,
            )
        return self.inv_scheduler

    def _get_den_scheduler(self) -> DDIMScheduler:
        if not hasattr(self, "den_scheduler") or self.den_scheduler is None:
            self.den_scheduler = DDIMScheduler.from_pretrained(
                "botp/stable-diffusion-v1-5",
                subfolder="scheduler",
                prediction_type="v_prediction",
                timestep_spacing="trailing",
                rescale_betas_zero_snr=True,
            )
        return self.den_scheduler

    def get_unconditional_text_embedding(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            not hasattr(self, "_uncond_text_embed")
            or self._uncond_text_embed is None
            or self._uncond_text_embed.device != device
            or self._uncond_text_embed.dtype != dtype
        ):
            self._uncond_text_embed = self.get_clip_text_embeddings([""], device=device).to(dtype=dtype)
        return self._uncond_text_embed

    # ------------------------------------------------------------------
    # Phikon encoding
    # ------------------------------------------------------------------

    def get_morphological_conditioning(self, img_he: torch.Tensor) -> torch.Tensor:
        """
        Extract morphological embeddings using Phikon (via timm).

        Args:
            img_he: [B, 3, H, W] H&E image in range [-1, 1]
        Returns:
            encoder_hidden_states: [B, 197, 768] (compatible with SD v1.5 cross-attention)
        Raises:
            RuntimeError: If load_phikon=False.
        """
        if not self._phikon_loaded:
            raise RuntimeError(
                "get_morphological_conditioning() called but Phikon is not loaded "
                "(load_phikon=False). Pass precomputed phikon_embeds or set load_phikon=True."
            )
        with torch.no_grad():
            phikon_dtype = next(self.phikon.parameters()).dtype
            device = img_he.device

            # 1. Convert from [-1, 1] to [0, 1]
            img_01 = (img_he.float() + 1.0) / 2.0
            img_01 = img_01.clamp(0, 1)

            # 2. Resize to 224x224 (Phikon input size)
            sz = self._phikon_input_size
            img_resized = F.interpolate(img_01, size=(sz, sz), mode="bicubic", antialias=True)

            # 3. Normalise using Phikon statistics
            mean = self.phikon_mean.to(device=device, dtype=img_resized.dtype)
            std = self.phikon_std.to(device=device, dtype=img_resized.dtype)
            img_norm = (img_resized - mean) / std

            # 4. forward_features → [B, num_tokens, embed_dim] (includes cls token)
            hidden_states = self.phikon(img_norm.to(phikon_dtype)).last_hidden_state

        return hidden_states

    # ------------------------------------------------------------------
    # CLIP text encoding
    # ------------------------------------------------------------------

    def get_clip_text_embeddings(
        self, prompts: list[str], device: torch.device
    ) -> torch.Tensor:
        """
        Tokenize and encode text prompts using CLIP Text Encoder.

        Args:
            prompts: List of text prompts [B]
            device: Target device for the tensor
        Returns:
            text_embeddings: [B, 77, 768] text embeddings compatible with UNet cross-attention
        """
        with torch.no_grad():
            text_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids.to(self.text_encoder.device)
            text_embeddings = self.text_encoder(text_input_ids)[0]
        return text_embeddings.to(device)

    # ------------------------------------------------------------------
    # VAE spatial conditioning
    # ------------------------------------------------------------------

    def get_spatial_conditioning(self, img_he: torch.Tensor) -> torch.Tensor:
        """
        Encode the H&E image into VAE latent space for spatial guidance.

        Args:
            img_he: [B, 3, H, W] in range [-1, 1]
        Returns:
            c_spatial: [B, 4, H/8, W/8]
        """
        with torch.no_grad():
            vae_dtype = self.vae.dtype
            c_spatial = self.vae.encode(img_he.to(vae_dtype)).latent_dist.mode()
        return c_spatial * self.vae_scale_factor

    # ------------------------------------------------------------------
    # V-prediction target
    # ------------------------------------------------------------------

    def get_v_target(
        self,
        latent: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the target v_t = sqrt(ᾱ_t) * ε - sqrt(1 - ᾱ_t) * x0

        Args:
            latent: Clean x0 latent [B, 4, H, W]
            noise: Random noise ε [B, 4, H, W]
            timesteps: [B]
        Returns:
            v_target: [B, 4, H, W]
        """
        alphas_cumprod = self.scheduler.alphas_cumprod.to(latent.device)
        alpha_bar = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
        v_target = alpha_bar.sqrt() * noise - (1.0 - alpha_bar).sqrt() * latent
        return v_target

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------

    def forward(
        self,
        img_he: torch.Tensor = None,
        noisy_latent_ihc: torch.Tensor = None,
        timesteps: torch.Tensor = None,
        phikon_embeds: torch.Tensor = None,
        task: str = "translation",
        text_prompts: list[str] = None,
    ) -> torch.Tensor:
        """
        Forward pass for training, supporting joint training for translation (Task 1)
        and generation (Task 2).

        Args:
            img_he: H&E image [B, 3, H, W] in [-1, 1] (required if task == "translation")
            noisy_latent_ihc: Noisy IHC latent [B, 4, H, W]
            timesteps: [B] integer timesteps
            phikon_embeds: (Optional) precomputed morphological embeds [B, seq_len, 768]
            task: "translation" (Task 1: H&E to IHC) or "generation" (Task 2: Text to IHC)
            text_prompts: (Optional) list of text prompts for task == "generation"
        Returns:
            pred_v: v-prediction [B, 4, H, W]
        """
        if task == "translation":
            if img_he is None:
                raise ValueError("img_he is required when task == 'translation'")
            # 1. H&E spatial conditioning → concatenate with noisy latent
            c_spatial = self.get_spatial_conditioning(img_he)  # [B, 4, H, W]

            # 2. Morphological conditioning (Phikon or precomputed)
            if phikon_embeds is None:
                phikon_embeds = self.get_morphological_conditioning(img_he)  # [B, 197, 768]
            encoder_hidden_states = phikon_embeds
        elif task == "generation":
            batch_size = noisy_latent_ihc.shape[0]
            c_spatial = torch.zeros_like(noisy_latent_ihc)
            if text_prompts is None:
                text_prompts = [""] * batch_size
            encoder_hidden_states = self.get_clip_text_embeddings(
                text_prompts, device=noisy_latent_ihc.device
            ).to(dtype=noisy_latent_ihc.dtype)
        else:
            raise ValueError(
                f"Unknown task: '{task}'. Expected 'translation' or 'generation'."
            )

        # 3. Construct 8-channel input: [z_noisy | c_spatial]
        unet_input = torch.cat([noisy_latent_ihc, c_spatial], dim=1)  # [B, 8, H, W]

        # 4. UNet forward — uses encoder_hidden_states in UNet cross-attention
        pred_v = self.unet(
            unet_input,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
        ).sample  # [B, 4, H, W]

        return pred_v

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to pixel space in range [0, 1].

        Args:
            latent: [B, 4, H, W] — must be scaled with vae_scale_factor
        Returns:
            img: [B, 3, H*8, W*8] in range [0, 1]
        """
        with torch.no_grad():
            unscaled = latent / self.vae_scale_factor
            decoded = self.vae.decode(unscaled.to(self.vae.dtype)).sample
            img = (decoded + 1.0) / 2.0
            img = img.clamp(0, 1)
        return img

    # ------------------------------------------------------------------
    # Inference: DDIM Inversion + eta-cosine denoising
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        img_he: torch.Tensor,
        num_steps_inversion: int = 200,
        num_steps_denoising: int = 200,
        phikon_embeds: torch.Tensor = None,
        eta_start: float = 0.2,
        normalize_after_inversion: bool = True,
        show_progress: bool = False,
        skip_inversion: bool = False,
    ) -> torch.Tensor:
        """
        HistDiST Inference: DDIM Inversion + denoising with eta-cosine schedule.

        Phase 1 — DDIM Inversion (deterministic, eta=0):
            The H&E image is inverted to obtain z_T, anchoring the structural layout.

        Phase 2 — Denoising with eta-cosine:
            eta(t) = 0.6 - 0.4 * cos(pi * t/T), starting from eta_start=0.2.
            Introduces controlled stochasticity for molecular diversity.

        Args:
            img_he: H&E image [B, 3, H, W] in [-1, 1]
            num_steps_inversion: DDIM inversion steps (paper: 200)
            num_steps_denoising: DDIM denoising steps (paper: 200)
            phikon_embeds: (Optional) precomputed embeds [B, seq_len, 768]
            eta_start: Minimum value of eta at the start (paper: 0.2)
            normalize_after_inversion: Custom latent normalisation after inversion (paper default: True)
            show_progress: If True, display tqdm bar for denoising steps.
        Returns:
            img_ihc: [B, 3, H, W] in range [0, 1]
        """
        device = img_he.device
        dtype = self.vae.dtype

        # Morphological conditioning
        if phikon_embeds is None:
            phikon_embeds = self.get_morphological_conditioning(img_he)
        phikon_embeds = phikon_embeds.to(dtype=dtype)

        # H&E latent for spatial guidance (used in both phases)
        c_spatial = self.get_spatial_conditioning(img_he).to(dtype=dtype)

        # ================================================================
        # PHASE 1: DDIM Inversion — get z_T from H&E
        # ================================================================
        if skip_inversion:
            den_scheduler = self._get_den_scheduler()
            den_scheduler.set_timesteps(num_steps_denoising, device=device)
            noise = torch.randn_like(c_spatial)
            # Use add_noise (SDEdit style) instead of pure random noise
            t_start = den_scheduler.timesteps[0:1] # shape (1,)
            latents_inv = den_scheduler.add_noise(c_spatial, noise, t_start)
            if normalize_after_inversion:
                latents_inv = (latents_inv - latents_inv.mean()) / latents_inv.std()
        else:
            inv_scheduler = self._get_inv_scheduler()
            if (
                inv_scheduler.num_inference_steps != num_steps_inversion
                or inv_scheduler.timesteps is None
                or inv_scheduler.timesteps.device != device
            ):
                inv_scheduler.set_timesteps(num_steps_inversion, device=device)

            # Re-use c_spatial latent directly (identical to vae.encode(img_he) * vae_scale_factor)
            latents_inv = c_spatial.clone()

            # Input for inversion: [he_latent | zeros] (no additional spatial guide)
            zeros_spatial = torch.zeros_like(c_spatial)
            clip_uncond = self.get_unconditional_text_embedding(
                device=device, dtype=dtype
            ).expand(img_he.shape[0], -1, -1)

            for i, t in enumerate(inv_scheduler.timesteps):
                unet_input = torch.cat([latents_inv, zeros_spatial], dim=1)
                model_output = self.unet(
                    unet_input,
                    t,
                    encoder_hidden_states=clip_uncond,
                ).sample

                # Manual DDIM inverse step (eta=0 → deterministic)
                timestep_next = min(
                    t - inv_scheduler.config.num_train_timesteps // inv_scheduler.num_inference_steps,
                    inv_scheduler.config.num_train_timesteps - 1,
                )
                alpha_prod_t = inv_scheduler.alphas_cumprod[t]
                alpha_prod_t_next = (
                    inv_scheduler.alphas_cumprod[timestep_next]
                    if timestep_next >= 0
                    else inv_scheduler.initial_alpha_cumprod
                )
                beta_prod_t = 1 - alpha_prod_t
                beta_prod_t_next = 1 - alpha_prod_t_next

                # v_prediction -> retrieve x0 and epsilon
                pred_x0 = alpha_prod_t.sqrt() * latents_inv - beta_prod_t.sqrt() * model_output
                pred_eps = alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * latents_inv

                # DDIM inverse step (eta=0)
                pred_dir = beta_prod_t_next.sqrt() * pred_eps
                latents_inv = alpha_prod_t_next.sqrt() * pred_x0 + pred_dir

            # Optional normalisation of the inverted latent (paper default)
            if normalize_after_inversion:
                mean = latents_inv.mean(dim=(2, 3), keepdim=True)
                std = latents_inv.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                latents_inv = (latents_inv - mean) / std

        # ================================================================
        # PHASE 2: Denoising with eta-cosine schedule
        # ================================================================
        den_scheduler = self._get_den_scheduler()
        if (
            den_scheduler.num_inference_steps != num_steps_denoising
            or den_scheduler.timesteps is None
            or den_scheduler.timesteps.device != device
        ):
            den_scheduler.set_timesteps(num_steps_denoising, device=device)

        latents = latents_inv.clone()

        timesteps_iter = (
            tqdm(den_scheduler.timesteps, desc="Denoising", leave=False)
            if show_progress
            else den_scheduler.timesteps
        )

        for i, t in enumerate(timesteps_iter):
            unet_input = torch.cat([latents, c_spatial], dim=1)
            noise_pred = self.unet(
                unet_input,
                t,
                encoder_hidden_states=phikon_embeds,
            ).sample

            # eta-cosine schedule: eta(x) = 0.6 - 0.4 * cos(pi * x)
            # x is normalised in [0, 1], then clamped to [eta_start, 1.0]
            x = float(i) / max(float(num_steps_denoising - 1), 1.0)
            eta = 0.6 - 0.4 * math.cos(math.pi * x)
            eta = max(eta_start, min(eta, 1.0))

            latents = den_scheduler.step(
                noise_pred, t, latents, eta=eta
            ).prev_sample

        return self.decode_latent(latents)

    # ------------------------------------------------------------------
    # Inference: intermediate denoising snapshots (for W&B logging)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_intermediate(
        self,
        img_he: torch.Tensor,
        num_steps_inversion: int = 200,
        num_steps_denoising: int = 200,
        phikon_embeds: torch.Tensor = None,
        eta_start: float = 0.2,
        normalize_after_inversion: bool = True,
        save_every: int = 50,
    ) -> list:
        """
        Same as generate() but records decoded latent snapshots every
        `save_every` denoising steps.

        Returns:
            List of (step_index, img_tensor [1, 3, H, W] in [0,1]) tuples,
            always including the final step.
        """
        device = img_he.device
        dtype = self.vae.dtype

        if phikon_embeds is None:
            phikon_embeds = self.get_morphological_conditioning(img_he)
        phikon_embeds = phikon_embeds.to(dtype=dtype)

        c_spatial = self.get_spatial_conditioning(img_he).to(dtype=dtype)

        # Phase 1: DDIM Inversion
        inv_scheduler = self._get_inv_scheduler()
        if (
            inv_scheduler.num_inference_steps != num_steps_inversion
            or inv_scheduler.timesteps is None
            or inv_scheduler.timesteps.device != device
        ):
            inv_scheduler.set_timesteps(num_steps_inversion, device=device)

        latents_inv = c_spatial.clone()
        zeros_spatial = torch.zeros_like(c_spatial)
        clip_uncond = self.get_unconditional_text_embedding(
            device=device, dtype=dtype
        ).expand(img_he.shape[0], -1, -1)

        for i, t in enumerate(inv_scheduler.timesteps):
            unet_input = torch.cat([latents_inv, zeros_spatial], dim=1)
            model_output = self.unet(
                unet_input, t, encoder_hidden_states=clip_uncond
            ).sample

            timestep_next = min(
                t - inv_scheduler.config.num_train_timesteps // inv_scheduler.num_inference_steps,
                inv_scheduler.config.num_train_timesteps - 1,
            )
            alpha_prod_t = inv_scheduler.alphas_cumprod[t]
            alpha_prod_t_next = (
                inv_scheduler.alphas_cumprod[timestep_next]
                if timestep_next >= 0
                else inv_scheduler.initial_alpha_cumprod
            )
            beta_prod_t = 1 - alpha_prod_t
            beta_prod_t_next = 1 - alpha_prod_t_next
            pred_x0 = alpha_prod_t.sqrt() * latents_inv - beta_prod_t.sqrt() * model_output
            pred_eps = alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * latents_inv
            pred_dir = beta_prod_t_next.sqrt() * pred_eps
            latents_inv = alpha_prod_t_next.sqrt() * pred_x0 + pred_dir

        if normalize_after_inversion:
            mean = latents_inv.mean(dim=(2, 3), keepdim=True)
            std = latents_inv.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            latents_inv = (latents_inv - mean) / std

        # Phase 2: Denoising with snapshots
        den_scheduler = self._get_den_scheduler()
        if (
            den_scheduler.num_inference_steps != num_steps_denoising
            or den_scheduler.timesteps is None
            or den_scheduler.timesteps.device != device
        ):
            den_scheduler.set_timesteps(num_steps_denoising, device=device)

        latents = latents_inv.clone()
        snapshots = []
        total_steps = len(den_scheduler.timesteps)

        for i, t in enumerate(den_scheduler.timesteps):
            unet_input = torch.cat([latents, c_spatial], dim=1)
            noise_pred = self.unet(
                unet_input, t, encoder_hidden_states=phikon_embeds
            ).sample

            x = float(i) / max(float(num_steps_denoising - 1), 1.0)
            eta = 0.6 - 0.4 * math.cos(math.pi * x)
            eta = max(eta_start, min(eta, 1.0))

            latents = den_scheduler.step(noise_pred, t, latents, eta=eta).prev_sample

            is_last = (i == total_steps - 1)
            if i % save_every == 0 or is_last:
                snapshots.append((i, self.decode_latent(latents)))

        return snapshots
