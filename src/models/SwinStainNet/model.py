from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, max_groups: int = 32) -> int:
    """Return the largest valid ``num_groups`` value for GroupNorm.

    Finds the largest divisor of ``channels`` that does not exceed
    ``max_groups``, falling back to 1 when no other divisor exists.
    """
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvStem(nn.Module):
    """CTransPath convolutional patch embedding stem used by the HF/timm weights."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer=None,
        **kwargs,
    ):
        super().__init__()
        if patch_size != 4:
            raise ValueError("CTransPath ConvStem expects patch_size=4")
        if embed_dim % 8 != 0:
            raise ValueError("CTransPath ConvStem expects embed_dim to be divisible by 8")

        self.img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        self.patch_size = patch_size
        self.grid_size = (self.img_size[0] // patch_size, self.img_size[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        layers: list[nn.Module] = []
        input_dim = in_chans
        output_dim = embed_dim // 8
        for _ in range(2):
            layers.extend([
                nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(output_dim),
                nn.ReLU(inplace=True),
            ])
            input_dim = output_dim
            output_dim *= 2
        layers.append(nn.Conv2d(input_dim, embed_dim, kernel_size=1))
        self.proj = nn.Sequential(*layers)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if (h, w) != self.img_size:
            raise ValueError(f"Input image size ({h}, {w}) does not match CTransPath stem size {self.img_size}.")
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        return x


class ConvRefineBlock(nn.Module):
    """Same-resolution two-layer refinement block with GroupNorm and GELU.

    Applies two sequential 3×3 convolutions at a fixed channel width without
    altering spatial resolution.  Used after feature fusion steps to smooth
    and enhance decoder representations.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(channels), num_channels=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(channels), num_channels=channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvBlock(nn.Module):
    """Two-layer 3×3 convolutional block with GroupNorm and GELU activations.

    Maps ``in_channels`` to ``out_channels`` through two sequential convolutions
    each followed by GroupNorm and GELU.  Used throughout the structure encoder
    and decoder for feature extraction and refinement.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(out_channels), num_channels=out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(out_channels), num_channels=out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Stride-2 downsampling followed by a ConvBlock refinement step.

    Halves spatial resolution with a strided 3×3 convolution (GroupNorm + GELU)
    then refines the result with a two-layer ConvBlock.  No max-pooling is used.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=_group_count(out_channels), num_channels=out_channels),
            nn.GELU(),
        )
        self.refine = ConvBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.down(x))


class StructureUNetEncoder(nn.Module):
    """H&E encoder with strong U-Net skips for local tissue structure."""

    def __init__(self, in_chans: int = 3, base_channels: int = 32):
        super().__init__()
        self.enc_512 = ConvBlock(in_chans, base_channels)
        self.enc_256 = DownBlock(base_channels, base_channels * 2)
        self.enc_128 = DownBlock(base_channels * 2, base_channels * 4)
        self.enc_64 = DownBlock(base_channels * 4, base_channels * 8)
        self.bottleneck = DownBlock(base_channels * 8, base_channels * 8)
        self.skip_channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        ]
        self.bottleneck_channels = base_channels * 8

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x_512 = self.enc_512(x)
        x_256 = self.enc_256(x_512)
        x_128 = self.enc_128(x_256)
        x_64 = self.enc_64(x_128)
        x_32 = self.bottleneck(x_64)
        return [x_512, x_256, x_128, x_64, x_32]


class UNetUpBlock(nn.Module):
    """Bilinear upsampling with skip-connection and optional semantic context fusion.

    Upsamples the incoming decoder tensor to the skip-feature resolution,
    optionally concatenates a projected CTransPath context tensor, and fuses
    all inputs through a ConvBlock.  Set ``context_channels=0`` to disable
    context injection at a particular decoder level.
    """

    def __init__(self, in_channels: int, skip_channels: int, context_channels: int, out_channels: int):
        super().__init__()
        self.context_channels = context_channels
        self.fuse = ConvBlock(in_channels + skip_channels + context_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        parts = [x, skip]
        if self.context_channels > 0:
            if context is None:
                raise ValueError("Context feature is required for this U-Net up block.")
            context = F.interpolate(context, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            parts.append(context)
        return self.fuse(torch.cat(parts, dim=1))


class ContextGate(nn.Module):
    """Learnable channel-wise gate that controls projected semantic context."""

    def __init__(self, channels: int, bias: float = -1.0, scale_init: float = 1.0):
        super().__init__()
        if scale_init <= 0.0:
            raise ValueError("Context gate scale_init must be greater than zero.")
        self.gate = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, float(bias))

    def forward(
        self,
        reference: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if reference.shape != context.shape:
            raise ValueError(
                "Context gate expects aligned reference/context tensors, "
                f"got {tuple(reference.shape)} and {tuple(context.shape)}."
            )
        gate = torch.sigmoid(self.gate(torch.cat([reference, context], dim=1)))
        gated_context = self.scale.to(dtype=context.dtype, device=context.device) * gate * context
        diagnostics = {
            "gate_mean": gate.detach().float().mean(),
            "gate_std": gate.detach().float().std(unbiased=False),
            "gate_scale": self.scale.detach().float(),
            "context_norm": context.detach().float().pow(2).mean().sqrt(),
            "gated_context_norm": gated_context.detach().float().pow(2).mean().sqrt(),
            "structure_norm": reference.detach().float().pow(2).mean().sqrt(),
        }
        return gated_context, diagnostics


class CTransPathFeatureEncoder(nn.Module):
    """Pathology-pretrained CTransPath feature encoder loaded through timm."""

    def __init__(
        self,
        model_name: str = "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
        pretrained: bool = True,
        checkpoint_path: str | None = None,
        out_indices: tuple[int, ...] = (0, 1, 2, 3),
        freeze: bool = True,
        trainable_stages: int = 0,
    ):
        super().__init__()
        try:
            import timm
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "SwinStainNet-CTransPath requires the 'timm' package. "
                "Install requirements_clusters.txt or requirements.txt."
            ) from exc

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
            embed_layer=ConvStem,
        )
        self.out_indices = out_indices
        self.feature_channels = list(self.model.feature_info.channels())
        self._load_checkpoint(checkpoint_path)
        self.set_trainable(trainable=not freeze, trainable_stages=trainable_stages)

    def _load_checkpoint(self, checkpoint_path: str | None) -> None:
        """Load weights from a local checkpoint, stripping common key prefixes.

        Supports both ``.safetensors`` and standard PyTorch formats.  Keys
        starting with ``module.`` or ``model.`` are stripped before the state
        dict is applied with ``strict=False`` to tolerate minor architecture
        differences between the saved and current model.
        """
        if not checkpoint_path:
            return

        if checkpoint_path.endswith(".safetensors"):
            from safetensors.torch import load_file

            state_dict = load_file(checkpoint_path)
        else:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(state_dict, dict):
                state_dict = state_dict.get("state_dict", state_dict.get("model", state_dict))

        cleaned = {}
        for key, value in state_dict.items():
            for prefix in ("module.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned[key] = value
        self.model.load_state_dict(cleaned, strict=False)

    def _stage_modules(self) -> list[tuple[int, nn.Module]]:
        """Return ``(index, module)`` pairs for all Swin transformer stages.

        Parses child module names of the form ``layers_N`` and returns them
        sorted by stage index in ascending order.
        """
        stages = []
        for name, module in self.model.named_children():
            if name.startswith("layers_"):
                try:
                    stages.append((int(name.split("_", maxsplit=1)[1]), module))
                except (IndexError, ValueError):
                    continue
        return sorted(stages, key=lambda item: item[0])

    def set_trainable(self, trainable: bool, trainable_stages: int = 0) -> None:
        """Configure which CTransPath parameters receive gradient updates.

        With ``trainable=False`` all parameters are frozen.  With
        ``trainable=True`` and ``trainable_stages=0`` all parameters are
        unfrozen.  Otherwise only the last ``trainable_stages`` Swin stages
        are unfrozen, enabling selective fine-tuning from the deepest stages.
        """
        for param in self.model.parameters():
            param.requires_grad = False

        if not trainable:
            return

        if trainable_stages <= 0:
            for param in self.model.parameters():
                param.requires_grad = True
            return

        stages = self._stage_modules()
        if trainable_stages > len(stages):
            raise ValueError(
                f"Requested {trainable_stages} trainable CTransPath stages, "
                f"but the encoder exposes only {len(stages)}."
            )
        for _, stage in stages[-trainable_stages:]:
            for param in stage.parameters():
                param.requires_grad = True

    def set_frozen_modules_eval(self) -> None:
        """Put every fully-frozen child module into eval mode.

        Prevents BatchNorm running statistics from being updated for any
        CTransPath sub-module whose parameters are all frozen.  Called during
        training when only a subset of encoder stages is trainable.
        """
        for module in self.model.children():
            if not any(param.requires_grad for param in module.parameters(recurse=True)):
                module.eval()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-scale BCHW feature maps from the CTransPath backbone.

        Some timm Swin variants return feature maps in BHWC layout.  Any map
        whose last dimension matches the expected channel count is transposed
        to BCHW before being appended to the output list.
        """
        features = self.model(x)
        normalized = []
        for feature, channels in zip(features, self.feature_channels):
            if feature.ndim != 4:
                raise ValueError(f"Expected 4D feature map from CTransPath, got shape {tuple(feature.shape)}")
            if feature.shape[1] != channels and feature.shape[-1] == channels:
                feature = feature.permute(0, 3, 1, 2).contiguous()
            normalized.append(feature)
        return normalized


class StructureGuidedUNetDecoder(nn.Module):
    """SwinNet decoder with H&E U-Net skips plus CTransPath context.

    The decoder can combine structural features, semantic context, optional
    DAB-guided RGB fusion, auxiliary DAB prediction, optional presence gating,
    and optional deep supervision heads depending on the run configuration.
    """

    def __init__(
        self,
        ctranspath_channels: Iterable[int],
        structure_skip_channels: Iterable[int],
        structure_bottleneck_channels: int,
        out_chans: int = 3,
        output_activation: str = "tanh",
        use_final_context_fusion: bool = True,
        final_context_gate_bias: float = -2.0,
        use_multiscale_context_gates: bool = False,
        multiscale_context_gate_bias: float = -1.0,
        context_gate_scale_init: float = 1.0,
        use_deep_edge_supervision: bool = False,
        use_dab_guided_rgb: bool = True,
        dab_rgb_fusion_scale_init: float = 1.0,
        use_dab_presence_head: bool = False,
        use_dab_presence_gate: bool = False,
    ):
        super().__init__()
        ctranspath_channels = list(ctranspath_channels)
        structure_skip_channels = list(structure_skip_channels)
        if len(ctranspath_channels) < 4:
            raise ValueError("StructureGuidedUNetDecoder expects four CTransPath feature maps.")
        if len(structure_skip_channels) != 4:
            raise ValueError("StructureGuidedUNetDecoder expects four H&E skip feature maps.")

        self.output_activation = output_activation.lower()
        if self.output_activation not in {"tanh", "sigmoid", "none"}:
            raise ValueError("output_activation must be one of: 'tanh', 'sigmoid', 'none'")
        self.use_final_context_fusion = use_final_context_fusion
        self.use_multiscale_context_gates = use_multiscale_context_gates
        self.use_deep_edge_supervision = use_deep_edge_supervision
        self.use_dab_guided_rgb = bool(use_dab_guided_rgb)
        self.use_dab_presence_head = bool(use_dab_presence_head)
        self.use_dab_presence_gate = bool(use_dab_presence_gate)

        c512, c256, c128, c64 = structure_skip_channels
        bottleneck_channels = structure_bottleneck_channels

        self.context_bottleneck = nn.Conv2d(ctranspath_channels[-1], bottleneck_channels, kernel_size=1)
        self.context_64 = nn.Conv2d(ctranspath_channels[-2], c64, kernel_size=1)
        self.context_128 = nn.Conv2d(ctranspath_channels[-3], c128, kernel_size=1)
        highres_context_channels = ctranspath_channels[0]
        self.context_256 = nn.Conv2d(highres_context_channels, c256, kernel_size=1)
        if self.use_multiscale_context_gates:
            # Optional gates modulate projected semantic context at each scale.
            self.context_gate_bottleneck = ContextGate(
                bottleneck_channels,
                bias=multiscale_context_gate_bias,
                scale_init=context_gate_scale_init,
            )
            self.context_gate_64 = ContextGate(
                c64,
                bias=multiscale_context_gate_bias,
                scale_init=context_gate_scale_init,
            )
            self.context_gate_128 = ContextGate(
                c128,
                bias=multiscale_context_gate_bias,
                scale_init=context_gate_scale_init,
            )
            self.context_gate_256 = ContextGate(
                c256,
                bias=multiscale_context_gate_bias,
                scale_init=context_gate_scale_init,
            )
        if self.use_final_context_fusion:
            self.context_512 = nn.Conv2d(highres_context_channels, c512, kernel_size=1)
            self.final_context_gate = nn.Sequential(
                nn.Conv2d(c512 * 2, c512, kernel_size=1),
                nn.Sigmoid(),
            )
            self.final_context_scale = nn.Parameter(torch.tensor(0.1))
            self._init_final_context_gate(final_context_gate_bias)

        self.bottleneck_fuse = ConvBlock(bottleneck_channels * 2, bottleneck_channels)
        self.up_64 = UNetUpBlock(bottleneck_channels, c64, c64, c64)
        self.up_128 = UNetUpBlock(c64, c128, c128, c128)
        self.up_256 = UNetUpBlock(c128, c256, c256, c256)
        self.up_512 = UNetUpBlock(c256, c512, 0, c512)
        self.rgb_head = nn.Sequential(
            nn.Conv2d(c512, c512, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(c512), num_channels=c512),
            nn.GELU(),
            nn.Conv2d(c512, out_chans, kernel_size=3, padding=1),
        )
        self.dab_head = nn.Sequential(
            nn.Conv2d(c512, c512, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(c512), num_channels=c512),
            nn.GELU(),
            nn.Conv2d(c512, 1, kernel_size=3, padding=1),
        )
        if self.use_dab_presence_head:
            # Optional diagnostic head. It predicts patch-level DAB presence
            # and is only active when explicitly enabled by the run config.
            self.dab_presence_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c512, max(1, c512 // 4)),
                nn.GELU(),
                nn.Linear(max(1, c512 // 4), 1),
            )
        if self.use_dab_guided_rgb:
            self.dab_rgb_fusion = nn.Sequential(
                nn.Conv2d(c512 + 1, c512, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups=_group_count(c512), num_channels=c512),
                nn.GELU(),
                nn.Conv2d(c512, c512, kernel_size=3, padding=1),
            )
            self.dab_rgb_fusion_scale = nn.Parameter(torch.tensor(float(dab_rgb_fusion_scale_init)))
            # Preserve the exact pre-fusion RGB behavior when loading an old
            # checkpoint. The residual becomes active only after optimization.
            nn.init.zeros_(self.dab_rgb_fusion[-1].weight)
            nn.init.zeros_(self.dab_rgb_fusion[-1].bias)
        if self.use_deep_edge_supervision:
            # Training-only auxiliary heads for deep edge/hematoxylin losses.
            # They are not used during standard RGB inference.
            self.deep_edge_heads = nn.ModuleDict({
                "64": nn.Conv2d(c64, out_chans, kernel_size=1),
                "128": nn.Conv2d(c128, out_chans, kernel_size=1),
                "256": nn.Conv2d(c256, out_chans, kernel_size=1),
            })

    def _adapt_context(
        self,
        adapter: nn.Module,
        feature: torch.Tensor,
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        """Project a CTransPath feature with a 1×1 conv and resize it to ``target_size``."""
        feature = adapter(feature)
        return F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)

    def _init_final_context_gate(self, bias: float) -> None:
        """Initialize the final context gate to be near-closed at training start.

        Zero-initializing the weight and setting a negative bias keeps the gate
        sigmoid close to zero, so the semantic residual at 512×512 is inactive
        initially and only becomes effective through gradient updates.
        """
        gate_conv = self.final_context_gate[0]
        nn.init.zeros_(gate_conv.weight)
        nn.init.constant_(gate_conv.bias, float(bias))

    def _fuse_final_context(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Apply the gated CTransPath residual fusion at the 512-level decoder.

        Computes ``x + scale * gate * context`` where ``gate`` is conditioned on
        both the current decoder feature and the projected semantic context.
        Also returns a diagnostics dict containing gate statistics for W&B.
        """
        gate = self.final_context_gate(torch.cat([x, context], dim=1))
        scale = self.final_context_scale.to(dtype=x.dtype, device=x.device)
        gated_context = scale * gate * context
        diagnostics = {
            "context_512_gate_mean": gate.detach().float().mean(),
            "context_512_gate_std": gate.detach().float().std(unbiased=False),
            "context_512_gate_scale": self.final_context_scale.detach().float(),
            "context_512_context_norm": context.detach().float().pow(2).mean().sqrt(),
            "context_512_gated_context_norm": gated_context.detach().float().pow(2).mean().sqrt(),
            "context_512_structure_norm": x.detach().float().pow(2).mean().sqrt(),
        }
        return x + gated_context, diagnostics

    def _activate_rgb(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply the configured output activation (tanh / sigmoid / identity) to raw logits."""
        if self.output_activation == "tanh":
            return torch.tanh(logits)
        if self.output_activation == "sigmoid":
            return torch.sigmoid(logits)
        return logits

    def _gate_context(
        self,
        name: str,
        reference: torch.Tensor,
        context: torch.Tensor,
        diagnostics: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Optionally apply a learnable ContextGate to the projected CTransPath context.

        When multiscale gating is disabled the projected context is returned
        unchanged.  Otherwise the named gate module modulates the context and
        its diagnostics are merged into the shared ``diagnostics`` dict.
        """
        if not self.use_multiscale_context_gates:
            return context
        gate_module = getattr(self, f"context_gate_{name}")
        gated_context, gate_diagnostics = gate_module(reference, context)
        for metric_name, value in gate_diagnostics.items():
            diagnostics[f"context_{name}_{metric_name}"] = value
        return gated_context

    def forward(
        self,
        ctranspath_features: list[torch.Tensor],
        structure_features: list[torch.Tensor],
        output_size: tuple[int, int],
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run the structure-guided decoder to produce the virtual IHC image.

        Args:
            ctranspath_features: Four BCHW feature maps from the CTransPath
                encoder ordered from highest to lowest resolution,
                e.g. [(B,96,H,W), (B,192,H/2,W/2), (B,384,H/4,W/4), (B,768,H/8,W/8)].
            structure_features: Five BCHW tensors from the H&E U-Net encoder:
                [512×512, 256×256, 128×128, 64×64, bottleneck (32×32)].
            output_size: Target spatial size ``(H, W)`` for the generated patch.
            return_aux: When ``True``, return a dict with ``rgb``, ``dab``,
                ``dab_logits``, optional presence tensors, deep-edge maps, and
                W&B gate/fusion diagnostic scalars.

        Returns:
            Generated RGB tensor ``[B, out_chans, H, W]`` in ``[-1, 1]``, or a
            dict of named auxiliary outputs when ``return_aux=True``.
        """
        if len(structure_features) != 5:
            raise ValueError(f"Expected five H&E U-Net features, got {len(structure_features)}")

        skip_512, skip_256, skip_128, skip_64, bottleneck = structure_features
        expected_sizes = [
            output_size,
            (max(1, output_size[0] // 2), max(1, output_size[1] // 2)),
            (max(1, output_size[0] // 4), max(1, output_size[1] // 4)),
            (max(1, output_size[0] // 8), max(1, output_size[1] // 8)),
            (max(1, output_size[0] // 16), max(1, output_size[1] // 16)),
        ]
        actual_sizes = [feature.shape[-2:] for feature in structure_features]
        if actual_sizes != expected_sizes:
            raise ValueError(
                "Unexpected H&E U-Net feature order/sizes. "
                f"Expected {expected_sizes}, got {actual_sizes}."
            )
        if len(ctranspath_features) < 4:
            raise ValueError(
                "StructureGuidedUNetDecoder expects at least four CTransPath features, "
                f"got {len(ctranspath_features)}."
            )
        diagnostics: dict[str, torch.Tensor] = {}
        context_bottleneck = self._adapt_context(
            self.context_bottleneck,
            ctranspath_features[-1],
            bottleneck.shape[-2:],
        )
        context_bottleneck = self._gate_context(
            "bottleneck", bottleneck, context_bottleneck, diagnostics
        )
        x = self.bottleneck_fuse(torch.cat([bottleneck, context_bottleneck], dim=1))
        context_64 = self._adapt_context(
            self.context_64, ctranspath_features[-2], skip_64.shape[-2:]
        )
        context_64 = self._gate_context("64", skip_64, context_64, diagnostics)
        x = self.up_64(
            x,
            skip_64,
            context_64,
        )
        feature_64 = x
        context_128 = self._adapt_context(
            self.context_128, ctranspath_features[-3], skip_128.shape[-2:]
        )
        context_128 = self._gate_context("128", skip_128, context_128, diagnostics)
        x = self.up_128(
            x,
            skip_128,
            context_128,
        )
        feature_128 = x
        highres_context = ctranspath_features[0]
        context_256 = self._adapt_context(
            self.context_256, highres_context, skip_256.shape[-2:]
        )
        context_256 = self._gate_context("256", skip_256, context_256, diagnostics)
        x = self.up_256(
            x,
            skip_256,
            context_256,
        )
        feature_256 = x
        x = self.up_512(x, skip_512)
        if self.use_final_context_fusion:
            context_512 = self._adapt_context(self.context_512, highres_context, x.shape[-2:])
            x, final_diagnostics = self._fuse_final_context(x, context_512)
            diagnostics.update(final_diagnostics)
        if x.shape[-2:] != output_size:
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        # DAB-guided RGB synthesis (active when use_dab_guided_rgb=True):
        #   x -> dab_head -> logits -> sigmoid -> dab_aux   (auxiliary supervision target)
        #   x + dab_aux -> dab_rgb_fusion -> residual
        #   rgb_features = x + scale * residual              (zero-init residual path)
        #   rgb_features -> rgb_head -> RGB output
        # When use_dab_guided_rgb=False, rgb_features = x directly.
        dab_logits = self.dab_head(x)
        dab_aux = torch.sigmoid(dab_logits)
        dab_presence_logits = None
        dab_presence = None
        if self.use_dab_presence_head:
            dab_presence_logits = self.dab_presence_head(x).squeeze(1)
            dab_presence = torch.sigmoid(dab_presence_logits)
            if self.use_dab_presence_gate:
                dab_aux = dab_aux * dab_presence.view(-1, 1, 1, 1)
        rgb_features = x
        if self.use_dab_guided_rgb:
            dab_residual = self.dab_rgb_fusion(torch.cat([x, dab_aux], dim=1))
            rgb_features = x + self.dab_rgb_fusion_scale.to(dtype=x.dtype) * dab_residual
            diagnostics["dab_rgb_fusion_scale"] = self.dab_rgb_fusion_scale.detach().float()
            diagnostics["dab_rgb_residual_norm"] = dab_residual.detach().float().pow(2).mean().sqrt()
        rgb_logits = self.rgb_head(rgb_features)
        rgb = self._activate_rgb(rgb_logits)
        if return_aux:
            output = {
                "rgb": rgb,
                "dab": dab_aux,
                "dab_logits": dab_logits,
            }
            if dab_presence_logits is not None and dab_presence is not None:
                output["dab_presence_logits"] = dab_presence_logits
                output["dab_presence"] = dab_presence
            if self.use_deep_edge_supervision:
                output.update({
                    "deep_edge_64": self._activate_rgb(self.deep_edge_heads["64"](feature_64)),
                    "deep_edge_128": self._activate_rgb(self.deep_edge_heads["128"](feature_128)),
                    "deep_edge_256": self._activate_rgb(self.deep_edge_heads["256"](feature_256)),
                })
            output.update(diagnostics)
            return output
        return rgb


class SwinStainNet(nn.Module):
    """CTransPath-pretrained encoder plus trainable decoder for H&E-to-IHC translation."""

    def __init__(
        self,
        image_size: int = 512,
        in_chans: int = 3,
        out_chans: int = 3,
        ctranspath_model_name: str = "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
        ctranspath_pretrained: bool = True,
        ctranspath_checkpoint: str | None = None,
        encoder_input_size: int = 224,
        freeze_encoder: bool = True,
        encoder_trainable_stages: int = 0,
        structure_channels: int = 64,
        use_final_context_fusion: bool = True,
        final_context_gate_bias: float = -2.0,
        use_multiscale_context_gates: bool = False,
        multiscale_context_gate_bias: float = -1.0,
        context_gate_scale_init: float = 1.0,
        use_deep_edge_supervision: bool = False,
        use_dab_guided_rgb: bool = True,
        dab_rgb_fusion_scale_init: float = 1.0,
        use_dab_presence_head: bool = False,
        use_dab_presence_gate: bool = False,
        normalize_ctranspath_input: bool = True,
        output_activation: str = "tanh",
        **unused_from_scratch_kwargs,
    ):
        super().__init__()
        if in_chans != 3:
            raise ValueError("CTransPath expects RGB input with in_chans=3.")
        self.image_size = image_size
        self.encoder_input_size = encoder_input_size
        self.freeze_encoder = freeze_encoder
        self.encoder_trainable_stages = encoder_trainable_stages
        self.use_final_context_fusion = use_final_context_fusion
        self.use_dab_guided_rgb = bool(use_dab_guided_rgb)
        self.use_dab_presence_head = bool(use_dab_presence_head)
        self.use_dab_presence_gate = bool(use_dab_presence_gate)
        self.normalize_ctranspath_input = normalize_ctranspath_input

        self.encoder = CTransPathFeatureEncoder(
            model_name=ctranspath_model_name,
            pretrained=ctranspath_pretrained,
            checkpoint_path=ctranspath_checkpoint,
            freeze=freeze_encoder,
            trainable_stages=encoder_trainable_stages,
        )
        pretrained_cfg = getattr(self.encoder.model, "pretrained_cfg", {}) or {}
        encoder_mean = pretrained_cfg.get("mean", (0.485, 0.456, 0.406))
        encoder_std = pretrained_cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("ctranspath_mean", torch.tensor(encoder_mean).view(1, 3, 1, 1), persistent=True)
        self.register_buffer("ctranspath_std", torch.tensor(encoder_std).view(1, 3, 1, 1), persistent=True)
        self.structure_encoder = StructureUNetEncoder(in_chans=in_chans, base_channels=structure_channels)
        self.decoder = StructureGuidedUNetDecoder(
            ctranspath_channels=self.encoder.feature_channels,
            structure_skip_channels=self.structure_encoder.skip_channels,
            structure_bottleneck_channels=self.structure_encoder.bottleneck_channels,
            out_chans=out_chans,
            output_activation=output_activation,
            use_final_context_fusion=use_final_context_fusion,
            final_context_gate_bias=final_context_gate_bias,
            use_multiscale_context_gates=use_multiscale_context_gates,
            multiscale_context_gate_bias=multiscale_context_gate_bias,
            context_gate_scale_init=context_gate_scale_init,
            use_deep_edge_supervision=use_deep_edge_supervision,
            use_dab_guided_rgb=use_dab_guided_rgb,
            dab_rgb_fusion_scale_init=dab_rgb_fusion_scale_init,
            use_dab_presence_head=use_dab_presence_head,
            use_dab_presence_gate=use_dab_presence_gate,
        )

    def encoder_parameters(self):
        """Yield all parameters of the CTransPath semantic encoder."""
        return self.encoder.parameters()

    def decoder_parameters(self):
        """Yield all parameters of the structure encoder and the decoder.

        Used to form a separate AdamW parameter group with a higher learning
        rate than the CTransPath encoder.
        """
        for param in self.structure_encoder.parameters():
            yield param
        for param in self.decoder.parameters():
            yield param

    def train(self, mode: bool = True):
        """Set training mode while keeping frozen encoder stages in eval mode.

        When the encoder is fully frozen, its eval mode is preserved so that
        BatchNorm running statistics are not updated.  When only selected
        stages are trainable, ``set_frozen_modules_eval`` puts the remaining
        stages into eval mode individually.
        """
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        elif self.encoder_trainable_stages > 0:
            self.encoder.set_frozen_modules_eval()
        return self

    def _prepare_encoder_input(self, x: torch.Tensor) -> torch.Tensor:
        """Resize and normalize the H&E tensor for the CTransPath encoder.

        The dataloader provides H&E tensors in ``[-1, 1]``.  CTransPath was
        pretrained on 224×224 images with its own normalization statistics.
        This method resizes the input if needed and, when
        ``normalize_ctranspath_input`` is enabled, maps it back to ``[0, 1]``
        and applies the encoder's pretrained mean/std (ImageNet as fallback).
        """
        if x.shape[-2:] != (self.encoder_input_size, self.encoder_input_size):
            x = F.interpolate(
                x,
                size=(self.encoder_input_size, self.encoder_input_size),
                mode="bilinear",
                align_corners=False,
            )

        if not self.normalize_ctranspath_input:
            return x

        # The H&E branch receives tensors normalized to [-1, 1]. CTransPath/timm
        # pretrained weights expect RGB-like inputs normalized with ImageNet stats.
        x = ((x.clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(0.0, 1.0)
        return (x - self.ctranspath_mean.to(dtype=x.dtype)) / self.ctranspath_std.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor | dict[str, torch.Tensor]:
        """Generate a virtual CYP11B2-IHC patch from an H&E input patch.

        Args:
            x: H&E RGB tensor ``[B, 3, H, W]`` normalized to ``[-1, 1]``.
            return_aux: When ``True``, also return DAB maps, deep-edge
                predictions, and W&B gate diagnostics alongside the RGB output.

        Returns:
            Generated IHC tensor ``[B, 3, H, W]`` in ``[-1, 1]``, or a dict of
            named auxiliary outputs when ``return_aux=True``.
        """
        output_size = x.shape[-2:]
        encoder_input = self._prepare_encoder_input(x)

        if self.freeze_encoder:
            with torch.no_grad():
                features = self.encoder(encoder_input)
        else:
            features = self.encoder(encoder_input)
        structure_features = self.structure_encoder(x)
        return self.decoder(
            features,
            structure_features=structure_features,
            output_size=output_size,
            return_aux=return_aux,
        )
