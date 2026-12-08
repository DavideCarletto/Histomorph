import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """Smooth L1-like reconstruction loss."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps**2).mean()


class SSIMLoss(nn.Module):
    """Differentiable 1 - SSIM loss for RGB tensors in [-1, 1]."""

    def __init__(self, window_size: int = 11, in_channels: int = 3, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        self.in_channels = in_channels
        self.sigma = sigma
        self.register_buffer("window", self._create_window(window_size, in_channels, sigma), persistent=False)

    def _gaussian(self, window_size: int, sigma: float) -> torch.Tensor:
        gauss = torch.tensor([
            math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()

    def _create_window(self, window_size: int, channels: int, sigma: float) -> torch.Tensor:
        one_d = self._gaussian(window_size, sigma).unsqueeze(1)
        two_d = one_d.mm(one_d.t()).float().unsqueeze(0).unsqueeze(0)
        return two_d.expand(channels, 1, window_size, window_size).contiguous()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        channels = pred.size(1)
        if channels != self.in_channels:
            self.window = self._create_window(self.window_size, channels, self.sigma).to(
                device=pred.device,
                dtype=pred.dtype,
            )
            self.in_channels = channels
        elif self.window.device != pred.device or self.window.dtype != pred.dtype:
            self.window = self.window.to(device=pred.device, dtype=pred.dtype)

        data_range = 2.0
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2

        mu_pred = F.conv2d(pred, self.window, padding=self.window_size // 2, groups=channels)
        mu_target = F.conv2d(target, self.window, padding=self.window_size // 2, groups=channels)

        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = F.conv2d(pred * pred, self.window, padding=self.window_size // 2, groups=channels) - mu_pred_sq
        sigma_target_sq = F.conv2d(target * target, self.window, padding=self.window_size // 2, groups=channels) - mu_target_sq
        sigma_pred_target = F.conv2d(pred * target, self.window, padding=self.window_size // 2, groups=channels) - mu_pred_target

        numerator = (2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)
        denominator = (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2)
        return 1.0 - (numerator / denominator).mean()


class EdgeLoss(nn.Module):
    """Sobel gradient matching loss for morphology-preserving reconstruction."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    def _gradients(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        channels = image.size(1)
        kernel_x = self.sobel_x.to(device=image.device, dtype=image.dtype).expand(channels, 1, 3, 3)
        kernel_y = self.sobel_y.to(device=image.device, dtype=image.dtype).expand(channels, 1, 3, 3)
        grad_x = F.conv2d(image, kernel_x, padding=1, groups=channels)
        grad_y = F.conv2d(image, kernel_y, padding=1, groups=channels)
        return grad_x, grad_y

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_x, pred_y = self._gradients(pred)
        target_x, target_y = self._gradients(target)
        return F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)


class HematoxylinExtractor(nn.Module):
    """Differentiable HED color deconvolution for structural supervision.

    The stain vectors follow Ruifrok and Johnston. The same hematoxylin
    component can be extracted from H&E inputs and H-DAB IHC outputs, making
    it a better structural target than direct RGB alignment between serial
    sections.
    """

    def __init__(self, softplus_beta: float = 5.0):
        super().__init__()
        stain_matrix = torch.tensor(
            [
                [0.650, 0.704, 0.286],  # Hematoxylin
                [0.072, 0.990, 0.105],  # Eosin
                [0.268, 0.570, 0.776],  # DAB
            ],
            dtype=torch.float32,
        )
        self.register_buffer(
            "deconv_matrix",
            torch.linalg.pinv(stain_matrix.T),
            persistent=False,
        )
        self.softplus_beta = float(softplus_beta)

    def forward(
        self,
        images: torch.Tensor,
        normalize: str = "max",
        input_range: str = "auto",
    ) -> torch.Tensor:
        if images.ndim != 4 or images.size(1) != 3:
            raise ValueError(
                "HematoxylinExtractor expects RGB BCHW tensors, "
                f"got {tuple(images.shape)}."
            )

        if input_range == "-1,1":
            images = (images + 1.0) / 2.0
        elif input_range == "auto" and images.detach().amin() < 0:
            images = (images + 1.0) / 2.0
        elif input_range not in {"auto", "0,1"}:
            raise ValueError("input_range must be one of: 'auto', '-1,1', '0,1'.")
        rgb01 = images.clamp(1e-6, 1.0)
        optical_density = -torch.log10(rgb01)
        concentrations = torch.einsum(
            "bchw,sc->bshw",
            optical_density,
            self.deconv_matrix.to(device=images.device, dtype=images.dtype),
        )
        # Subtract the softplus value at zero so white/background pixels do not
        # become a positive constant that is amplified by per-image scaling.
        baseline = math.log(2.0) / self.softplus_beta
        hematoxylin = (
            F.softplus(concentrations[:, :1], beta=self.softplus_beta) - baseline
        ).clamp_min(0.0)

        if normalize == "max":
            scale = hematoxylin.detach().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            hematoxylin = hematoxylin / scale
        elif normalize == "meanstd":
            mean = hematoxylin.detach().mean(dim=(-2, -1), keepdim=True)
            std = hematoxylin.detach().std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            hematoxylin = (hematoxylin - mean) / std
        elif normalize != "none":
            raise ValueError("normalize must be one of: 'none', 'max', 'meanstd'.")
        return hematoxylin


class MultiScaleSSIMLoss(nn.Module):
    """Weighted SSIM loss evaluated over an image pyramid."""

    def __init__(self, scales: tuple[int, ...] = (1, 2, 4), weights: tuple[float, ...] = (0.5, 0.3, 0.2)):
        super().__init__()
        if len(scales) != len(weights) or not scales:
            raise ValueError("scales and weights must be non-empty and have equal length.")
        if any(scale < 1 for scale in scales) or any(weight < 0.0 for weight in weights):
            raise ValueError("scales must be positive and weights must be non-negative.")
        weight_sum = float(sum(weights))
        if weight_sum <= 0.0:
            raise ValueError("At least one MultiScaleSSIMLoss weight must be positive.")
        self.scales = tuple(int(scale) for scale in scales)
        self.weights = tuple(float(weight) / weight_sum for weight in weights)
        self.ssim = SSIMLoss(in_channels=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        for scale, weight in zip(self.scales, self.weights):
            if scale == 1:
                pred_scaled, target_scaled = pred, target
            else:
                pred_scaled = F.avg_pool2d(pred, kernel_size=scale, stride=scale)
                target_scaled = F.avg_pool2d(target, kernel_size=scale, stride=scale)
            # SSIMLoss is defined for [-1, 1]. Hematoxylin maps are [0, 1].
            losses.append(weight * self.ssim(pred_scaled * 2.0 - 1.0, target_scaled * 2.0 - 1.0))
        return sum(losses)


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss for sparse differentiable DAB-positive maps."""

    def __init__(self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 1.33, eps: float = 1e-6):
        super().__init__()
        if alpha < 0.0 or beta < 0.0 or gamma <= 0.0:
            raise ValueError("alpha/beta must be non-negative and gamma must be positive.")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"FocalTverskyLoss shape mismatch: {pred.shape} vs {target.shape}.")
        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)
        dims = tuple(range(1, pred.ndim))
        true_positive = (pred * target).sum(dim=dims)
        false_positive = (pred * (1.0 - target)).sum(dim=dims)
        false_negative = ((1.0 - pred) * target).sum(dim=dims)
        tversky = (true_positive + self.eps) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.eps
        )
        return (1.0 - tversky).pow(self.gamma).mean()


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary focal loss operating directly on unbounded logits.

    ``alpha`` weights positive target pixels and ``1 - alpha`` weights
    negative pixels. This is useful for sparse DAB masks, where ordinary BCE
    can be dominated by the unstained background.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if gamma < 0.0:
            raise ValueError("gamma must be non-negative.")
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError(f"FocalBCEWithLogitsLoss shape mismatch: {logits.shape} vs {target.shape}.")
        target = target.to(dtype=logits.dtype).clamp(0.0, 1.0)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        probability = torch.sigmoid(logits)
        p_t = probability * target + (1.0 - probability) * (1.0 - target)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()
