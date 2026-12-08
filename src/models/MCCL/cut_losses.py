import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AdversarialLoss(nn.Module):
    """
    Adversarial loss supporting LSGAN (MSE) and Hinge objectives.

    adv_type="lsgan"  — least-squares GAN (MSE against 0/1 targets).
    adv_type="hinge"  — hinge loss; pass is_discriminator to select D vs G formula.
    """
    def __init__(self, adv_type="lsgan"):
        super().__init__()
        self.adv_type = adv_type.lower()
        # LSGAN caches to avoid recreating target tensors each step
        self.target_real = None
        self.target_fake = None

    def forward(self, prediction, target_is_real, is_discriminator=True):
        if self.adv_type == "hinge":
            if is_discriminator:
                if target_is_real:
                    # L_D real = E[max(0, 1 - D(x))]
                    return torch.mean(torch.relu(1.0 - prediction))
                else:
                    # L_D fake = E[max(0, 1 + D(G(z)))]
                    return torch.mean(torch.relu(1.0 + prediction))
            else:
                # L_G = -E[D(G(z))]
                return -torch.mean(prediction)
        else:
            # LSGAN (MSE) — default baseline
            if target_is_real:
                if (self.target_real is None
                        or self.target_real.shape != prediction.shape
                        or self.target_real.device != prediction.device):
                    self.target_real = torch.ones_like(prediction, requires_grad=False)
                target_tensor = self.target_real
            else:
                if (self.target_fake is None
                        or self.target_fake.shape != prediction.shape
                        or self.target_fake.device != prediction.device):
                    self.target_fake = torch.zeros_like(prediction, requires_grad=False)
                target_tensor = self.target_fake
            return F.mse_loss(prediction, target_tensor)

class PatchNCELoss(nn.Module):
    """
    Ensures generated patches share mutual information with corresponding input patches
    while contrasting against other spatial locations.
    """
    def __init__(self, nce_T=0.07):
        super().__init__()
        self.nce_T = nce_T
        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, feat_q, feat_k, num_patches=256):
        """
        Args:
            feat_q: Generated features (Query) [Batch * num_patches, channels].
            feat_k: Real features (Key) [Batch * num_patches, channels].
            num_patches: Number of patches sampled per image.
        """
        # Stop gradient on the keys for stable contrastive learning
        feat_k = feat_k.detach()

        # L2 Normalize features (Required to compute Cosine Similarity via dot product)
        feat_q = F.normalize(feat_q, p=2, dim=1)
        feat_k = F.normalize(feat_k, p=2, dim=1)

        total_patches = feat_q.shape[0]
        batch_size = total_patches // num_patches
        dim = feat_q.shape[1]

        # Positive Logits (Aligned query-key pairs)
        l_pos = torch.bmm(feat_q.view(total_patches, 1, -1), feat_k.view(total_patches, -1, 1))
        l_pos = l_pos.view(total_patches, 1)

        # Negative Logits (Non-aligned pairs from the same image)
        feat_q_batch = feat_q.view(batch_size, num_patches, dim)
        feat_k_batch = feat_k.view(batch_size, num_patches, dim)
        l_neg = torch.bmm(feat_q_batch, feat_k_batch.transpose(2, 1))

        # Mask out the diagonal (the positive pairs) with a large negative number
        diagonal_mask = torch.eye(num_patches, device=feat_q.device, dtype=torch.bool)[None, :, :]
        l_neg.masked_fill_(diagonal_mask, -10.0)
        l_neg = l_neg.view(-1, num_patches)

        # Concatenate positive and negative logits
        logits = torch.cat((l_pos, l_neg), dim=1) / self.nce_T

        # Target is always index 0 (the positive logit in the first column)
        targets = torch.zeros(total_patches, dtype=torch.long, device=feat_q.device)

        return self.cross_entropy(logits, targets)

class SSIMLoss(nn.Module):
    """
    Differentiable Structural Similarity Index (SSIM) Loss.
    Evaluates luminance, contrast, and structure preservation.
    """
    def __init__(self, window_size=11, in_channels=3, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        self.in_channels = in_channels
        self.window = self._create_window(window_size, in_channels, sigma)

    def _gaussian(self, window_size, sigma):
        """Generates a 1D Gaussian kernel."""
        gauss = torch.tensor([math.exp(-(x - window_size//2)**2 / float(2 * sigma**2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def _create_window(self, window_size, channels, sigma):
        """Creates a 2D Gaussian window for the convolution."""
        _1D_window = self._gaussian(window_size, sigma).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channels, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        """
        Calculates 1 - SSIM(img1, img2).
        Images should be in the range [-1, 1] or [0, 1].
        """
        # Ensure window is on the same device as the images
        if self.window.device != img1.device:
            self.window = self.window.to(img1.device)
            
        # Dynamically adjust channels if feeding H or D channels separately
        channels = img1.size(1)
        if channels != self.in_channels:
            self.window = self._create_window(self.window_size, channels, 1.5).to(img1.device)
            self.in_channels = channels

        # Images are GAN-normalised to [-1, 1]; data range is always exactly 2.
        # Using a fixed constant avoids non-stationary stability terms across batches.
        data_range = 2.0
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2

        # Compute means using Gaussian convolution
        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2, groups=channels)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2, groups=channels)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        # Compute variances and covariances
        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=self.window_size//2, groups=channels) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=self.window_size//2, groups=channels) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, self.window, padding=self.window_size//2, groups=channels) - mu1_mu2

        # Compute SSIM map
        num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        ssim_map = num / den

        # Return 1 - mean(SSIM) as the loss to minimize
        return 1.0 - ssim_map.mean()


class DABChannelLoss(nn.Module):
    """
    Reconstruction loss on differentiable DAB concentration maps.

    positive_weight boosts pixels where the GT DAB concentration exceeds
    positive_threshold, so sparse brown-positive tissue is not washed out by
    the larger negative/background area.
    """
    def __init__(self, positive_weight: float = 0.0, positive_threshold: float = 0.05, loss_type: str = "smooth_l1"):
        super().__init__()
        self.positive_weight = float(positive_weight)
        self.positive_threshold = float(positive_threshold)
        if loss_type not in {"smooth_l1", "l1"}:
            raise ValueError("loss_type must be 'smooth_l1' or 'l1'")
        self.loss_type = loss_type

    def forward(self, pred_dab, target_dab):
        if self.loss_type == "smooth_l1":
            loss = F.smooth_l1_loss(pred_dab, target_dab, reduction="none")
        else:
            loss = F.l1_loss(pred_dab, target_dab, reduction="none")

        if self.positive_weight <= 0:
            return loss.mean()

        positive = (target_dab > self.positive_threshold).to(dtype=loss.dtype)
        weights = 1.0 + self.positive_weight * positive
        return (loss * weights).sum() / weights.sum().clamp_min(1.0)
