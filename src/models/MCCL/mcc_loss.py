import torch
import torch.nn as nn
import torch.nn.functional as F

class MCCLoss(nn.Module):
    """
    Multi-Channel Correlation (MCC) Loss.
    Aligns the cross-channel correlations between authentic and synthetic images.
    """
    def __init__(self, gamma=0.5, theta=0.5):
        """
        Args:
            gamma: Balances L2 and Cosine for computing the correlation R.
            theta: Balances L2 and Cosine for computing the final MCC loss.
        """
        super().__init__()
        self.gamma = gamma
        self.theta = theta
        self.cosine_sim = nn.CosineSimilarity(dim=1, eps=1e-6)

    def _compute_correlation_R(self, f_A, f_B):
        """
        Computes the cross-channel correlation R between two feature vectors.
        Equations 5, 6, 7, and 8 from the paper[cite: 1].
        """
        # L2-normalize features before distance computation to keep scale bounded
        f_A = F.normalize(f_A, dim=1)
        f_B = F.normalize(f_B, dim=1)

        # Mean (not sum) L2 distance to avoid accumulation over feature dimensions
        l2_dist = torch.mean((f_A - f_B) ** 2, dim=1)
        
        # Calculate Cosine distance per item in batch
        cos_dist = 1 - self.cosine_sim(f_A, f_B)
        
        # Combine using hyperparameter gamma
        R = self.gamma * l2_dist + (1 - self.gamma) * cos_dist
        return R

    def forward(self, f_E, f_r_dict, f_g_dict):
        """
        Args:
            f_E: Features of the E channel from the input H&E image.
            f_r_dict: Real features {'H': tensor, 'D': tensor}
            f_g_dict: Generated features {'H': tensor, 'D': tensor}
        """
        total_mcc_loss = 0.0
        
        for channel in ['H', 'D']:
            if channel in f_r_dict and channel in f_g_dict:
                f_r = f_r_dict[channel]
                f_g = f_g_dict[channel]
                
                # 1. Cross-Channel Correlation in Real Images[cite: 1]
                R_real = self._compute_correlation_R(f_E, f_r)
                
                # 2. Cross-Channel Correlation in Generated Images[cite: 1]
                R_gen = self._compute_correlation_R(f_E, f_g)
                
                # 3. Compute loss between the correlations (Equation 9)
                # R_real and R_gen have shape [B].  We compare them as a single
                # batch-level vector so cosine similarity measures how similar the
                # overall correlation *pattern* is, not trivially compares scalars.
                l2_loss = F.mse_loss(R_gen, R_real)
                cos_loss = 1.0 - F.cosine_similarity(
                    R_gen.unsqueeze(0), R_real.unsqueeze(0), dim=1
                ).mean()
                
                l_mcc_ij = self.theta * l2_loss + (1 - self.theta) * cos_loss
                total_mcc_loss += l_mcc_ij
                
        return total_mcc_loss