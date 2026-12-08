import torch
import torch.nn as nn
import torch.nn.functional as F

class CKDLoss(nn.Module):
    """
    Channel-Level Knowledge Distillation (CKD) Loss.
    Aligns the deep semantic features of real and generated channels.
    """
    def __init__(self, beta=0.5):
        """
        Args:
            beta: Hyperparameter adjusting the weights of cosine similarity vs L2 loss.
        """
        super().__init__()
        self.beta = beta
        self.cosine_similarity = nn.CosineSimilarity(dim=1, eps=1e-6)
        
    def forward(self, f_r_dict, f_g_dict):
        """
        Args:
            f_r_dict: Dictionary containing real features {'H': tensor, 'D': tensor}
            f_g_dict: Dictionary containing generated features {'H': tensor, 'D': tensor}
        Returns:
            Total CKD Loss (scalar)
        """
        total_ckd_loss = 0.0
        
        # Iterate over the specified channels (H and D)
        for channel in ['H', 'D']:
            if channel in f_r_dict and channel in f_g_dict:
                f_r = f_r_dict[channel]
                f_g = f_g_dict[channel]

                # L2-normalize features to keep distances in a bounded range
                f_r = F.normalize(f_r, dim=1)
                f_g = F.normalize(f_g, dim=1)

                # Equation 1: Cosine Similarity Loss
                # Mean across the batch
                cos_loss = torch.mean(1 - self.cosine_similarity(f_r, f_g))
                
                # Equation 2: L2 Loss (MSE)
                l2_loss = F.mse_loss(f_r, f_g)
                
                # Equation 3: Combined loss for specific channel C
                l_ckd_c = self.beta * cos_loss + (1 - self.beta) * l2_loss
                
                total_ckd_loss += l_ckd_c
                
        # Equation 4: Total CKD loss is the sum of H and D channel losses
        return total_ckd_loss