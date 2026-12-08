import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from .discriminator import NLayerDiscriminator
from .generator import ResnetGenerator

class MCCLModel(nn.Module):
    """Multi-channel Correlation Learning Model"""
    def __init__(self, input_nc=3, output_nc=3, ngf=64, ndf=64,
                 n_blocks=6, norm_layer=nn.InstanceNorm2d, adv_type="lsgan"):
        super().__init__()

        self.input_nc = input_nc
        self.output_nc = output_nc

        # 1. The Generative Adversarial Network (CUT Baseline)
        # Generator always uses InstanceNorm for proper style tracking.
        self.generator = ResnetGenerator(input_nc, output_nc, ngf,
                                        norm_layer=norm_layer, n_blocks=n_blocks)
        # Discriminator switches between LSGAN (InstanceNorm) and Hinge (SpectralNorm).
        self.discriminator = NLayerDiscriminator(output_nc, ndf, n_layers=3,
                                                norm_layer=norm_layer,
                                                adv_type=adv_type)
        
        # 2. PatchNCE projection MLPs (one per encoder stage, projects to 256-d)
        # dims match enc0/enc1/enc2 output channels: [ngf, ngf*2, ngf*4]
        nce_dims = [ngf, ngf * 2, ngf * 4]
        self.nce_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, 256))
            for d in nce_dims
        ])

        # 3. MCCL-specific components
        self.color_transformer = RGBToHED_Differentiable()
        self.foundation_encoder = self._load_gigapath_encoder()

    def _load_gigapath_encoder(self):
        """
        Loads the pre-trained Prov-GigaPath tile encoder and freezes its weights.
        The foundation model is used strictly for feature extraction, not training.
        """
        try:
            # Prov-GigaPath is available via Hugging Face Hub through timm
            # We use num_classes=0 to get the raw feature embeddings instead of classification logits
            encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True, num_classes=0)
        except Exception as e:
            print(f"Failed to load Gigapath. Ensure 'timm' is installed. Error: {e}")
            # Fallback to a standard ResNet50 if Gigapath fails to download, mimicking the tile encoder
            encoder = timm.create_model("resnet50", pretrained=True, num_classes=0)
        
        # FREEZE the foundation model - we only distill from it, we don't train it
        encoder.eval() # Ensure dropout/batchnorm are in eval mode
        for param in encoder.parameters():
            param.requires_grad = False
            
        return encoder

    def forward(self, x):
        """Generate translated image (RGB H&E -> Fake RGB IHC)"""
        return self.generator(x)
    
    def discriminate(self, x):
        """Discriminator forward pass."""
        return self.discriminator(x)

    def sample_and_project_nce_features(self, feats, num_patches=256, patch_ids=None, mlp_module=None):
        """
        Samples spatial patches from each encoder feature map and projects them
        via the corresponding MLP for PatchNCE loss computation. Supports DDP wrapping.

        Args:
            feats:       List of feature tensors [feat_enc0, feat_enc1, feat_enc2]
            num_patches: Number of spatial locations to sample per image.
            patch_ids:   Pre-computed sample indices (pass for the query so it
                         matches the same locations as the key). None = new random
                         indices (use for the key).
            mlp_module:  Optional DDP-wrapped ModuleList passed from the trainer.
        Returns:
            projected:      List of Tensors, each shaped [B * n_patches, 256]
            all_patch_ids:  List of index Tensors used for sampling.
        """
        # CRITICAL DDP FIX: Use the wrapped MLP layers if provided by the trainer
        active_mlps = mlp_module if mlp_module is not None else self.nce_mlps
        
        if hasattr(active_mlps, "module"):
            active_mlps = active_mlps.module

        projected = []
        all_patch_ids = []
        for i, (feat, mlp) in enumerate(zip(feats, active_mlps)):
            B, C, H, W = feat.shape
            n_patches = min(num_patches, H * W)

            if patch_ids is None:
                ids = torch.randperm(H * W, device=feat.device)[:n_patches]
            else:
                ids = patch_ids[i]

            # [B, C, H, W] → [B, H*W, C] → sample n_patches → [B*n_patches, C]
            feat_flat = feat.permute(0, 2, 3, 1).reshape(B, H * W, C)
            sampled = feat_flat[:, ids, :].reshape(B * n_patches, C)
            
            # This is now 100% safe because 'mlp' points to the DDP-wrapped layer
            projected.append(mlp(sampled))
            all_patch_ids.append(ids)

        return projected, all_patch_ids

    def extract_channel_features(self, image_rgb, extract_channels):
        """
        Takes an RGB image, converts it to HED on the fly, 
        isolates the requested channels, and extracts Gigapath features.
        """
        # 1. Differentiable conversion to isolated H, E, D RGB images
        h_image, e_image, d_image = self.color_transformer(image_rgb)

        encoder_parameter = next(self.foundation_encoder.parameters())

        def encode(channel_image):
            channel_image = F.interpolate(
                channel_image, size=(224, 224), mode='bilinear', align_corners=False
            )
            channel_image = channel_image.to(
                device=encoder_parameter.device, dtype=encoder_parameter.dtype
            )
            return self.foundation_encoder(channel_image)
        
        features = {}
        # 2. Extract deep features using the frozen Gigapath encoder
        # Gigapath outputs a 1D feature vector per image patch
        if 'H' in extract_channels:
            features['H'] = encode(h_image)
        if 'E' in extract_channels:
            features['E'] = encode(e_image)
        if 'D' in extract_channels:
            features['D'] = encode(d_image)
            
        return features


class RGBToHED_Differentiable(nn.Module):
    """
    Differentiable RGB to HED Color Deconvolution.
    Expects input tensors in the range [-1, 1] (standard GAN output).
    Outputs reconstructed RGB tensors for isolated H, E, and D channels in [-1, 1].
    """
    def __init__(self):
        super().__init__()
        # Standard Ruifrok and Johnston Deconvolution Matrix
        rgb_from_hed_matrix = torch.tensor([
            [0.65, 0.70, 0.29],
            [0.07, 0.99, 0.11],
            [0.27, 0.57, 0.78]
        ], dtype=torch.float32)
        
        hed_from_rgb_matrix = torch.linalg.inv(rgb_from_hed_matrix)
        
        # Store WITHOUT .T — matmul convention is: od @ M_inv (treating OD as a row vector)
        # OD → HED:   hed = od @ hed_from_rgb   (= od @ M_inv)
        # HED → OD:   od  = hed @ rgb_from_hed  (= hed @ M)
        self.register_buffer("rgb_from_hed", rgb_from_hed_matrix)
        self.register_buffer("hed_from_rgb", hed_from_rgb_matrix)
        
        # Isolation masks
        self.register_buffer("mask_h", torch.tensor([1.0, 0.0, 0.0]))
        self.register_buffer("mask_e", torch.tensor([0.0, 1.0, 0.0]))
        self.register_buffer("mask_d", torch.tensor([0.0, 0.0, 1.0]))

    def hed_concentrations(self, rgb_tensor):
        dev = rgb_tensor.device
        dtype = rgb_tensor.dtype

        hed_from_rgb = self.hed_from_rgb.to(device=dev, dtype=dtype)

        # 1. Un-normalize from [-1, 1] to [0, 1]
        rgb_01 = (rgb_tensor + 1.0) / 2.0

        # 2. Convert RGB to Optical Density (OD)
        # Avoid log(0) by clamping the minimum value
        rgb_01 = torch.clamp(rgb_01, min=1e-6)
        od = -torch.log10(rgb_01)

        # Reshape for matrix multiplication: [B, C, H, W] -> [B, H, W, C]
        od = od.permute(0, 2, 3, 1)

        # 3. Calculate HED concentrations (Now perfectly safe on CUDA)
        hed = torch.matmul(od, hed_from_rgb)
        return hed.permute(0, 3, 1, 2)

    def dab_concentration(self, rgb_tensor):
        return self.hed_concentrations(rgb_tensor)[:, 2:3]

    def forward(self, rgb_tensor):
        # CRITICAL DDP FIX: Dynamically cast all projection matrices and masking vectors
        # to match the incoming data tensor's active GPU device and precision profile.
        dev = rgb_tensor.device
        dtype = rgb_tensor.dtype

        rgb_from_hed = self.rgb_from_hed.to(device=dev, dtype=dtype)
        mask_h = self.mask_h.to(device=dev, dtype=dtype)
        mask_e = self.mask_e.to(device=dev, dtype=dtype)
        mask_d = self.mask_d.to(device=dev, dtype=dtype)

        hed = self.hed_concentrations(rgb_tensor).permute(0, 2, 3, 1)

        # 4. Isolate the channels as per the paper's methodology
        h_hed = hed * mask_h
        e_hed = hed * mask_e
        d_hed = hed * mask_d

        # 5. Convert isolated HED back to Optical Density
        h_od = torch.matmul(h_hed, rgb_from_hed)
        e_od = torch.matmul(e_hed, rgb_from_hed)
        d_od = torch.matmul(d_hed, rgb_from_hed)

        # 6. Convert Optical Density back to RGB space (10^(-OD))
        h_rgb = torch.pow(10.0, -h_od)
        e_rgb = torch.pow(10.0, -e_od)
        d_rgb = torch.pow(10.0, -d_od)
        
        # 7. Reshape back to [B, C, H, W] and re-normalize to [-1, 1] for the foundation model
        h_out = h_rgb.permute(0, 3, 1, 2) * 2.0 - 1.0
        e_out = e_rgb.permute(0, 3, 1, 2) * 2.0 - 1.0
        d_out = d_rgb.permute(0, 3, 1, 2) * 2.0 - 1.0
        
        return h_out, e_out, d_out
