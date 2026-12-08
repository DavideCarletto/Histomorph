import torch.nn as nn

class ResidualBlock(nn.Module):
    """Residual block with instance normalization"""
    def __init__(self, dim, padding_type='reflect', norm_layer=nn.InstanceNorm2d, use_dropout=False, use_bias=False):
        super().__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)
    
    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
                       norm_layer(dim),
                       nn.ReLU(True)]
        
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]
        
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
                       norm_layer(dim)]
        
        return nn.Sequential(*conv_block)
    
    def forward(self, x):
        return x + self.conv_block(x)


class ResnetGenerator(nn.Module):
    """
    6-block ResNet generator for image-to-image translation.

    The encoder is split into three named stages (enc0 / enc1 / enc2) so that
    intermediate feature maps can be returned by get_features() for PatchNCE
    contrastive learning (CUT baseline).
    """
    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.InstanceNorm2d,
                 use_dropout=False, padding_type='reflect', n_blocks=6):
        super().__init__()
        assert n_blocks >= 0

        self.input_nc = input_nc
        self.output_nc = output_nc
        self.ngf = ngf

        # ── Encoder ──────────────────────────────────────────────────────────
        # Stage 0: initial 7×7 convolution  (input_nc → ngf)
        self.enc0 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            norm_layer(ngf),
            nn.ReLU(True),
        )
        # Stage 1: first stride-2 downsampling  (ngf → ngf*2)
        self.enc1 = nn.Sequential(
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1),
            norm_layer(ngf * 2),
            nn.ReLU(True),
        )
        # Stage 2: second stride-2 downsampling  (ngf*2 → ngf*4)
        self.enc2 = nn.Sequential(
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1),
            norm_layer(ngf * 4),
            nn.ReLU(True),
        )

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.resblocks = nn.Sequential(*[
            ResidualBlock(ngf * 4, padding_type=padding_type,
                          norm_layer=norm_layer, use_dropout=use_dropout)
            for _ in range(n_blocks)
        ])

        # ── Decoder ───────────────────────────────────────────────────────────
        decoder = []
        for i in range(2):
            mult = 2 ** (2 - i)   # 4 → 2
            decoder += [
                nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, kernel_size=3,
                                   stride=2, padding=1, output_padding=1),
                norm_layer(ngf * mult // 2),
                nn.ReLU(True),
            ]
        decoder += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh(),
        ]
        self.decoder = nn.Sequential(*decoder)

    # ── Standard forward ──────────────────────────────────────────────────────
    def forward(self, x):
        x = self.enc0(x)
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.resblocks(x)
        return self.decoder(x)

    # ── Feature extraction for PatchNCE ───────────────────────────────────────
    def get_features(self, x):
        """
        Returns intermediate feature tensors from the three encoder stages.
        Used by MCCLModel.sample_and_project_nce_features() for PatchNCE loss.

        Returns:
            List[Tensor]: [feat_enc0, feat_enc1, feat_enc2]
        """
        feat0 = self.enc0(x)
        feat1 = self.enc1(feat0)
        feat2 = self.enc2(feat1)
        return [feat0, feat1, feat2]