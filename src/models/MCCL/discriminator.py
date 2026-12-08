import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


def _make_conv(in_ch, out_ch, kernel_size=4, stride=2, padding=1, use_sn=False):
    """Return a Conv2d, optionally wrapped with spectral normalization."""
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size,
                     stride=stride, padding=padding, bias=False)
    return spectral_norm(conv) if use_sn else conv


class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator - classifies image patches.

    adv_type="lsgan"  — classic Conv + InstanceNorm (LSGAN baseline)
    adv_type="hinge"  — spectral-norm Conv + Identity (no InstanceNorm) for Hinge GAN
    """
    def __init__(self, input_nc, ndf=64, n_layers=3,
                 norm_layer=nn.InstanceNorm2d, adv_type="lsgan"):
        super().__init__()

        self.input_nc = input_nc
        self.ndf = ndf
        self.n_layers = n_layers

        use_sn = adv_type.lower() == "hinge"
        # When using spectral norm we skip instance norm entirely
        norm = (lambda ch: nn.Identity()) if use_sn else norm_layer

        # Initial layer (no normalization in either mode)
        sequence = [_make_conv(input_nc, ndf, stride=2, use_sn=use_sn),
                    nn.LeakyReLU(0.2, True)]

        # Intermediate layers
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [_make_conv(ndf * nf_mult_prev, ndf * nf_mult, stride=2, use_sn=use_sn),
                         norm(ndf * nf_mult),
                         nn.LeakyReLU(0.2, True)]

        # Final strided=1 layers
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [_make_conv(ndf * nf_mult_prev, ndf * nf_mult, stride=1, use_sn=use_sn),
                     norm(ndf * nf_mult),
                     nn.LeakyReLU(0.2, True)]

        # Output layer (1-channel patch classification)
        sequence += [_make_conv(ndf * nf_mult, 1, stride=1, use_sn=use_sn)]

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)