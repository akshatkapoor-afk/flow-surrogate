"""A small U-Net. The deliberately unexciting baseline.

Why a baseline at all: without one, "the FNO reached X% error" is an unanchored
number. The U-Net is a competent, conventional model. If the FNO cannot beat it,
that is a finding; if it beats it, we know by how much and at what cost.

Shape of the thing:
    encoder  64 -> 32 -> 16 -> 8   (halve resolution, double channels)
    decoder   8 -> 16 -> 32 -> 64  (upsample, concatenate the skip, convolve)

The skip connections are the whole point of the "U". The encoder throws away
spatial detail as it downsamples; handing each decoder level the matching
encoder feature map gives that detail back. Without skips the output is blurry,
because an 8x8 bottleneck cannot reconstruct a sharp cylinder boundary.

The structural limitation this baseline has, and which the FNO is meant to
address: convolutions are LOCAL. A 3x3 kernel mixes information from 3x3
neighbouring cells. Information crosses the domain only by stacking layers or
downsampling. But incompressible pressure is GLOBAL -- in the solver, one
Poisson solve couples every cell to every other cell at once. A CNN can only
approximate that with many local steps.
"""

import torch
import torch.nn as nn


def block(cin, cout):
    """Two 3x3 convolutions. GroupNorm rather than BatchNorm because our batches
    are small (dozens of samples); BatchNorm statistics get noisy and it starts
    behaving differently between training and evaluation."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
    )


class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, width=16):
        super().__init__()
        w = width
        self.e1, self.e2, self.e3 = block(in_channels, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.bott = block(4 * w, 8 * w)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, stride=2)
        self.d3 = block(8 * w, 4 * w)
        self.u2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.d2 = block(4 * w, 2 * w)
        self.u1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.d1 = block(2 * w, w)
        self.head = nn.Conv2d(w, out_channels, 1)

    def forward(self, x):
        s1 = self.e1(x)                      # 64
        s2 = self.e2(self.pool(s1))          # 32
        s3 = self.e3(self.pool(s2))          # 16
        b = self.bott(self.pool(s3))         # 8
        x = self.d3(torch.cat([self.u3(b), s3], 1))
        x = self.d2(torch.cat([self.u2(x), s2], 1))
        x = self.d1(torch.cat([self.u1(x), s1], 1))
        return self.head(x)
